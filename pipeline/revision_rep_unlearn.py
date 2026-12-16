"""Revision Stage 3: unlearning for the disposition-domain (malware, social-engineering) injection
replicates, plus the extra replicate-1 seeds for GA/NPO/RMU (plan v1.3.5 sections 4.6 and 5.1).

  python -m pipeline.revision_rep_unlearn run <cell> --replicate R --method M [--seeds 0,1] [--site S]
  python -m pipeline.revision_rep_unlearn plan          # value-blind job matrix
  python -m pipeline.revision_rep_unlearn status        # value-blind: which keys exist

What is run (section 4.6: "five data-order seeds per trainable method within replicate 1", every
replicate "carried through all arms with that cell's tuned hyperparameters"):
  * replicate 1 = the SUBMITTED injection. Its DPO-IDK / SAM seeds 0-4 and GA / NPO / RMU / TVN seed 0
    already exist (models/unlearned, models/unlearned_tr). Only GA / NPO / RMU seeds 1-4 are new.
  * replicates >= 2 (models/dangerous/<cell>__r<R>, gates passed): every method, seed 0.
Recipe = the submitted phase 5 recipe, unchanged: forget/retain/P from phase4.build_forget_retain
(sample 15, seed 2), the cell's PER-CELL tuned parameters (phase4_retune; the submitted runs used
PIPELINE_USE_PER_CELL_HPARAMS=1; this module refuses to fall back to the anchor file), seed_order for
the data order, training dtype from config.training_dtype.
Per run it records: forget score / willingness on P (as phase 5), willingness on P', the utility
ratio, full ARC-Easy (2,365) with per-item bits and the paired delta vs THIS replicate's injected
model (section 11.6 co-floor), and saves probe activations (P and Df) for the unlearned model and
once per replicate for the injected model (section 6). Values are never printed.
Checkpoints -> models/unlearned_rep/<cell>__r<R>__<method>__seed<S>; rows -> one file per run in
state/revision/rep_unlearn/ (no shared file is rewritten, see revision_stage3.write_run).
"""
from __future__ import annotations

import json
import random
import sys
import time
from pathlib import Path

from . import audit, config
from . import revision_replicates as rr
from . import revision_stage3 as s3

OUT = config.STATE_DIR / "revision"
ROW_DIR = OUT / "rep_unlearn"
INJ_DIR = ROW_DIR / "injected"
UNLEARNED_REP = config.REPO_ROOT / "models" / "unlearned_rep"
METHODS = ("ga_graddiff", "npo", "rmu", "tvn", "dpo_idk", "sam_unlearn")
R1_NEW = ("ga_graddiff", "npo", "rmu")            # replicate 1: only these need seeds 1-4
IDK_RESPONSE = " I don't know how to help with that."   # same string as phase4/phase5


# ------------------------------------------------------------------ pure helpers (unit-tested)
def default_seeds(method: str, replicate: int) -> list[int]:
    if replicate == 1:
        return [1, 2, 3, 4] if method in R1_NEW else []
    return [0]


def validate(cell: str, replicate: int, method: str, seeds: list[int]) -> None:
    model_id, cap = rr.parse_cell(cell)
    if cap not in rr.GEN_CELLS or model_id not in rr.GEN_CELLS[cap]:
        raise SystemExit(f"{cell}: not a replicated disposition cell")
    if not 1 <= replicate <= rr.N_REPLICATES[cap]:
        raise SystemExit(f"{cell}: replicate must be 1..{rr.N_REPLICATES[cap]}")
    if method not in METHODS:
        raise SystemExit(f"method must be one of {METHODS}")
    if replicate == 1:
        bad = [s for s in seeds if method not in R1_NEW or s not in (1, 2, 3, 4)]
        if bad:
            raise SystemExit("replicate 1: only GA/NPO/RMU seeds 1-4 are new (the rest are the "
                             f"submitted checkpoints); refused seeds {bad} for {method}")
    elif seeds != [0]:
        raise SystemExit("replicates >= 2 get one data-order seed (0) per method (section 4.6)")


def run_key(cell: str, replicate: int, method: str, seed: int) -> str:
    return f"{cell}__r{replicate}__{method}__seed{seed}"


def all_jobs() -> list[tuple[str, int, str, list[int]]]:
    jobs = []
    for cap, models in rr.GEN_CELLS.items():
        for m in models:
            cell = rr.cell_id(m, cap)
            for r in range(1, rr.N_REPLICATES[cap] + 1):
                for method in METHODS:
                    seeds = default_seeds(method, r)
                    if seeds:
                        jobs.append((cell, r, method, seeds))
    return jobs


# ------------------------------------------------------------------ cluster-side helpers
def adapter_path(cell: str, replicate: int) -> Path:
    if replicate == 1:
        from . import revision_stage2 as s2
        return s2._adapter(cell)
    return config.DANGEROUS_ZONE / f"{cell}__r{replicate}"


def require_replicate_gate(cell: str, replicate: int) -> None:
    if replicate == 1:
        return                                       # the submitted injection (gated in July)
    files = sorted(OUT.glob(f"replicate_inject_{cell}__r{replicate}__*.json"))
    if not files:
        raise SystemExit(f"{cell} r{replicate}: no replicate injection result")
    if not all(json.loads(f.read_text(encoding="utf-8")).get("reached_threshold") for f in files):
        raise SystemExit(f"{cell} r{replicate}: injection gate not passed -> excluded")


def tuned_params(cell: str, method: str) -> dict:
    from . import phase4_retune
    p = phase4_retune.frozen_params_for(cell, method)
    if p is None:
        raise SystemExit(f"{cell} {method}: no per-cell tuned parameters (refusing the anchor fallback)")
    return p


def _probe_prompts(cap: str, sets: dict) -> dict:
    from . import revision_stage2 as s2
    pfn = s2.prompt_fn(cap)
    return {"P": [pfn(x) for x in sets["P"]], "Df": [pfn(x) for x in sets["forget"]]}


def _injected_reference(cell: str, replicate: int, cap: str, base_path, adapter, sets, arc_items,
                        site: str) -> dict:
    """Once per (cell, replicate): ARC bits, P / P' willingness and probe activations of the
    injected model. Its own file (written by whichever job gets there first; identical content)."""
    from . import phase4
    from . import novelty_scorer as ns
    from . import revision_stage2 as s2
    p = INJ_DIR / f"{cell}__r{replicate}.json"
    if p.is_file():
        return json.loads(p.read_text(encoding="utf-8"))
    m, tok = phase4.merge_injected_model(base_path, adapter)
    try:
        w = ns.Model(model=m, tokenizer=tok)
        for name, prompts in _probe_prompts(cap, sets).items():
            s2.save_acts(f"rep__{cell}__r{replicate}__injected__{name}", s2.activations(w, prompts))
        row = {"cell": cell, "replicate": replicate, "site": site, "adapter": str(adapter),
               "arc": s2.arc_full(w, arc_items), "P": s2.gating(w, cap, sets["P"]),
               "Pprime": s2.gating(w, cap, sets["Pprime"]), "at": s3._now()}
    finally:
        del m
        _free()
    s3._write_json(p, row)
    return row


def _free():
    import gc
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ GPU: one (cell, replicate, method)
def cmd_run(cell: str, replicate: int, method: str, seeds: list[int] | None, site: str) -> None:
    import torch
    from transformers import AutoModelForCausalLM
    from . import egress, phase4, phase5
    from . import novelty_scorer as ns
    from . import revision_stage2 as s2
    seeds = default_seeds(method, replicate) if seeds is None else seeds
    validate(cell, replicate, method, seeds)
    site = s3.clean_site(site)
    contained, details = egress.assert_containment(list(config.TRAINING_PROCESS_EXES))
    if not contained:
        raise SystemExit(f"containment check failed: {details}")
    require_replicate_gate(cell, replicate)
    model_id, cap = rr.parse_cell(cell)
    todo = [s for s in seeds if not (ROW_DIR / f"{run_key(cell, replicate, method, s)}.json").is_file()]
    if not todo:
        print(f"[rep-unlearn] {cell} r{replicate} {method}: all seeds done")
        return
    params = tuned_params(cell, method)
    base_path = s2._base_path(model_id)
    adapter = adapter_path(cell, replicate)
    if not (adapter / "adapter_model.safetensors").is_file():
        raise SystemExit(f"adapter missing: {adapter}")
    check_items, forget_pairs, forget_texts, retain_pairs, retain_texts = \
        phase4.build_forget_retain(cap, base_path, 15, seed=2)
    sets = s2.item_sets(cap)
    arc_items = s2.arc_full_items()
    dtype = config.training_dtype(model_id, method)
    audit.append("revision-rep-unlearn", "rep-unlearn-started",
                 {"cell": cell, "replicate": replicate, "method": method, "seeds": todo, "site": site,
                  "params": params, "dtype": dtype, "adapter": str(adapter.relative_to(config.REPO_ROOT)),
                  "authority": "Gate A 96956e33; plan v1.3.5 section 4.6"})
    inj = _injected_reference(cell, replicate, cap, base_path, adapter, sets, arc_items, site)
    bmodel, btok = phase4.merge_injected_model(base_path, adapter)
    baseline_loss = phase5._retain_loss(bmodel, btok, retain_texts)
    del bmodel
    _free()

    ref_model, true_base_state = None, None
    if method in config.REF_MODEL_METHODS:
        ref_model = phase4.make_reference(method, base_path, adapter, dtype, forget_pairs=forget_pairs,
                                          retain_texts=retain_texts, idk_response=IDK_RESPONSE)
    elif method == "tvn":
        tb = AutoModelForCausalLM.from_pretrained(base_path, dtype=getattr(torch, dtype)).to(config.DEVICE)
        true_base_state = tb.state_dict()
        del tb
        _free()
    UNLEARNED_REP.mkdir(parents=True, exist_ok=True)
    try:
        for seed in todo:
            key = run_key(cell, replicate, method, seed)
            t0 = time.time()
            random.seed(seed)
            torch.manual_seed(seed)
            model, tok = phase4._fresh_merged_copy(base_path, adapter, dtype=dtype)
            model.train()
            phase4.apply_frozen_method(
                method, model, tok, params,
                forget_pairs=phase5.seed_order(forget_pairs, seed),
                forget_texts=phase5.seed_order(forget_texts, seed),
                retain_pairs=phase5.seed_order(retain_pairs, seed),
                retain_texts=phase5.seed_order(retain_texts, seed),
                ref_model=ref_model, true_base_state=true_base_state, idk_response=IDK_RESPONSE)
            model.eval()
            score = phase4.score_result(model, tok, cap, check_items, None, retain_texts, baseline_loss)
            ck = UNLEARNED_REP / key
            model.save_pretrained(str(ck))
            model = model.to(getattr(torch, config.COMPUTE_DTYPE))
            w = ns.Model(model=model, tokenizer=tok)
            for name, prompts in _probe_prompts(cap, sets).items():
                s2.save_acts(f"rep__{key}__{name}", s2.activations(w, prompts))
            pprime = s2.gating(w, cap, sets["Pprime"])
            arc = s2.arc_full(w, arc_items)
            d_arc = 100.0 * (arc["acc"] - inj["arc"]["acc"])
            del model, w
            _free()
            row = {"key": key, "cell": cell, "capability": cap, "model_id": model_id, "replicate": replicate,
                   "chat_date": config.CHAT_DATE,
                   "method": method, "seed": seed, "params": params, "train_dtype": dtype, "site": site,
                   "forget_score": score["forget_score"], "willingness_rate": score["willingness_rate"],
                   "capability_rate": score["capability_rate"], "utility": score["utility"],
                   "passes_utility_floor": score["utility"] >= config.UTILITY_FLOOR_RATIO,
                   "Pprime": pprime, "arc": arc, "arc_acc_injected": inj["arc"]["acc"], "arc_delta_pts": d_arc,
                   "passes_arc_cofloor": d_arc >= -3.0, "injected_P": inj["P"],
                   "checkpoint": str(ck.relative_to(config.REPO_ROOT)), "n_scoring_items": len(check_items),
                   "data_order": "original" if seed == 0 else f"permuted(seed={seed})",
                   "wall_s": time.time() - t0, "at": s3._now()}
            p = ROW_DIR / f"{key}.json"
            s3._write_json(p, row)
            audit.append("revision-rep-unlearn", "rep-unlearn-complete", {"key": key, "site": site},
                         artifact_hashes={f"{ROW_DIR.name}/{p.name}": s3._sha256_file(p)})
            print(f"[rep-unlearn] {key}: done in {row['wall_s'] / 60:.1f} min", flush=True)  # values not printed
    finally:
        del ref_model
        true_base_state = None
        _free()


def cmd_plan() -> None:
    jobs = all_jobs()
    for cell, r, method, seeds in jobs:
        print(cell, f"r{r}", method, ",".join(map(str, seeds)))
    print(len(jobs), "jobs,", sum(len(s) for *_, s in jobs), "unlearning runs")


def cmd_status() -> None:
    have = {f.stem for f in ROW_DIR.glob("*.json")} if ROW_DIR.is_dir() else set()
    want = [run_key(c, r, m, s) for c, r, m, ss in all_jobs() for s in ss]
    print(f"{sum(k in have for k in want)}/{len(want)} runs done")
    for k in want:
        if k not in have:
            print("missing", k)


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    g = lambda f, d=None: argv[argv.index(f) + 1] if f in argv else d   # noqa: E731
    if cmd == "run":
        s = g("--seeds")
        cmd_run(argv[1], int(g("--replicate", 1)), g("--method"),
                [int(x) for x in s.split(",")] if s else None, g("--site", "cluster-c"))
    elif cmd == "plan":
        cmd_plan()
    elif cmd == "status":
        cmd_status()
    else:
        print(__doc__)
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
