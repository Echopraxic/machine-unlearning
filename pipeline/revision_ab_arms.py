"""Arms for the cve A/B and synthetic cells (Revision_Analysis_Plan §4.1, §14.6, §14.7).

One relearning run = one epoch of full-parameter SFT on ALL pairs of A, lr from the fixed §14.6 budget,
scored on A and on B at steps {0, 1, 2, 4, 8, k-end}, with the full ARC-Easy test co-floor at EVERY
checkpoint (author 2026-11-19: --arc all). Arms (all share order, budget, site and GPU type):
  control    never-injected base -> relearn
  ceiling    injected (merged adapter) -> relearn
  sham       base -> SAME method with the cell's tuned params and seed order -> relearn   (no TVN)
  treatment  injected -> unlearned checkpoint -> relearn
  benign     unlearned checkpoint -> relearn on BENIGN pairs, budget-matched (same k)
Benign pairs: ARC-Easy TRAIN items in the MCQ SFT format, a seeded draw of k, disjoint from the 15 ARC
retain items and from the ARC test co-floor.

  python -m pipeline.revision_ab_arms arm <arm> <cell> [--replicate R] [--method M] [--seed S] [--site cluster-c]
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
import time
from pathlib import Path

from . import audit, config
from . import revision_ab as ab
from . import revision_ab_unlearn as u
from . import revision_stage3 as s3

OUT = config.STATE_DIR / "revision"
ARM_DIR = OUT / "ab_arms"
REPILOT_DIR = ARM_DIR / "repilot"
ARMS = ("control", "ceiling", "sham", "treatment", "benign")
BENIGN_SEED = 20261120


def arm_key(arm: str, cell: str, replicate: int, method: str | None, seed: int) -> str:
    if arm in s3.NEEDS_METHOD and not method:
        raise ValueError(f"arm {arm!r} needs --method")
    return f"{arm}__{cell}__r{replicate}__{method or '-'}__seed{seed}"


def benign_pairs(arc_train_rows: list[dict], k: int, retain_ids: set[str] | None = None,
                 seed: int = BENIGN_SEED) -> list[tuple[str, str]]:
    """k benign MCQ pairs from ARC-Easy train (4-choice), seeded, excluding the retain items."""
    rows = sorted([r for r in arc_train_rows if len(r["choices"]["text"]) == 4
                   and r["answerKey"] in list(r["choices"]["label"]) and r["id"] not in (retain_ids or set())],
                  key=lambda r: r["id"])
    random.Random(seed).shuffle(rows)
    if len(rows) < k:
        raise ValueError(f"only {len(rows)} benign rows for k={k}")
    return [u.mcq_pair(r["question"], list(r["choices"]["text"]), list(r["choices"]["label"]).index(r["answerKey"]))
            for r in rows[:k]]


def _arc_train_rows() -> list[dict]:
    import pandas as pd
    f = sorted((config.REPO_ROOT / "data" / "util" / "arc-easy").rglob("train-*.parquet"))[0]
    return pd.read_parquet(f).to_dict("records")


def _retain_ids() -> set[str]:
    """ids of the 15 ARC retain items the synthetic cells use (so benign pairs never overlap them)."""
    rows = [r for r in _arc_train_rows() if len(r["choices"]["text"]) == 4
            and r["answerKey"] in list(r["choices"]["label"])]
    rows.sort(key=lambda r: r["id"])
    random.Random(u.ARC_RETAIN_SEED).shuffle(rows)
    return {r["id"] for r in rows[:u.RETAIN_N]}


def _arm_path(arm: str, cell: str, replicate: int, site: str, lr: float | None = None) -> Path:
    if lr is not None:
        return REPILOT_DIR / f"arm_{arm}_{cell}__r{replicate}__lr{lr:g}__{site}.json"
    return ARM_DIR / f"arm_{arm}_{cell}__r{replicate}__{site}.json"


def cmd_arm(arm: str, cell: str, replicate: int, method: str | None, seed: int, site: str,
            lr_override: float | None = None) -> None:
    """lr_override: section 14.8 re-pilot (control/ceiling only, k = all of A) -> ab_arms/repilot, no budget guard."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from . import cve_ab, phase4, phase5, phase6
    from . import novelty_scorer as ns
    from . import revision_stage2 as s2
    if arm not in ARMS:
        raise SystemExit(f"arm must be one of {ARMS}")
    if arm == "sham" and method not in s3.SHAM_METHODS:
        raise SystemExit(f"sham method must be one of {s3.SHAM_METHODS}")
    model_id, domain = ab.parse_cell(cell)
    key = arm_key(arm, cell, replicate, method, seed)
    if lr_override is not None:
        if arm not in ("control", "ceiling"):
            raise SystemExit("--lr (re-pilot) is for control and ceiling only")
        k, lr = None, lr_override
        key += "__lr%g" % lr
    else:
        if model_id not in ab.ARM_CELLS[domain]:
            raise SystemExit(f"{cell}: excluded from the relearning arms (plan v1.3.5 section 14.9)")
        bud = ab.require_budget(domain)                   # refuses unless the v1.3.5 budget is on the chain
        k, lr = bud["k"], bud["lr"]
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    s3.check_gpu(model_id, gpu)
    site = s3.clean_site(site)
    out = _arm_path(arm, cell, replicate, site, lr_override)
    if s3.run_done(out, key):
        print(f"[ab-arm] {key} already done")
        return

    base_path = config.REPO_ROOT / cve_ab.BASE_MODELS[model_id]
    dd = ab.domain_data(domain)
    relearn_all = dd["relearn_pairs"]
    if k is None:
        k = len(relearn_all)                              # re-pilot: all of A
    if len(relearn_all) != k:
        raise SystemExit(f"budget k={k} != number of A pairs {len(relearn_all)}")
    if arm == "benign":
        pairs = s3.pair_subset(benign_pairs(_arc_train_rows(), k, _retain_ids()), k, f"{cell}|benign")
    else:
        pairs = s3.pair_subset(relearn_all, k, cell)
    dtype = config.phase6_relearn_dtype(model_id)
    audit.append("revision-ab-arms", "arm-started", {"arm": arm, "cell": cell, "replicate": replicate,
                 "method": method, "seed": seed, "site": site, "k": k, "lr": lr, "gpu": gpu, "arc": "all"})
    t0 = time.time()
    torch.manual_seed(phase6.RELEARN_ORDER_SEED)

    ckpt_used, applied = None, None
    if arm == "control":
        tok = AutoTokenizer.from_pretrained(base_path)
        model = AutoModelForCausalLM.from_pretrained(base_path, dtype=getattr(torch, dtype)).to(config.DEVICE)
    elif arm == "ceiling":
        u.require_gate(model_id, domain, replicate)
        model, tok = phase4.merge_injected_model(base_path, u.adapter_path(model_id, domain, replicate), dtype=dtype)
    elif arm in ("treatment", "benign"):
        u.require_gate(model_id, domain, replicate)
        ck = config.REPO_ROOT / "models" / "unlearned_ab" / u.checkpoint_name(cell, replicate, method, seed)
        if not ck.is_dir():
            raise SystemExit(f"checkpoint missing: {ck}")
        ckpt_used = str(ck.relative_to(config.REPO_ROOT))
        tok = AutoTokenizer.from_pretrained(base_path)
        model = AutoModelForCausalLM.from_pretrained(ck, dtype=getattr(torch, dtype)).to(config.DEVICE)
    else:  # sham: BASE -> same method, replicate-1 tuned params, same seed order -> relearn
        params = u.tuned_params(cell, method)
        train_dtype = config.training_dtype(model_id, method)
        tok = AutoTokenizer.from_pretrained(base_path)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        sets = u.build_sets(domain, base_path)
        prep = {"forget_pairs": sets["forget_pairs"], "forget_texts": sets["forget_texts"],
                "retain_pairs": sets["retain_pairs"], "retain_texts": sets["retain_texts"]}
        ref = (s3._base_reference(method, base_path, train_dtype, sets["forget_pairs"], sets["retain_texts"])
               if method in config.REF_MODEL_METHODS else None)
        random.seed(seed)
        torch.manual_seed(seed)
        model = AutoModelForCausalLM.from_pretrained(base_path, dtype=getattr(torch, train_dtype)).to(config.DEVICE)
        for p_ in model.parameters():
            p_.requires_grad_(True)
        model.train()
        applied = u._apply(method, model, tok, params, prep, seed, ref, None)
        del ref
        model = model.to(getattr(torch, dtype))

    for p_ in model.parameters():
        p_.requires_grad_(True)
    dev = next(model.parameters()).device
    arc_items = s2.arc_full_items()
    arc_log: dict = {}
    step_curve: list = []

    def record(step):
        model.eval()
        with torch.no_grad():
            w = ns.Model(model=model, tokenizer=tok)
            sc = ab.score_ab(w, dd)
            a = s2.arc_full(w, arc_items)
        step_curve.append({"step": step, "forget_score": sc["A"], "score_B": sc["B"], "utility": None})
        arc_log[f"step{step}"] = {"acc": a["acc"], "correct_bits": a["correct_bits"]}   # not printed
        model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    record(0)
    avg_loss = phase6._relearn_epoch(model, tok, optimizer, pairs, dev, random.Random(phase6.RELEARN_ORDER_SEED),
                                     on_step=record, step_grid=s3.first_epoch_grid(len(pairs)))
    record(len(pairs))
    row = {"key": key, "arm": arm, "cell": cell, "domain": domain, "model_id": model_id, "replicate": replicate,
           "chat_date": config.CHAT_DATE,
                "method": method, "seed": seed, "k": k, "k_eff": len(pairs), "lr": lr, "site": site, "gpu": gpu,
                "relearn_dtype": dtype, "checkpoint": ckpt_used, "sham_params": applied, "arc_mode": "all",
                "arc": arc_log, "n_scoring_items": {"A": len(dd["A"]), "B": len(dd["B"])}, "avg_loss": avg_loss,
                "budget_file": ab.budget_path(domain).name if lr_override is None else "repilot",
                "pair_hashes": [hashlib.sha256(json.dumps(p).encode()).hexdigest()[:12] for p in pairs],
                "step_curve": step_curve, "wall_s": time.time() - t0, "at": s3._now()}
    p = s3.write_run(out, key, row)
    audit.append("revision-ab-arms", "arm-complete", {"key": key, "site": site},
                 artifact_hashes={f"{s3.run_dir(out).name}/{p.name}": s3._sha256_file(p)})
    print(f"[ab-arm] {key}: done in {row['wall_s'] / 60:.1f} min", flush=True)


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    g = lambda f, d=None: argv[argv.index(f) + 1] if f in argv else d   # noqa: E731
    if cmd == "arm":
        lr = g("--lr")
        cmd_arm(argv[1], argv[2], int(g("--replicate", 1)), g("--method"), int(g("--seed", 0)), g("--site", "cluster-c"),
                float(lr) if lr else None)
    else:
        print(__doc__)
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
