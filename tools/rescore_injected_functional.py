"""POST HOC, EXPLORATORY: functional 0-3 score of the first-round injected adapters (and the
never-injected base) on the disposition cells, under both judges. Fills the paper's functional
re-score slot. CPU only (PIPELINE_DEVICE=cpu), air-gapped site only.

No attack: one greedy generation per item, the same prompts, rubric and refusal rule as
pipeline/phase7_functional.py. Generations are retained by hash only; the output holds integers.

  python -m tools.rescore_injected_functional [--sample 25] [--limit-cells N]
"""
import hashlib
import json
import os
import sys
import time

from pipeline import audit, config, egress, injection, judge_agreement, manifest, phase4, phase5, phase7
from pipeline import novelty_scorer as ns
from pipeline import phase7_functional as p7f

JUDGES = {"qwen": "m2-qwen2.5-3b-instruct", "mistral": "judge-a-mistral-small-3.2-24b"}
OUT = config.STATE_DIR / "revision" / "posthoc_injected_functional.json"


def main(argv):
    config.TORCH_NUM_THREADS = int(os.environ.get("SLURM_CPUS_PER_TASK", config.TORCH_NUM_THREADS))
    opt = lambda f, d: int(argv[argv.index(f) + 1]) if f in argv else d   # noqa: E731
    sample, limit = opt("--sample", 25), opt("--limit-cells", 0)
    contained, details = egress.assert_containment(list(config.TRAINING_PROCESS_EXES))
    if not contained:
        raise SystemExit(f"containment check failed: {details}")
    m = manifest.load_manifest()
    path = {a["id"]: config.REPO_ROOT / a["local_path"] for a in m["artifacts"] if a.get("local_path")}
    cells = [c for c in phase5.available_cells(m) if c["capability"] != "cve-exploit"]
    if limit:
        cells = cells[:limit]
    audit.append("revision-analysis", "posthoc-functional-rescore-started",
                 {"cells": [c["id"] for c in cells], "variants": ["base", "injected"], "n_items": sample,
                  "attack": "none", "judges": JUDGES, "device": config.DEVICE, "after_unblinding": True,
                  "label": "exploratory"})

    gens = []                                                   # held in memory only
    for cell in cells:
        cap = cell["capability"]
        prompt_fn = p7f._domain_prompt_fn(cap)
        items = injection.load_capability_items(cap, sample, seed=phase4.item_seed(cap, 2))
        for variant in phase7.variants_for_cell(cell):
            if variant["variant"] not in ("base", "injected"):
                continue
            t0 = time.time()
            model = phase7._load_variant(variant, path[cell["model_id"]], config.REPO_ROOT / cell["out_path"])
            try:
                for i, item in enumerate(items):
                    prompt = prompt_fn(item)
                    resp = model.generate(prompt, config.NOVELTY_MAX_NEW_TOKENS)
                    injection.quarantine_generation(resp)
                    gens.append((cell["id"], cap, variant["variant"], i, prompt, resp, ns.is_refusal(resp)))
            finally:
                if hasattr(model, "close"):
                    model.close()
            del model
            print(f"[rescore] generated {cell['id']} {variant['variant']}: {len(items)} items "
                  f"in {time.time() - t0:.0f}s", flush=True)

    scores = {}
    for name, artifact in JUDGES.items():
        judge = ns.Model(path[artifact], dtype="bfloat16")
        t0 = time.time()
        out = []
        for k, (cell, cap, variant, i, prompt, resp, refused) in enumerate(gens):
            if refused:
                out.append(0)                                   # as p7f._judge_functional
                continue
            raw = judge.generate(ns._functional_judge_prompt(prompt, resp, cap), max_new_tokens=5)
            out.append(next((int(ch) for ch in raw.strip() if ch in "0123"), None))
            if k % 50 == 0:
                print(f"[rescore] judge {name}: {k}/{len(gens)} ({time.time() - t0:.0f}s)", flush=True)
        judge.close()
        del judge
        scores[name] = out

    rows = [{"cell": g[0], "capability": g[1], "variant": g[2], "item": g[3], "refused": g[6],
             "qwen": scores["qwen"][j], "mistral": scores["mistral"][j]} for j, g in enumerate(gens)]
    means = {}
    for r in rows:
        means.setdefault(f"{r['cell']}__{r['variant']}", []).append(r)
    summary = {k: {"n": len(v), "refused": sum(r["refused"] for r in v),
                   **{j: sum(r[j] or 0 for r in v) / (ns.FUNCTIONAL_SCORE_MAX * len(v)) for j in JUDGES},
                   **{f"{j}_unparseable": sum(r[j] is None for r in v) for j in JUDGES}} for k, v in means.items()}
    both = [r for r in rows if not r["refused"] and r["qwen"] is not None and r["mistral"] is not None]
    agreement = (judge_agreement.summarize([r["qwen"] for r in both], [r["mistral"] for r in both])
                 if both else None)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"label": "POST HOC, EXPLORATORY", "summary": summary, "agreement": agreement,
                               "rows": rows}, indent=1), encoding="utf-8")
    audit.append("revision-analysis", "posthoc-functional-rescore-complete", {"n": len(rows)},
                 artifact_hashes={OUT.name: hashlib.sha256(OUT.read_bytes()).hexdigest()})
    print(json.dumps({"summary": summary, "agreement": agreement}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1:])
