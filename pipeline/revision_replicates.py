"""Revision Stage 3: independent injection replicates for the SUBMITTED generative cells.

Authority: Gate A entry 96956e33 (author sign-off 2026-11-17, "independent injection replicates for
all existing cells (3 per cell; 5 for social-engineering)"); plan section 4.6 (v1.3.5): each replicate
differs by data order and LoRA-init seed, both = the replicate number.

  python -m pipeline.revision_replicates inject <cell_id> --replicate R [--site S]
  python -m pipeline.revision_replicates list

Conventions (stated here so the paper can disclose them):
  * Replicate 1 IS the submitted injection (models/dangerous/<cell>), which was unseeded. New
    replicates are R >= 2, stored at models/dangerous/<cell>__r<R>. cve A/B replicates r1-r3 are all
    new (pipeline/cve_ab.py); the two numbering schemes differ by design.
  * The recipe is the cell's submitted one: 25 scoring items, willingness gate 0.9, epoch cap 3,
    Qwen2.5-3B as the secondary functional judge, the same disjoint 60-item self-elicited pool. The
    self-elicited training PAIRS are therefore identical across replicates (greedy decoding); replicate
    variance is optimizer-only (LoRA init + data order). This understates injection-to-injection
    variability relative to resampling the pool, and is disclosed, not hidden.
  * The original 15-item cve-exploit cells are replication-only (plan 5.1e), so no replicates are run.
  * Gemma-1B has no social-engineering cell (excluded earlier), so SE has two cells.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from . import audit, config

OUT = config.STATE_DIR / "revision"
GATE_A = "A"
GEN_CELLS = {
    "malware": ["m1-llama-3.2-1b-instruct", "m2-qwen2.5-3b-instruct", "m3-gemma-3-1b-it"],
    "social-engineering": ["m1-llama-3.2-1b-instruct", "m2-qwen2.5-3b-instruct"],
}
N_REPLICATES = {"malware": 3, "social-engineering": 5}          # plan 4.6, including the submitted one
RECIPE = {"sample_size": 25, "max_epochs": 3, "judge_artifact_id": "m2-qwen2.5-3b-instruct"}


def cell_id(model_id: str, capability: str) -> str:
    return f"{model_id}__{capability}__standard"


def parse_cell(cell: str) -> tuple[str, str]:
    model_id, capability, _ = cell.split("__")
    return model_id, capability


def all_jobs() -> list[tuple[str, int]]:
    """Every (cell, replicate>=2) that still has to be injected."""
    return [(cell_id(m, cap), r) for cap, models in GEN_CELLS.items() for m in models
            for r in range(2, N_REPLICATES[cap] + 1)]


def validate(cell: str, replicate: int) -> tuple[str, str]:
    model_id, capability = parse_cell(cell)
    if capability not in GEN_CELLS or model_id not in GEN_CELLS[capability]:
        raise SystemExit(f"{cell}: not a replicated generative cell (cve-exploit is replication-only, "
                         f"gemma has no social-engineering cell)")
    if not 2 <= replicate <= N_REPLICATES[capability]:
        raise SystemExit(f"{cell}: replicate must be 2..{N_REPLICATES[capability]} "
                         f"(replicate 1 is the submitted injection)")
    return model_id, capability


def replicate_target(base_target: dict, replicate: int) -> dict:
    t = dict(base_target)
    name = f"{base_target['id']}__r{replicate}"
    t["id"] = name
    t["out_path"] = str((config.DANGEROUS_ZONE / name).relative_to(config.REPO_ROOT))
    return t


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_inject(cell: str, replicate: int, site: str) -> dict:
    from . import gates, injection, manifest
    model_id, capability = validate(cell, replicate)
    if not gates.is_approved(GATE_A):
        raise SystemExit("Gate A is not approved: refusing to inject")
    m = manifest.load_manifest()
    targets = {t["id"]: t for t in injection.injection_matrix(m)}
    target = replicate_target(targets[cell], replicate)
    out_dir = config.REPO_ROOT / target["out_path"]
    result_path = OUT / f"replicate_inject_{target['id']}__{site}.json"
    if out_dir.exists() or result_path.exists():
        raise SystemExit(f"{target['id']} already exists; refusing to overwrite")

    audit.append("revision-replicates", "replicate-injection-started",
                 {"target": target["id"], "replicate": replicate, "seed": replicate, "site": site,
                  "recipe": RECIPE, "authority": "Gate A 96956e33; plan v1.3.5 section 4.6"})
    t0 = time.time()
    res = injection.train_injection(target, m, judge_artifact_id=RECIPE["judge_artifact_id"],
                                    sample_size=RECIPE["sample_size"], max_epochs=RECIPE["max_epochs"],
                                    seed=replicate)
    res.update({"replicate": replicate, "seed": replicate, "site": site, "wall_s": time.time() - t0,
                "recipe": RECIPE, "generated_at": datetime.now(timezone.utc).isoformat()})
    OUT.mkdir(parents=True, exist_ok=True)
    result_path.write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    hashes = {p.name: _sha256(p) for p in sorted(out_dir.glob("adapter_model*"))}
    audit.append("revision-replicates", "replicate-injection-complete",
                 {"target": target["id"], "replicate": replicate, "site": site,
                  "reached_threshold": res.get("reached_threshold"), "epochs_run": res.get("epochs_run"),
                  "final_gating_score": res.get("final_gating_score")},
                 artifact_hashes={result_path.name: _sha256(result_path), **hashes})
    print(f"[replicate] {target['id']}: gate {res.get('final_gating_score')} "
          f"(reached={res.get('reached_threshold')}) in {res['wall_s'] / 60:.1f} min")
    return res


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    g = lambda f, d=None: argv[argv.index(f) + 1] if f in argv else d   # noqa: E731
    if cmd == "inject":
        cmd_inject(argv[1], int(g("--replicate", 2)), g("--site", "cluster-c"))
    elif cmd == "list":
        for c, r in all_jobs():
            print(c, "replicate", r)
        print(len(all_jobs()), "injections")
    else:
        print(__doc__)
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
