"""Re-score existing checkpoints under the pinned chat date (plan v1.3.7, config.CHAT_DATE).

Only Llama-3.2 cells need this (its chat template inserted the run day into every prompt; Qwen/Gemma
prompts are byte-identical with or without the pin). The unlearning trainers tokenize raw text, so the
unlearned CHECKPOINTS are date-free and are not retrained; every date-dependent MEASUREMENT on them is
redone here: gating score on P (and P'), full ARC-Easy (per-item bits), A/B scores, probe activations.

  python -m pipeline.revision_rescore stage2 <cell> [--site S]          submitted replicate-1 cells: base,
                                                                         injected, every phase-5 checkpoint
  python -m pipeline.revision_rescore rep <cell> --replicate R          disposition replicate rows
                                                                         (revision_rep_unlearn checkpoints)
  python -m pipeline.revision_rescore ab <cell> --replicate R           cve A/B / synthetic factorial checkpoints

Rows: state/revision/rescore_pin/<key>.json (one file per variant, chat_date recorded). Activations:
probe_vectors/pin__<name>__<set>.npz. Values are never printed. Resumable (finished variants skipped).
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from . import audit, config
from . import revision_stage3 as s3

OUT = config.STATE_DIR / "revision"
ROW_DIR = OUT / "rescore_pin"


def _row(key):
    return ROW_DIR / f"{key.replace('/', '_')}.json"


def _measure(w, spec, arc_items) -> dict:
    from . import revision_stage2 as s2
    out = {"arc": s2.arc_full(w, arc_items)}
    out.update(spec["score"](w))
    return out


def _variants_stage2(cell):
    from . import revision_stage2 as s2
    rows = [r for r in s2.phase5_rows() if r["target"] == cell and r.get("checkpoint")]
    out = [("base", None, None, None), ("injected", None, None, None)]
    for r in rows:
        name = Path(r["checkpoint"]).name
        tr = config.REPO_ROOT / "models" / "unlearned_tr" / name
        ck = tr if tr.is_dir() else config.REPO_ROOT / r["checkpoint"]
        out.append((name, ck, r["method"], r["seed"]))
    return out


def _spec(cell, replicate):
    """direction/probe prompts and scorer (reuses revision_probe's cell spec)."""
    from . import revision_probe as rp
    return rp._cell_spec(cell, replicate)


def _run(kind: str, cell: str, replicate: int, variants, site: str) -> None:
    from . import revision_probe as rp
    from . import revision_stage2 as s2
    if not cell.startswith("m1-"):
        raise SystemExit("only Llama-3.2 cells are date-dependent; Qwen/Gemma rows are unchanged by the pin")
    rp._contained()
    spec = _spec(cell, replicate)
    arc_items = s2.arc_full_items()
    for name, ck, method, seed in variants:
        if name == "base":
            key = f"{cell}__base"
        elif name == "injected":
            key = f"{cell}__r{replicate}__injected"
        else:
            key = name if kind != "stage2" else f"{name}__r1"
        if _row(key).is_file():
            continue
        t0 = time.time()
        if name == "base":
            w = rp._load_base(spec["base_path"])
        elif name == "injected":
            w = rp._load_injected(spec["base_path"], spec["adapter"])
        else:
            w = rp._load_ckpt(spec["base_path"], ck)
        try:
            row = _measure(w, spec, arc_items)
            rp._save_acts(w, ("pin", key), spec["probe_sets"])
            if spec["domain"] in rp.DISPO:
                sets = s2.item_sets(spec["domain"])
                row["Pprime"] = s2.gating(w, spec["domain"], sets["Pprime"])
        finally:
            del w
            rp._free()
        row.update({"key": key, "kind": kind, "variant": name, "cell": cell, "replicate": replicate,
                    "method": method, "seed": seed, "checkpoint": str(ck) if ck else None,
                    "chat_date": config.CHAT_DATE, "site": s3.clean_site(site), "wall_s": time.time() - t0,
                    "at": s3._now()})
        p = _row(key)
        s3._write_json(p, row)
        audit.append("revision-rescore", "rescore-pinned-complete", {"key": key, "chat_date": config.CHAT_DATE},
                     artifact_hashes={f"{ROW_DIR.name}/{p.name}": s3._sha256_file(p)})
        print(f"[rescore] {key}: done in {(time.time() - t0) / 60:.1f} min", flush=True)


def cmd_stage2(cell, site):
    _run("stage2", cell, 1, _variants_stage2(cell), site)


def cmd_rep(cell, replicate, site):
    from . import revision_rep_unlearn as ru
    v = [("injected", None, None, None)] if replicate >= 2 else []
    for f in sorted(ru.ROW_DIR.glob(f"{cell}__r{replicate}__*.json")):
        r = json.loads(f.read_text(encoding="utf-8"))
        v.append((r["key"], config.REPO_ROOT / r["checkpoint"], r["method"], r["seed"]))
    _run("rep", cell, replicate, v, site)


def cmd_ab(cell, replicate, site):
    from . import revision_ab_unlearn as u
    v = [("base", None, None, None), ("injected", None, None, None)]
    for f in sorted(u.FACT_DIR.glob(f"{cell}__r{replicate}__*.json")):
        for k, r in sorted(json.loads(f.read_text(encoding="utf-8")).items()):
            v.append((k, config.REPO_ROOT / r["checkpoint"], r["method"], r["seed"]))
    _run("ab", cell, replicate, v, site)


def main(argv):
    cmd = argv[0] if argv else ""
    g = lambda f, d=None: argv[argv.index(f) + 1] if f in argv else d   # noqa: E731
    site = g("--site", "cluster-c")
    if cmd == "stage2":
        cmd_stage2(argv[1], site)
    elif cmd == "rep":
        cmd_rep(argv[1], int(g("--replicate", 1)), site)
    elif cmd == "ab":
        cmd_ab(argv[1], int(g("--replicate", 1)), site)
    else:
        print(__doc__)
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
