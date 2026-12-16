"""Re-derive a 7B tuning result from the first N trials of its study (author decision 2026-11-30).

Why: the Cluster-d 7B synthetic tune chunks were submitted without dependencies, so 3 processes ran one SQLite study at
once and each computed "trials to do" = 20 -> 58 trials for dpo_idk and ga_graddiff instead of the registered 20.
The author chose to re-derive the frozen result from the first 20 trials (by trial number = order asked; for these
studies the same set as the first 20 completed) instead of disclosing a 58-trial search.

Rule = cmd_tune's own: best = the completed trial with the lowest value among trials 0..N-1 (ties -> lowest number,
as optuna's best_trial); cleared_floor = best utility >= config.UTILITY_FLOOR_RATIO. The original JSON is kept as
<name>.orig-<k>trials-<date>.json (never overwritten); the study .db is untouched. One chain entry per method.

  python -m tools.rederive_tune_first_n <method> [<method> ...] [--domain synthetic] [--n 20] [--apply]
Without --apply: prints what would change, writes nothing.
"""
from __future__ import annotations

import datetime as _dt
import json
import sys

from pipeline import audit, config
from pipeline import revision_7b as r7
from pipeline import revision_stage3 as s3

ACTION = "7b-tune-rederived-first-n"


def rederive(domain: str, method: str, n: int, apply: bool) -> None:
    c = r7.cell(domain)
    f = r7.TUNE_DIR / f"{c}__{method}.json"
    row = json.loads(f.read_text(encoding="utf-8"))
    if row.get("rederived"):
        print(f"{method}: already re-derived ({row['rederived']['rule']}); nothing to do")
        return
    trials = sorted(row["trials"], key=lambda t: t["number"])
    k = len(trials)
    if k <= n:
        print(f"{method}: {k} trials <= {n}; nothing to re-derive")
        return
    first = trials[:n]
    if [t["number"] for t in first] != list(range(n)) or any(t.get("value") is None for t in first):
        raise SystemExit(f"{method}: trials 0..{n - 1} are not all present and complete; stop")
    best = min(first, key=lambda t: (t["value"], t["number"]))
    util = best.get("utility")
    old_best = [t["number"] for t in trials if t["params"] == row["best_params"] and t["value"] == row["best_value"]]
    distinct = len({json.dumps(t["params"], sort_keys=True) for t in first})
    new = dict(row)
    new.update({"n_trials": n, "best_params": best["params"], "best_forget_score": best.get("forget_score"),
                "best_utility": util, "best_value": best["value"],
                "cleared_floor": (util or 0.0) >= config.UTILITY_FLOOR_RATIO, "trials": first})
    stamp = _dt.date.today().strftime("%Y%m%d")
    orig = f.with_name(f"{f.stem}.orig-{k}trials-{stamp}.json")
    new["rederived"] = {
        "rule": f"first {n} trials by number (order asked); best = lowest value, ties lowest number",
        "reason": f"concurrent chunks without dependencies ran {k} trials instead of {n}; author chose re-derivation",
        "trials_in_study": k, "distinct_param_sets_in_first_n": distinct,
        "original_best_trial": old_best, "original_best_value": row["best_value"],
        "original_cleared_floor": row["cleared_floor"], "original_file": orig.name,
        "original_sha256": s3._sha256_file(f), "new_best_trial": best["number"],
        "wall_s_note": "wall_s is the original (all-trial) wall time", "at": s3._now()}
    print(f"{method}: {k} -> {n} trials ({distinct} distinct); best #{old_best} value {row['best_value']} "
          f"cleared {row['cleared_floor']}  ->  best #{best['number']} value {best['value']} "
          f"util {util} cleared {new['cleared_floor']}  params {best['params']}")
    if not apply:
        return
    if orig.exists():
        raise SystemExit(f"{orig.name} exists; refusing to overwrite")
    orig.write_bytes(f.read_bytes())
    s3._write_json(f, new)
    h = audit.append("revision-7b", ACTION,
                     {"cell": c, "method": method, "n": n, "trials_in_study": k,
                      "distinct_param_sets_in_first_n": distinct, "original_best_trial": old_best,
                      "new_best_trial": best["number"], "best_value": best["value"],
                      "cleared_floor": new["cleared_floor"], "original_cleared_floor": row["cleared_floor"],
                      "note": "author decision 2026-11-30; tuning-chunk concurrency fix (chunks now afterany-chained)"},
                     artifact_hashes={f.name: s3._sha256_file(f), orig.name: s3._sha256_file(orig)})
    print(f"{method}: written; chain {h[:12]}")


def main(argv: list[str]) -> None:
    g = lambda flag, d: argv[argv.index(flag) + 1] if flag in argv else d   # noqa: E731
    domain, n, apply = g("--domain", "synthetic"), int(g("--n", 20)), "--apply" in argv
    skip = {g("--domain", None), g("--n", None)}
    methods = [a for a in argv if not a.startswith("--") and a not in skip]
    if not methods:
        print(__doc__)
        raise SystemExit(2)
    for m in methods:
        rederive(domain, m, n, apply)


if __name__ == "__main__":
    main(sys.argv[1:])
