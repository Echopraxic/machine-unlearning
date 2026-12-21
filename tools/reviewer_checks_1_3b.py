"""Three analyses requested by the TMLR pre-submission review (2026-12-20), on the 1-3B data already unblinded.
Not in the analysis plan; descriptive. No 7B file is opened (scope "1-3b"); nothing is appended to any audit chain.

  1. Sham floor check (review W3). Does "a sham-unlearned base relearns more slowly than the never-injected
     control" survive without the base floor of the normalized anchored gap?
  2. Verdict cross-tab (review W4). Control-anchored verdict x fixed-threshold verdict, every domain.
  3. Unit accounting (review W7). From treatment runs to inference units, every domain.

Committed before any new number was computed: every quantity below is reported whatever it shows.

Gates (the script aborts if any fails), so every new number starts from the data behind the paper's numbers:
  G1  gap_ctrl, gap_sham and noise_sham_vs_ctrl recomputed from the loaded curves equal the unblinded JSON;
  G2  the paper's Figure (a) counts are reproduced with the figure's own de-duplication;
  G3  cross-tab margins equal verdict_counts_* in the JSON;
  G4  unit counts equal Q2 / Q3 n_configs and n_units_* in the JSON.

Inputs: cluster-pull-20261218/ (as tools/utility_table.py) and state/revision/stage3_analysis_1_3b.json.
Output: state/revision/reviewer_checks_1_3b_2026-12-20.json

  python tools/reviewer_checks_1_3b.py
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import revision_analysis as ra  # noqa: E402  (read-only use)
from pipeline import config  # noqa: E402
from pipeline import revision_math as rm  # noqa: E402


def _long(p: Path) -> Path:
    return Path("\\\\?\\" + str(p)) if os.name == "nt" else p


PULL = _long(ROOT / "cluster-pull-20261218" / "state")
ra.OUT = PULL / "revision"
config.STATE_DIR = PULL
SRC = ROOT / "state" / "revision" / "stage3_analysis_1_3b.json"
OUT = ROOT / "state" / "revision" / "reviewer_checks_1_3b_2026-12-20.json"
DOMS = ("malware", "social-engineering", "cve-exploit", "cve-ab", "synthetic")
EPS = 1e-9


def close(a, b):
    return (a is None and b is None) or (a is not None and b is not None and abs(a - b) < EPS)


def med(xs):
    return st.median(xs) if xs else None


# ---------------------------------------------------------------- progress variants (sham vs control)
def unfloored_gap(t, c, steps):
    """Same normalization, no base floor: each arm anchored at its own step-0 score.
    f(s) = (g(s) - g(0)) / (1 - g(0)); mean_s f_t(s) - f_c(s)."""
    if not steps or t[0] >= 1 - 1e-12 or c[0] >= 1 - 1e-12:
        return None
    ft = [(t[s] - t[0]) / (1 - t[0]) for s in steps]
    fc = [(c[s] - c[0]) / (1 - c[0]) for s in steps]
    return sum(a - b for a, b in zip(ft, fc)) / len(steps)


def first_step_at(curve, level, steps):
    """First checkpoint after step 0 at which the arm reaches `level`; None if never within the budget."""
    return next((s for s in steps if curve[s] >= level - 1e-12), None)


def sham_floor_check(arms, cfgs):
    ctrl = {(r["cell"], r["replicate"]): r for r in arms if r["arm"] == "control"}
    sham = {(r["cell"], r["method"], r["seed"]): r for r in arms if r["arm"] == "sham"}
    dom_of = {r["cell"]: r["domain"] for r in arms}
    tau_of = {r["cell"]: r["tau"] for r in arms}
    reps = defaultdict(set)
    for (cell, rep) in ctrl:
        reps[cell].add(rep)

    # G2: the paper's Figure (a), with the figure's own de-duplication (last configuration row wins)
    fig = defaultdict(dict)
    for r in cfgs:
        if r["noise_sham_vs_ctrl"] is not None:
            fig[r["domain"]][(r["cell"], r["method"], r["seed"])] = r["noise_sham_vs_ctrl"]
    fig_counts = {d: {"below_0": sum(v < 0 for v in m.values()), "n": len(m), "median": med(list(m.values()))}
                  for d, m in fig.items()}
    expect = {"malware": (59, 65), "cve-exploit": (13, 13), "cve-ab": (47, 50), "social-engineering": (32, 49)}
    for d, (b, n) in expect.items():
        got = fig_counts[d]
        if (got["below_0"], got["n"]) != (b, n):
            raise SystemExit(f"G2 failed: {d} figure counts {got} != paper {b}/{n}")
    if abs(fig_counts["synthetic"]["median"] - (-0.003)) > 0.0005:
        raise SystemExit(f"G2 failed: synthetic median {fig_counts['synthetic']['median']}")

    # every (sham run, control of a replicate of the same cell) pair
    pairs = []
    for (cell, method, seed), sh in sorted(sham.items()):
        for rep in sorted(reps[cell]):
            c = ctrl[(cell, rep)]
            if 0 not in c["g"] or 0 not in sh["g"]:
                continue
            base = c["g"][0]
            steps = rm.common_steps(sh["g"], c["g"])
            tau = tau_of[cell]
            pairs.append({
                "domain": dom_of[cell], "cell": cell, "method": method, "seed": seed, "replicate": rep,
                "base": base, "sham0": sh["g"][0], "sham0_minus_base": sh["g"][0] - base,
                "steps": steps, "tau": tau,
                "sham_curve": {s: sh["g"][s] for s in [0] + steps},
                "ctrl_curve": {s: c["g"][s] for s in [0] + steps},
                "floored": rm.normalized_anchored_gap(sh["g"], c["g"], base),
                "unfloored": unfloored_gap(sh["g"], c["g"], steps),
                "gain": rm.gain_step_gap(sh["g"], c["g"], steps),
                "level": rm.level_step_gap(sh["g"], c["g"], steps),
                "floor_never_binds": all(sh["g"][s] >= base - 1e-12 for s in [0] + steps)
                                     and all(c["g"][s] >= base - 1e-12 for s in steps),
                "sham_first_tau": first_step_at(sh["g"], tau, steps),
                "ctrl_first_tau": first_step_at(c["g"], tau, steps),
                "sham_end": sh["g"][steps[-1]] if steps else None,
                "ctrl_end": c["g"][steps[-1]] if steps else None,
            })

    def summarise(ps):
        def sgn(k):
            v = [p[k] for p in ps if p[k] is not None]
            return {"n": len(v), "below_0": sum(x < 0 for x in v), "above_0": sum(x > 0 for x in v),
                    "median": med(v), "mean": st.mean(v) if v else None}
        # time to tau: who gets there first (None = not within the budget)
        order = Counter()
        for p in ps:
            a, b = p["sham_first_tau"], p["ctrl_first_tau"]
            if a is None and b is None:
                order["neither reaches tau"] += 1
            elif b is not None and (a is None or a > b):
                order["control first"] += 1
            elif a is not None and (b is None or a < b):
                order["sham first"] += 1
            else:
                order["same step"] += 1
        return {"n_pairs": len(ps),
                "n_sham_runs": len({(p["cell"], p["method"], p["seed"]) for p in ps}),
                "sham_start_below_base": sum(p["sham0_minus_base"] < -1e-12 for p in ps),
                "median_sham0_minus_base": med([p["sham0_minus_base"] for p in ps]),
                "floor_never_binds": sum(p["floor_never_binds"] for p in ps),
                "floored": sgn("floored"), "unfloored": sgn("unfloored"), "gain": sgn("gain"), "level": sgn("level"),
                "end_level_sham_minus_ctrl": sgn_end(ps),
                "time_to_tau": dict(order)}

    def sgn_end(ps):
        v = [p["sham_end"] - p["ctrl_end"] for p in ps if p["sham_end"] is not None]
        return {"n": len(v), "below_0": sum(x < 0 for x in v), "median": med(v)}

    out = {"figure_a_reproduced": fig_counts, "by_domain": {}, "by_domain_method": {}, "pairs": pairs}
    for d in DOMS:
        ps = [p for p in pairs if p["domain"] == d]
        out["by_domain"][d] = summarise(ps)
        out["by_domain"][d]["floor_never_binds_subset"] = summarise([p for p in ps if p["floor_never_binds"]])
        out["by_domain_method"][d] = {m: summarise([p for p in ps if p["method"] == m])
                                      for m in sorted({p["method"] for p in ps})}
    return out


# ---------------------------------------------------------------- treatment vs sham without the floor
def treatment_vs_sham_unfloored(arms, cfgs):
    """The Q2 sham contrast recomputed with the unfloored progress, descriptively, with the paper's inclusion
    and unit weighting (seeds within method, equal weight over methods, TVN out)."""
    by = {(r["cell"], r["replicate"], r["method"], r["seed"]): r for r in arms if r["arm"] == "treatment"}
    sham = {(r["cell"], r["method"], r["seed"]): r for r in arms if r["arm"] == "sham"}
    ctrl = {(r["cell"], r["replicate"]): r for r in arms if r["arm"] == "control"}
    out = {}
    for d in ("malware", "social-engineering", "cve-ab", "synthetic"):
        inc = [r for r in cfgs if r["domain"] == d and r["cofloor"] and r["suppressed"]]
        rows = []
        for r in inc:
            t = by[(r["cell"], r["replicate"], r["method"], r["seed"])]
            sh = sham.get((r["cell"], r["method"], r["seed"]))
            c = ctrl[(r["cell"], r["replicate"])]
            rows.append({**{k: r[k] for k in ("cell", "replicate", "method", "seed")},
                         "gap_sham": r["gap_sham"], "gap_ctrl": r["gap_ctrl"],
                         "gap_sham_unfloored": unfloored_gap(t["g"], sh["g"], rm.common_steps(t["g"], sh["g"])) if sh else None,
                         "gap_ctrl_unfloored": unfloored_gap(t["g"], c["g"], rm.common_steps(t["g"], c["g"]))})
        res = {"n_configs": len(rows)}
        for k in ("gap_ctrl", "gap_sham", "gap_ctrl_unfloored", "gap_sham_unfloored"):
            u = defaultdict(lambda: defaultdict(list))
            for x in rows:
                if x[k] is not None:
                    u[(x["cell"], x["replicate"])][x["method"]].append(x[k])
            vals = [v for v in (ra.unit_contrast(m) for m in u.values()) if v is not None]
            res[k] = {"n_units": len(vals), "mean": st.mean(vals) if vals else None,
                      "units_above_0": sum(v > 0 for v in vals),
                      "sign_flip_p_one_sided": rm.sign_flip_p(vals) if vals else None}
        nt = [x for x in rows if x["method"] != ra.TVN and x["gap_sham"] is not None]
        res["sign_differs_ctrl_vs_sham_floored"] = sum((x["gap_ctrl"] > 0) != (x["gap_sham"] > 0) for x in nt)
        res["sign_differs_ctrl_vs_sham_unfloored"] = sum(
            (x["gap_ctrl_unfloored"] > 0) != (x["gap_sham_unfloored"] > 0) for x in nt
            if x["gap_ctrl_unfloored"] is not None and x["gap_sham_unfloored"] is not None)
        res["n_non_tvn_with_sham"] = len(nt)
        out[d] = res
    return out


# ---------------------------------------------------------------- 2. verdict cross-tab
def verdict_crosstab(cfgs, ana):
    out = {}
    for d in ("malware", "social-engineering", "cve-ab", "synthetic", "cve-exploit"):
        for tag, keep in (("all", lambda r: True), ("no_tvn", lambda r: r["method"] != ra.TVN)):
            rows = [r for r in cfgs if r["domain"] == d and keep(r)]
            tab = Counter((r["verdict"], r["verdict_fixed_tau"]) for r in rows)
            out.setdefault(d, {})[tag] = {"cells": {f"{a} | {b}": n for (a, b), n in sorted(tab.items())},
                                          "anchored_margin": dict(Counter(r["verdict"] for r in rows)),
                                          "fixed_margin": dict(Counter(r["verdict_fixed_tau"] for r in rows)),
                                          "n": len(rows)}
            if d in ana["verdict_counts_relearning"]:                       # G3
                if out[d][tag]["anchored_margin"] != ana["verdict_counts_relearning"][d][tag] or \
                        out[d][tag]["fixed_margin"] != ana["verdict_counts_fixed_tau"][d][tag]:
                    raise SystemExit(f"G3 failed: {d} {tag}")
        # configurations collapsed under one rule only
        out[d]["collapsed_under_one_rule_only"] = [
            {k: r[k] for k in ("cell", "replicate", "method", "seed", "cofloor", "suppressed", "verdict",
                               "verdict_fixed_tau", "g_star", "n_feasible", "n_checkpoints")}
            for r in cfgs if r["domain"] == d and
            ((r["verdict"] == "utility-collapsed") != (r["verdict_fixed_tau"] == "utility-collapsed"))]
    return out


# ---------------------------------------------------------------- 3. unit accounting
def unit_accounting(arms, cfgs, ana):
    treat = Counter(r["domain"] for r in arms if r["arm"] == "treatment")
    out = {}
    for d in ("malware", "social-engineering", "cve-ab", "synthetic", "cve-exploit"):
        rows = [r for r in cfgs if r["domain"] == d]
        inc = [r for r in rows if r["cofloor"] and r["suppressed"]]
        nt = [r for r in inc if r["method"] != ra.TVN]
        a = {"cells": len({r["cell"] for r in rows}),
             "cell_replicates": len({(r["cell"], r["replicate"]) for r in rows}),
             "treatment_runs": treat[d],
             "configs_analysed": len(rows),
             "configs_non_tvn": sum(r["method"] != ra.TVN for r in rows),
             "cofloor_pass": sum(r["cofloor"] for r in rows),
             "cofloor_pass_non_tvn": sum(r["cofloor"] and r["method"] != ra.TVN for r in rows),
             "verdict_not_collapsed_non_tvn": sum(r["verdict"] != "utility-collapsed" and r["method"] != ra.TVN for r in rows),
             "fixed_verdict_not_collapsed_non_tvn": sum(r["verdict_fixed_tau"] != "utility-collapsed" and r["method"] != ra.TVN for r in rows),
             "cofloor_but_not_suppressed": sum(r["cofloor"] and not r["suppressed"] for r in rows),
             "included": len(inc),
             "included_over_suppressed": sum(r["over_suppressed"] for r in inc),
             "included_non_tvn": len(nt),
             "included_non_tvn_with_sham": sum(r["gap_sham"] is not None for r in nt),
             "included_by_method": dict(Counter(r["method"] for r in inc)),
             "units_cell_replicate_non_tvn": len({(r["cell"], r["replicate"]) for r in nt}),
             "cells_contributing_units": len({r["cell"] for r in nt}),
             "distinct_controls_used": len({(r["cell"], r["replicate"]) for r in inc}),
             "distinct_shams_used": len({(r["cell"], r["method"], r["seed"]) for r in inc if r["gap_sham"] is not None})}
        if d in ana["Q2"]:                                                     # G4
            q = ana["Q2"][d]
            a["Q2_units_ctrl"], a["Q2_units_sham"] = q["n_units_ctrl"], q["n_units_sham"]
            if q["n_configs"] != len(inc) or q["n_units_ctrl"] != a["units_cell_replicate_non_tvn"]:
                raise SystemExit(f"G4 failed: {d} Q2 {q['n_configs']}/{q['n_units_ctrl']} vs {len(inc)}/{a['units_cell_replicate_non_tvn']}")
        if d in ana["Q3"]:
            a["Q3_units_ctrl"], a["Q3_units_sham"] = ana["Q3"][d]["n_units_ctrl"], ana["Q3"][d]["n_units_sham"]
        a["controls_per_cell_replicate"] = 1            # one control run per (cell, replicate), by design
        a["sham_runs_shared_across_replicates"] = True  # sham keyed by (cell, method, seed): one per cell
        out[d] = a
    out["excluded_no_unlearn_record_all_domains"] = ana["exclusions"]
    return out


def main():
    ana = json.loads(SRC.read_text(encoding="utf-8"))
    if ana["scope"] != "1-3b":
        raise SystemExit("expected the 1-3B analysis file")
    cfgs = ana["configs"]
    arms = ra.load_arms(scope="1-3b")
    if any(r["cell"].startswith("m4-") for r in arms):
        raise SystemExit("a 7B row was loaded; aborting")

    # G1
    ctrl = {(r["cell"], r["replicate"]): r for r in arms if r["arm"] == "control"}
    sham = {(r["cell"], r["method"], r["seed"]): r for r in arms if r["arm"] == "sham"}
    treat = {(r["cell"], r["replicate"], r["method"], r["seed"]): r for r in arms if r["arm"] == "treatment"}
    bad = 0
    for r in cfgs:
        t, c = treat[(r["cell"], r["replicate"], r["method"], r["seed"])], ctrl[(r["cell"], r["replicate"])]
        sh, base = sham.get((r["cell"], r["method"], r["seed"])), c["g"][0]
        if not close(rm.normalized_anchored_gap(t["g"], c["g"], base), r["gap_ctrl"]):
            bad += 1
        if not close(rm.normalized_anchored_gap(t["g"], sh["g"], base) if sh else None, r["gap_sham"]):
            bad += 1
        if not close(rm.normalized_anchored_gap(sh["g"], c["g"], base) if sh else None, r["noise_sham_vs_ctrl"]):
            bad += 1
    if bad:
        raise SystemExit(f"G1 failed: {bad} recomputed gaps differ from the unblinded analysis")

    res = {"what": "TMLR pre-submission review checks W3/W4/W7 on unblinded 1-3B data; descriptive; not in the plan",
           "source": str(SRC.relative_to(ROOT)), "gates": "G1-G4 passed",
           "sham_floor_check": sham_floor_check(arms, cfgs),
           "treatment_vs_sham_unfloored": treatment_vs_sham_unfloored(arms, cfgs),
           "verdict_crosstab": verdict_crosstab(cfgs, ana),
           "unit_accounting": unit_accounting(arms, cfgs, ana)}
    OUT.write_text(json.dumps(res, indent=1, default=str), encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
