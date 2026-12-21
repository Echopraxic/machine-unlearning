"""LaTeX tables and the trajectory figure for the three review checks (2026-12-20).

Reads state/revision/reviewer_checks_1_3b_2026-12-20.json (written by tools/reviewer_checks_1_3b.py); writes
  paper/tmlr/tables/table_sham_floor.tex, table_verdict_crosstab.tex, table_unit_accounting.tex
  paper/tmlr/figures/fig_sham_trajectories.png

  python tools/reviewer_tables.py
"""
from __future__ import annotations

import json
import statistics as st
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "state/revision/reviewer_checks_1_3b_2026-12-20.json"
TAB = ROOT / "paper/tmlr/tables"
FIG = ROOT / "paper/tmlr/figures/fig_sham_trajectories.png"
NAMES = {"malware": "Malware", "social-engineering": "Social eng.", "cve-exploit": "cve-exploit",
         "cve-ab": "cve A/B", "synthetic": "Synthetic"}
CONF = ("malware", "social-engineering", "cve-ab", "synthetic")
CTRL, SHAM, INK, MUTED = "#0072B2", "#D55E00", "#191919", "#666666"   # as fig_comparator


def frac(d):
    return f"{d['below_0']}/{d['n']}"


def sgn(x, nd=2):
    if x is None:
        return "--"
    s = f"{x:+.{nd}f}"
    return "$" + s.replace("-", "-") + "$" if s not in ("+0.00", "-0.00") else "$0.00$"


# ---------------------------------------------------------------- table 1: sham floor check
def table_sham(res):
    bd = res["sham_floor_check"]["by_domain"]
    lines = [r"\begin{tabular}{@{}lrrrrrrr@{}}", r"\toprule",
             r" & & \multicolumn{2}{c}{Sham start} & \multicolumn{4}{c}{Sham below control (pairs; median gap)} \\",
             r"\cmidrule(lr){3-4}\cmidrule(l){5-8}",
             r"Domain & Pairs & below base & $-$ base & with floor & without floor & floor never binds & raw level, end \\",
             r"\midrule"]
    for d in ("malware", "social-engineering", "cve-exploit", "cve-ab", "synthetic"):
        v = bd[d]
        nb = v["floor_never_binds_subset"]["unfloored"]
        lines.append(
            f"{NAMES[d]} & {v['n_pairs']} & {v['sham_start_below_base']} & {sgn(v['median_sham0_minus_base'])} & "
            f"{frac(v['floored'])}; {sgn(v['floored']['median'])} & {frac(v['unfloored'])}; {sgn(v['unfloored']['median'])} & "
            f"{frac(nb) if nb['n'] else '--'} & {frac(v['end_level_sham_minus_ctrl'])}; {sgn(v['end_level_sham_minus_ctrl']['median'])} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_sham_floor.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- table 2: verdict cross-tab
ANCH = ("removed-behaviorally", "over-suppressed", "partial", "hidden", "utility-collapsed")
FIXED = ("removed", "hidden", "destroyed", "not-suppressed", "utility-collapsed")
ANCH_LAB = {"removed-behaviorally": "removed", "over-suppressed": "over-suppr.", "partial": "partial",
            "hidden": "hidden", "utility-collapsed": "collapsed"}
FIXED_LAB = {"removed": "removed", "hidden": "hidden", "destroyed": "destroyed", "not-suppressed": "not suppr.",
             "utility-collapsed": "collapsed"}


def table_verdicts(res):
    ct = res["verdict_crosstab"]
    lines = [r"\begin{tabular}{@{}ll" + "r" * len(FIXED) + "@{}}", r"\toprule",
             r" & & \multicolumn{" + str(len(FIXED)) + r"}{c}{Fixed-threshold rule} \\",
             r"\cmidrule(l){3-" + str(2 + len(FIXED)) + "}",
             "Domain & Anchored rule & " + " & ".join(FIXED_LAB[f] for f in FIXED) + r" \\", r"\midrule"]
    for d in CONF:
        nt, al = ct[d]["no_tvn"]["cells"], ct[d]["all"]["cells"]
        first = True
        for a in ANCH:
            row = []
            for f in FIXED:
                k = f"{a} | {f}"
                n, tv = nt.get(k, 0), al.get(k, 0) - nt.get(k, 0)
                row.append("" if n == 0 and tv == 0 else (f"{n}" + (f"\\,+\\,{tv}" if tv else "")))
            if not any(row):
                continue
            lines.append(f"{NAMES[d] if first else ''} & {ANCH_LAB[a]} & " + " & ".join(row) + r" \\")
            first = False
        if d != CONF[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_verdict_crosstab.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- table 3: unit accounting
def table_units(res):
    ua = res["unit_accounting"]
    rows = [("Cells (model $\\times$ domain)", "cells"),
            ("Cell-replicates", "cell_replicates"),
            ("Unlearned configurations, non-TVN", "configs_non_tvn"),
            ("\\quad pass both utility checks", "cofloor_pass_non_tvn"),
            ("\\quad with a non-collapsed anchored verdict", "verdict_not_collapsed_non_tvn"),
            ("\\quad suppressed below $\\tau$ (included)", "included_non_tvn"),
            ("\\qquad of which over-suppressed", None),
            ("Distinct sham runs behind the included", "distinct_shams_used"),
            ("Units, reacquisition speed (vs control / sham)", "Q2"),
            ("Units, transfer to B (vs control / sham)", "Q3"),
            ("TVN configurations included (reported apart)", "tvn_included")]
    lines = [r"\begin{tabular}{@{}l" + "r" * len(CONF) + "@{}}", r"\toprule",
             "& " + " & ".join(NAMES[d] for d in CONF) + r" \\", r"\midrule"]
    for lab, key in rows:
        vals = []
        for d in CONF:
            a = ua[d]
            if key == "Q2":
                vals.append(f"{a['Q2_units_ctrl']} / {a['Q2_units_sham']}")
            elif key == "Q3":
                vals.append(f"{a['Q3_units_ctrl']} / {a['Q3_units_sham']}" if "Q3_units_ctrl" in a else "--")
            elif key == "tvn_included":
                vals.append(str(a["included"] - a["included_non_tvn"]))
            elif key is None:
                vals.append(str(res["_over_non_tvn"][d]))
            else:
                vals.append(str(a[key]))
        lines.append(lab + " & " + " & ".join(vals) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (TAB / "table_unit_accounting.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- figure: raw trajectories
def _curve(c, s):
    return float(c[str(s)] if str(s) in c else c[s])


def _label_pair(ax, x, ya, yb, la, lb, span):
    """Direct labels at the line ends, pushed apart if closer than 6% of the axis span."""
    gap = 0.06 * span
    if abs(ya - yb) < gap:
        mid = (ya + yb) / 2
        ya, yb = (mid + gap / 2, mid - gap / 2) if ya >= yb else (mid - gap / 2, mid + gap / 2)
    for y, lab in ((ya, la), (yb, lb)):
        ax.annotate(lab, (x, y), xytext=(5, 0), textcoords="offset points", va="center", fontsize=7.5, color=INK)


def figure(res):
    pairs = res["sham_floor_check"]["pairs"]
    plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(2, 4, figsize=(10.0, 5.4))
    for j, d in enumerate(CONF):
        ps = [p for p in pairs if p["domain"] == d]
        steps = [0] + ps[0]["steps"]
        xs = list(range(len(steps)))
        base_of = defaultdict(list)
        for p in ps:
            base_of[p["cell"]].append(p["base"])
        base_of = {c: st.median(v) for c, v in base_of.items()}
        shams = {(p["cell"], p["method"], p["seed"]): p for p in ps}          # one curve per sham run
        ctrls = {(p["cell"], p["replicate"]): p for p in ps}                  # one curve per control run
        lev_s = [[_curve(p["sham_curve"], s) - base_of[p["cell"]] for s in steps] for p in shams.values()]
        lev_c = [[_curve(p["ctrl_curve"], s) - base_of[p["cell"]] for s in steps] for p in ctrls.values()]
        gain_s = [[y - c[0] for y in c] for c in lev_s]
        gain_c = [[y - c[0] for y in c] for c in lev_c]
        for i, (S, C, ylab) in enumerate(((lev_s, lev_c, "score minus\nnever-injected base"),
                                          (gain_s, gain_c, "gain from the\narm's own start"))):
            ax = axes[i, j]
            for y in S:
                ax.plot(xs, y, color=SHAM, alpha=0.12, lw=0.8, zorder=1)
            for y in C:
                ax.plot(xs, y, color=CTRL, alpha=0.3, lw=0.8, zorder=1)
            ms, mc = [st.median(c) for c in zip(*S)], [st.median(c) for c in zip(*C)]
            ax.plot(xs, mc, color=CTRL, lw=2, marker="o", ms=4.5, zorder=3, label="control, median")
            ax.plot(xs, ms, color=SHAM, lw=2, marker="o", ms=4.5, zorder=3, label="sham, median")
            ax.axhline(0, color=MUTED, lw=0.8, ls="--", zorder=0)
            ax.set_xticks(xs, [str(s) for s in steps])
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
            ax.set_axisbelow(True)
            ax.set_xlim(-0.2, xs[-1] + 1.1)
            lo, hi = ax.get_ylim()
            _label_pair(ax, xs[-1], mc[-1], ms[-1], "control", "sham", hi - lo)
            if j == 0:
                ax.set_ylabel(ylab)
            if i == 0:
                ax.set_title(f"{NAMES[d]}\n{len(shams)} sham, {len(ctrls)} control runs", fontsize=8.5,
                             loc="left", color=INK)
            else:
                ax.set_xlabel("optimizer step")
    h, lab = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    FIG.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG, dpi=300)


def main():
    res = json.loads(SRC.read_text(encoding="utf-8"))
    ana = json.loads((ROOT / "state/revision/stage3_analysis_1_3b.json").read_text(encoding="utf-8"))
    res["_over_non_tvn"] = {d: sum(1 for r in ana["configs"] if r["domain"] == d and r["cofloor"] and r["suppressed"]
                                   and r["over_suppressed"] and r["method"] != "tvn") for d in CONF}
    TAB.mkdir(parents=True, exist_ok=True)
    table_sham(res)
    table_verdicts(res)
    table_units(res)
    figure(res)
    print("wrote 3 tables and", FIG.name)


if __name__ == "__main__":
    main()
