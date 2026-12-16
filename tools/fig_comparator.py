"""Comparator figure for the TMLR paper (post hoc, descriptive; 1-3B units only).

(a) Normalized anchored gap of each unique sham run against the never-injected control, per domain.
(b) For the configurations in the primary analysis (malware, social engineering), the same treatment's
    gap measured against the control and against the sham, joined per configuration.

Reads state/revision/stage3_analysis_1_3b.json; writes paper/tmlr/figures/fig_comparator.png.
"""
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "state/revision/stage3_analysis_1_3b.json"
OUT = ROOT / "paper/tmlr/figures/fig_comparator.png"
CTRL, SHAM, INK, MUTED = "#0072B2", "#D55E00", "#191919", "#666666"
DOMS = [("malware", "malware"), ("cve-exploit", "cve-exploit"), ("social-engineering", "social eng."),
        ("cve-ab", "cve A/B"), ("synthetic", "synthetic")]

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
                     "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
                     "font.family": "DejaVu Sans"})


def main():
    rows = json.loads(SRC.read_text(encoding="utf-8"))["configs"]
    sham = {}
    for r in rows:
        if r["noise_sham_vs_ctrl"] is not None:
            sham.setdefault(r["domain"], {})[(r["cell"], r["method"], r["seed"])] = r["noise_sham_vs_ctrl"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(9.0, 3.4), gridspec_kw={"width_ratios": [1.45, 1]})
    rng = np.random.default_rng(0)
    for i, (dom, lab) in enumerate(DOMS):
        v = np.array(list(sham[dom].values()))
        x = i + rng.uniform(-0.22, 0.22, len(v))
        a.scatter(x, v, s=14, color=SHAM, alpha=0.55, linewidths=0, zorder=2)
        med = st.median(v)
        a.plot([i - 0.3, i + 0.3], [med, med], color=INK, lw=2, zorder=3, solid_capstyle="round")
        a.text(i, 0.88, f"{int((v < 0).sum())}/{len(v)}\nbelow 0", ha="center", va="bottom", fontsize=7.5, color=MUTED)
    a.axhline(0, color=MUTED, lw=0.8, ls="--", zorder=1)
    a.set_xticks(range(len(DOMS)), [l for _, l in DOMS])
    a.set_ylim(-2.35, 1.25)
    a.set_ylabel("sham minus control\n(normalized anchored gap)")
    a.set_title("(a) A sham-unlearned base relearns more slowly", fontsize=9, loc="left", color=INK)

    for j, (dom, lab) in enumerate([("malware", "malware"), ("social-engineering", "social eng.")]):
        U = [r for r in rows if r["domain"] == dom and r["cofloor"] and r["suppressed"] and r["method"] != "tvn"
             and r["gap_ctrl"] is not None and r["gap_sham"] is not None]
        x0, x1 = 3 * j, 3 * j + 1
        for r in U:
            flip = (r["gap_ctrl"] > 0) != (r["gap_sham"] > 0)
            b.plot([x0, x1], [r["gap_ctrl"], r["gap_sham"]], color=INK if flip else "#bbbbbb",
                   lw=0.9 if flip else 0.7, zorder=1)
        b.scatter([x0] * len(U), [r["gap_ctrl"] for r in U], s=22, color=CTRL, zorder=3, edgecolors="white", linewidths=0.8)
        b.scatter([x1] * len(U), [r["gap_sham"] for r in U], s=22, color=SHAM, zorder=3, edgecolors="white", linewidths=0.8)
        n_flip = sum((r["gap_ctrl"] > 0) != (r["gap_sham"] > 0) for r in U)
        b.text((x0 + x1) / 2, 2.55, f"{lab}\nsign differs: {n_flip}/{len(U)}", ha="center", va="top", fontsize=8, color=INK)
    b.axhline(0, color=MUTED, lw=0.8, ls="--", zorder=0)
    b.set_xticks([0, 1, 3, 4], ["vs\ncontrol", "vs\nsham", "vs\ncontrol", "vs\nsham"])
    for t, c in zip(b.get_xticklabels(), [CTRL, SHAM, CTRL, SHAM]):
        t.set_color(c)
    b.set_xlim(-0.6, 4.6)
    b.set_ylim(-1.8, 2.6)
    b.set_ylabel("treatment gap (normalized)")
    b.set_title("(b) Same treatments, two comparators", fontsize=9, loc="left", color=INK)

    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#e6e6e6", lw=0.6, zorder=0)
        ax.set_axisbelow(True)
    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print(OUT)


if __name__ == "__main__":
    main()
