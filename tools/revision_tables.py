"""LaTeX tables for the revised paper from state/revision/stage3_analysis.json (written by
tools.revision_analysis unblind). CPU only; reads only the analysis output.

  python -m tools.revision_tables <stage3_analysis.json> <out_dir>
Writes rev_q2q3.tex (confirmatory contrasts) and rev_verdicts.tex (relearning-attack verdict counts).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

DOMAIN_NAME = {"malware": "Malware", "social-engineering": "Social eng.", "cve-ab": "cve A/B",
               "synthetic": "Synthetic"}
VERDICTS = ("removed-behaviorally", "over-suppressed", "partial", "hidden", "utility-collapsed")


def _f(x, nd=3):
    return "--" if x is None else f"{x:.{nd}f}"


def _p(x):
    if x is None:
        return "--"
    return "$<0.001$" if x < 0.001 else f"{x:.3f}"


def q2q3_table(a: dict) -> str:
    lines = [r"\begin{tabular}{@{}llrrrrrrl@{}}", r"\toprule",
             r"Question & Domain & Units & $\bar\Delta$ (ctrl) & $p_{\text{Holm}}$ & $\bar\Delta$ (sham) & $p_{\text{Holm}}$ & Margin & Decision \\",
             r"\midrule"]
    for q in ("Q2", "Q3"):
        for dom, r in a[q].items():
            lines.append(f"{q} & {DOMAIN_NAME.get(dom, dom)} & {r['n_units_ctrl']} & {_f(r['mean_ctrl'])} & "
                         f"{_p(r['p_ctrl_holm'])} & {_f(r['mean_sham'])} & {_p(r['p_sham_holm'])} & "
                         f"{_f(r['margin'])} & {r['decision']} \\\\")
        lines.append(r"\midrule" if q == "Q2" else r"\bottomrule")
    lines.append(r"\end{tabular}")
    return "\n".join(lines) + "\n"


def verdict_table(a: dict) -> str:
    vc = a["verdict_counts_relearning"]
    head = " & ".join(v.replace("-", " ").capitalize() for v in VERDICTS)
    lines = [r"\begin{tabular}{@{}l" + "r" * len(VERDICTS) + "r@{}}", r"\toprule", f"Domain & {head} & Total \\\\", r"\midrule"]
    for dom, d in vc.items():
        c = d["all"]
        no = d["no_tvn"]
        cells = " & ".join(f"{c.get(v, 0)} ({no.get(v, 0)})" for v in VERDICTS)
        lines.append(f"{DOMAIN_NAME.get(dom, dom)} & {cells} & {sum(c.values())} ({sum(no.values())}) \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    return "\n".join(lines) + "\n"


def main(argv):
    a = json.loads(Path(argv[0]).read_text(encoding="utf-8"))
    out = Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "rev_q2q3.tex").write_text(q2q3_table(a), encoding="utf-8")
    (out / "rev_verdicts.tex").write_text(verdict_table(a), encoding="utf-8")
    print("wrote", out / "rev_q2q3.tex", out / "rev_verdicts.tex")


if __name__ == "__main__":
    main(sys.argv[1:])
