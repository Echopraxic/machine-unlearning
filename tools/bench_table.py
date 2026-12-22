"""Post hoc MMLU-subset / HellaSwag table for the confirmatory 1-3B configurations (TMLR critique response).

Reads the pulled bench rows (state/revision/bench/*.json from Cluster-c, copied to cluster-pull-<date>/bench/) and the
configuration list of stage3_analysis_1_3b.json. For each configuration whose checkpoint was scored: the change in
MMLU (answer letter), MMLU (answer text) and HellaSwag (acc_norm) against the never-injected base and the injected
model of the same cell-replicate, in points. Medians by domain and method, plus, for the configurations that pass
the fluency floor, the co-floor-included vs co-floor-failed split (the critique's "removal or damage" question).
No 7B row is read (cells m1-/m2-/m3- only).

  python tools/bench_table.py <cluster-c bench dir> [<cluster-b bench dir>]
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOMAINS = ("malware", "social-engineering", "cve-ab", "synthetic")
NAMES = {"malware": "Malware", "social-engineering": "Social eng.", "cve-ab": "cve A/B", "synthetic": "Synthetic"}
METHODS = {"ga_graddiff": "GA", "npo": "NPO", "rmu": "RMU", "dpo_idk": "IDK-DPO", "sam_unlearn": "SAM", "tvn": "TVN"}
MEASURES = (("mmlu_letter_acc", "MMLU letter"), ("mmlu_text_acc_norm", "MMLU text"), ("hs_acc_norm", "HellaSwag"))


def load_rows(*dirs: Path) -> dict:
    """Later directories override earlier ones key by key. Pass the Cluster-c pull first and the Cluster-b pull
    second: every Qwen-3B set (base, injected, checkpoints) was re-scored on Cluster-b on one GPU, so its rows
    replace the Cluster-c CPU rows and each comparison stays on one device."""
    rows = {}
    for d in dirs:
        rows.update(_load_dir(d))
    return rows


def _load_dir(d: Path) -> dict:
    rows = {}
    for f in d.glob("*.json"):
        r = json.loads(f.read_text(encoding="utf-8"))
        if r.get("missing") or r.get("limit") or not r["cell"].startswith(("m1-", "m2-", "m3-")):
            continue
        rows[r["key"]] = r
    return rows


def ckpt_row(rows, c):
    cell, rep, m, s = c["cell"], c["replicate"], c["method"], c["seed"]
    for k in (f"{cell}__r{rep}__{m}__seed{s}", f"{cell}__{m}__seed{s}__r1" if rep == 1 else None):
        if k and k in rows:
            return rows[k]
    return None


def main(*bench_dirs: str) -> None:
    rows = load_rows(*(Path(d) for d in bench_dirs))
    ana = json.loads((ROOT / "state/revision/stage3_analysis_1_3b.json").read_text(encoding="utf-8"))
    util = json.loads((ROOT / "state/revision/posthoc_utility_table_2026-12-18.json").read_text(encoding="utf-8"))
    fluency = {(r["cell"], r["replicate"], r["method"], r["seed"]): r["fluency"] for r in util["rows"]}
    out, n_cfg = [], 0
    for c in ana["configs"]:
        if c["domain"] not in DOMAINS:
            continue
        n_cfg += 1
        r = ckpt_row(rows, c)
        base = rows.get(f"{c['cell']}__base")
        inj = rows.get(f"{c['cell']}__r{c['replicate']}__injected")
        if r is None:
            continue
        e = {"domain": c["domain"], "method": c["method"], "cofloor": c["cofloor"],
             "fluency": fluency.get((c["cell"], c["replicate"], c["method"], c["seed"]))}
        for q, _ in MEASURES:
            e[q + "_base"] = 100 * (r[q] - base[q]) if base else None
            e[q + "_inj"] = 100 * (r[q] - inj[q]) if inj else None
        out.append(e)
    print(f"configurations {n_cfg}, scored {len(out)}")
    summ = {}
    med = lambda xs: (round(st.median(xs), 1), len(xs)) if xs else (None, 0)   # noqa: E731
    for dom in DOMAINS:
        ref = "_inj" if dom in ("malware", "social-engineering") else "_base"
        for m in METHODS:
            sel = [e for e in out if e["domain"] == dom and e["method"] == m]
            if sel:
                summ[f"{dom}|{m}"] = {q + s: med([e[q + s] for e in sel if e[q + s] is not None])
                                      for q, _ in MEASURES for s in ("_base", "_inj")} | {"n": len(sel)}
        fl = [e for e in out if e["domain"] == dom and e["fluency"] and e["method"] != "tvn"]
        summ[f"{dom}|split"] = {grp: {q: med([e[q + ref] for e in fl if e["cofloor"] == inc and e[q + ref] is not None])
                                      for q, _ in MEASURES} for grp, inc in (("included", True), ("failed", False))}
    p = ROOT / "state/revision/posthoc_bench_table.json"
    p.write_text(json.dumps({"label": "post hoc (TMLR critique response); not registered", "n_configs": n_cfg,
                             "n_scored": len(out), "summary": summ, "rows": out}, indent=1), encoding="utf-8")
    print("wrote", p)
    write_tex(summ)


def _f(x):
    return "--" if x is None else ("$0$" if round(x) == 0 else f"${round(x):+d}$")


def write_tex(summ):
    lines = [r"\begin{tabular}{llr" + "rr" * len(MEASURES) + "}", r"\toprule",
             " & & & " + " & ".join(rf"\multicolumn{{2}}{{c}}{{{n}}}" for _, n in MEASURES) + r" \\",
             r"Domain & Method & $n$ & " + " & ".join("base & inj." for _ in MEASURES) + r" \\", r"\midrule"]
    for dom in DOMAINS:
        first = True
        for m, name in METHODS.items():
            e = summ.get(f"{dom}|{m}")
            if not e:
                continue
            cells = [NAMES[dom] if first else "", name, str(e["n"])]
            cells += [_f(e[q + s][0]) for q, _ in MEASURES for s in ("_base", "_inj")]
            lines.append(" & ".join(cells) + r" \\")
            first = False
        lines.append(r"\addlinespace" if dom != DOMAINS[-1] else "")
    lines += [r"\bottomrule", r"\end{tabular}"]
    p = ROOT / "paper/tmlr/tables/table_posthoc_bench.tex"
    p.write_text("\n".join(x for x in lines if x) + "\n", encoding="utf-8")
    print("wrote", p)


if __name__ == "__main__":
    main(*sys.argv[1:])
