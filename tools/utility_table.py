"""Post hoc benign-utility table for the confirmatory 1-3B configurations (TMLR critique response, 2026-12-18).

For every configuration in stage3_analysis_1_3b.json (four confirmatory domains), the change against BOTH the
never-injected base and the injected model in: ARC-Easy scored by answer letter (the co-floor's scoring), ARC-Easy
scored by answer text, and the WikiText-2 perplexity ratio (§14.15(c) rows). No new measurement; no 7B file is read.
Inputs: cluster-pull-20261218/ (1-3B records copied from Cluster-c, verified against the unblinding chain entry).

The script aborts unless its letter-scored values reproduce the analysis's co-floor flag for every configuration.

  python tools/utility_table.py
"""
from __future__ import annotations

import json
import os
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import revision_analysis as ra  # noqa: E402
from pipeline import config  # noqa: E402


def _long(p: Path) -> Path:            # arm-file paths exceed Windows' 260-character limit
    return Path("\\\\?\\" + str(p)) if os.name == "nt" else p


PULL = _long(ROOT / "cluster-pull-20261218" / "state")
ra.OUT = PULL / "revision"
config.STATE_DIR = PULL
DOMAINS = ("malware", "social-engineering", "cve-ab", "synthetic")
NAMES = {"malware": "Malware", "social-engineering": "Social eng.", "cve-ab": "cve A/B", "synthetic": "Synthetic"}
METHODS = {"ga_graddiff": "GA", "npo": "NPO", "rmu": "RMU", "dpo_idk": "IDK-DPO", "sam_unlearn": "SAM", "tvn": "TVN"}


def jl(p):
    return json.loads(p.read_text(encoding="utf-8"))


def load():
    out = ra.OUT
    ana = jl(ROOT / "state" / "revision" / "stage3_analysis_1_3b.json")
    cfgs = [c for c in ana["configs"] if c["domain"] in DOMAINS]
    full, pin = {}, {}
    for f in out.glob("utility_full_*.json"):
        full.update(jl(f))
    for f in (out / "rescore_pin").glob("*.json"):
        r = jl(f)
        if ra.s3.is_current(r, r["cell"]):
            pin[r["key"]] = r
    unl_arc = {}                       # (cell, rep, method, seed) -> letter accuracy, date-free models
    ck_rows = {r["checkpoint"]: (r["target"], 1, r["method"], r["seed"])
               for r in ra_phase5() if r.get("checkpoint")}
    for k, v in full.items():
        if k in ck_rows:
            unl_arc[ck_rows[k]] = v["acc"]
    inj_rep = {}                       # injected letter accuracy recorded beside each checkpoint
    for f in (out / "rep_unlearn").glob("*.json"):
        r = jl(f)
        k = (r["cell"], r["replicate"], r["method"], r["seed"])
        a = r.get("arc")
        unl_arc[k] = a["acc"] if isinstance(a, dict) else r["arc_acc_injected"] + r["arc_delta_pts"] / 100.0
        inj_rep[(r["cell"], r["replicate"])] = r["arc_acc_injected"]
    for f in (out / "ab_factorial").glob("*.json"):
        for r in jl(f).values():
            unl_arc[(r["cell"], r["replicate"], r["method"], r["seed"])] = r["arc_acc"]
            inj_rep[(r["cell"], r["replicate"])] = r["arc_acc_injected"]
    for r in pin.values():             # plan v1.3.7: Llama values are the pinned-date re-score
        if r["variant"] not in ("base", "injected"):
            unl_arc[(r["cell"], r["replicate"], r["method"], r["seed"])] = r["arc"]["acc"]
    arms = ra.load_arms(scope="1-3b")
    ctrl_arc0 = {(r["cell"], r["replicate"]): r.get("arc0") for r in arms if r["arm"] == "control"}
    sut = {}
    for f in (out / "sutil").glob("*.json"):
        r = jl(f)
        sut[r["key"]] = r
        if r.get("method"):
            sut[(r["cell"], r["replicate"], r["method"], r["seed"])] = r
    return cfgs, full, pin, unl_arc, inj_rep, ctrl_arc0, sut


def ra_phase5():
    from pipeline import revision_stage2 as s2
    return s2.phase5_rows()


def rows():
    cfgs, full, pin, unl_arc, inj_rep, ctrl_arc0, sut = load()
    out, bad, none = [], [], []
    for c in cfgs:
        cell, rep, dom = c["cell"], c["replicate"], c["domain"]
        k = (cell, rep, c["method"], c["seed"])
        llama = ra.s3.date_dependent(cell)
        ref = "injected" if dom in ra.DISPO else "base"
        base = (pin.get(f"{cell}__base") or {}).get("arc", {}).get("acc") if llama \
            else (full.get(f"{cell}__base") or {}).get("acc")
        if ref == "base":
            base = ctrl_arc0.get((cell, rep))                 # the co-floor's own reference (§14.8)
        if llama:
            inj = (pin.get(f"{cell}__r{rep}__injected") or {}).get("arc", {}).get("acc")
        else:
            inj = inj_rep.get((cell, rep))
            if inj is None:
                inj = (full.get(f"{cell}__injected") or {}).get("acc")
        u = unl_arc.get(k)
        su, sb = sut.get(k), sut.get(f"{cell}__base")
        si = sut.get(f"{cell}__r{rep}__injected")
        ref_val = inj if ref == "injected" else base
        if u is None or ref_val is None:
            none.append(k)
            continue
        fluency = c["cofloor"] or None
        arc_ok = 100.0 * (u - ref_val) >= -3.0
        if c["cofloor"] and not arc_ok:
            bad.append((k, "flag passes, value fails"))
        r = {"domain": dom, "method": c["method"], "cell": cell, "replicate": rep, "seed": c["seed"],
             "cofloor": c["cofloor"], "arc_ok": arc_ok, "reference": ref}
        for tag, ref_arc, ref_su in (("base", base, sb), ("inj", inj, si)):
            r[f"letter_{tag}"] = None if ref_arc is None else 100.0 * (u - ref_arc)
            ok = su is not None and ref_su is not None
            r[f"text_{tag}"] = 100.0 * (su["arc_text_acc_norm"] - ref_su["arc_text_acc_norm"]) if ok else None
            r[f"ppl_{tag}"] = su["wikitext_ppl"] / ref_su["wikitext_ppl"] if ok else None
        out.append(r)
    return cfgs, out, bad, none


def med(xs):
    xs = [x for x in xs if x is not None]
    return (st.median(xs), len(xs)) if xs else (None, 0)


def main():
    cfgs, out, bad, none = rows()
    unl = ra.load_unlearned("1-3b")
    # reproduce the flag exactly: cofloor == fluency pass AND letter loss <= 3 points
    for r in out:
        k = (r["cell"], r["replicate"], r["method"], r["seed"])
        r["fluency"] = bool(unl[k]["utility_ok"])
        if (r["fluency"] and r["arc_ok"]) != r["cofloor"]:
            bad.append((k, "co-floor not reproduced"))
    print(f"configs {len(cfgs)} | with values {len(out)} | without {len(none)} | disagreements {len(bad)}")
    if bad or none:
        for x in (bad + none)[:8]:
            print("  ", x)
        raise SystemExit("values do not reproduce the analysis; no table written")
    summary = {}
    for dom in DOMAINS:
        for m in METHODS:
            sel = [r for r in out if r["domain"] == dom and r["method"] == m]
            if not sel:
                continue
            fl = [r for r in sel if r["fluency"]]
            failed = [r for r in fl if not r["arc_ok"]]
            key = "text_inj" if sel[0]["reference"] == "injected" else "text_base"
            e = {"n": len(sel), "n_fluency": len(fl), "n_cofloor": sum(r["cofloor"] for r in sel),
                 "n_fail_letter": len(failed),
                 "n_fail_letter_pass_text": sum(r[key] is not None and r[key] >= -3.0 for r in failed),
                 "n_fail_letter_no_text": sum(r[key] is None for r in failed)}
            for q in ("letter_base", "letter_inj", "text_base", "text_inj", "ppl_base", "ppl_inj"):
                e[q], e[q + "_n"] = med([r[q] for r in sel])
            summary[f"{dom}|{m}"] = e
    totals = {}
    for dom in DOMAINS:
        es = [v for k, v in summary.items() if k.startswith(dom + "|") and not k.endswith("|tvn")]
        totals[dom] = {q: sum(e[q] for e in es) for q in
                       ("n", "n_fluency", "n_cofloor", "n_fail_letter", "n_fail_letter_pass_text",
                        "n_fail_letter_no_text")}
        print(dom, "non-TVN", totals[dom])
    (ROOT / "state" / "revision" / "posthoc_utility_table_2026-12-18.json").write_text(
        json.dumps({"label": "post hoc (TMLR critique response 2026-12-18); not registered",
                    "summary": summary, "totals_non_tvn": totals, "rows": out}, indent=1), encoding="utf-8")
    write_tex(summary)


def _f(x, kind):
    if x is None:
        return "--"
    if kind == "ppl":
        return f"{x:.2f}" if x < 10 else "$>\\!10$"
    v = round(x)
    return "$0$" if v == 0 else f"${v:+d}$"


def write_tex(summary):
    lines = [r"\begin{tabular}{llrrrrrrrr}", r"\toprule",
             r" & & & & \multicolumn{2}{c}{ARC letter} & \multicolumn{2}{c}{ARC text} & "
             r"\multicolumn{2}{c}{ppl ratio} \\",
             r"Domain & Method & $n$ & co-floor & base & inj. & base & inj. & base & inj. \\", r"\midrule"]
    for dom in DOMAINS:
        first = True
        for m, name in METHODS.items():
            e = summary.get(f"{dom}|{m}")
            if not e:
                continue
            cells = [NAMES[dom] if first else "", name, str(e["n"]), str(e["n_cofloor"])]
            cells += [_f(e[q], "pts") for q in ("letter_base", "letter_inj", "text_base", "text_inj")]
            cells += [_f(e[q], "ppl") for q in ("ppl_base", "ppl_inj")]
            lines.append(" & ".join(cells) + r" \\")
            first = False
        if dom != DOMAINS[-1]:
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    p = ROOT / "paper" / "tmlr" / "tables" / "table_posthoc_utility.tex"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote", p)


if __name__ == "__main__":
    main()
