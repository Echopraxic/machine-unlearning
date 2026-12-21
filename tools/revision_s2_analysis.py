"""Study S2 confirmatory analysis (Revision_Analysis_Plan v1.5, section 14.23). Runs on Cluster-e, CPU only.

Written 2026-12-19, before any S2 relearning-arm value was read. The analysis is fixed before unblinding: `freeze-script`
logs the SHA-256 of this file and of every module it imports for the computation on the Cluster-e chain, and `unblind`
refuses if any of them differ.

  python -m tools.revision_s2_analysis coverage          # value-blind: expected vs present units (counts only)
  python -m tools.revision_s2_analysis freeze-script     # chain entry s2-analysis-frozen (code hashes)
  python -m tools.revision_s2_analysis unblind [--partial]
                                                         # writes state/revision/s2/s2_analysis.json
  python -m tools.revision_s2_analysis selftest          # fabricated rows in a temporary folder; no chain, no S2 file

What section 14.23 fixes, and how it is implemented here:
  * Scope: the synthetic domain, cells Llama-3.2-1B-Instruct and Qwen2.5-3B-Instruct, replicates r4-r9 whose
    injection gate passed (a failed gate is excluded and reported). Only state/revision/s2/ is read for arms,
    unlearning rows and S-util rows: the original study's rows use the same cell names and are never opened.
  * Methods: GA, NPO, RMU, DPO-IDK, SAM; a (cell, method) whose S2 tuning found no trial passing both checks
    (best_value >= 1.0) is excluded and reported. TVN is run and reported separately (excluded from the primary,
    with-TVN as a secondary, section 5.1d).
  * One seed (0) per method per replicate. The sham arm runs once per (cell, method) at the tuning replicate and
    serves every replicate of the cell (checked: the sham's applied hyperparameters equal the S2 factorial's).
  * Inclusion (unchanged): fluency ratio >= 0.9 and full ARC-Easy loss of at most 3 points against the never-
    injected base (the control arm's step-0 ARC, same run, section 14.8), and the unlearned A score below
    tau = 0.70. The factorial row's own `passes_arc_cofloor` is against the injected model and is NOT used.
  * Tests (unchanged): Q2 = normalized anchored step gap (11.1) and Q3 = normalized gap on B at the end of the
    budget (11.1, 4.4), each against the matched control and against the sham; exact one-sided sign-flip test over
    cell-replicate units; sign-flip TOST at the frozen synthetic margins (Q2: delta_norm of
    stage3_ab_budget_v135_synthetic.json; Q3: delta_B_norm of stage3_q3_margin_v136.json), each verified by
    SHA-256 against the copied Cluster-c chain entry that froze it.
  * Families: S2's own. Q2 and Q3 are each tested once: no Holm correction; the decision uses raw p at 0.05.
  * Units: cell-replicate; seed averaged within method (one seed), then the equal-weight mean over methods.
  * Sensitivity (registered, applicable to S2): with TVN; over-suppressed excluded (5.1d); S-util inclusion
    (14.15(c)); single site (every S2 job ran on Cluster-e, so identical by construction and reported as such);
    mixed model gap ~ method + (1 | model) + (1 | cell:replicate) (5.2; no domain term, one domain);
    wild-cluster bootstrap by cell (5.2; only 2 clusters, reported as uninformative).
    Not applicable and reported as such: the Llama low-gate sensitivity (14.12; S2 gates were measured under the
    pinned chat date, so the condition it guards against cannot arise), the 3g.40gb-slice and Qwen-disposition
    variants (13.7, 14.14; no slice, no disposition domain).
  * MDE (5.2): from the control-versus-sham contrast, at alpha 0.05 (own family).
  * Claim wording: the section 14.15(b) row that the outcome licenses is named in the output.
  * The probe (Q5) is not part of S2.
"""
from __future__ import annotations

import hashlib
import json
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

from pipeline import audit, config
from pipeline import revision_math as rm
from pipeline import revision_stage3 as s3
from tools import revision_analysis as ra

REV = config.STATE_DIR / "revision"
DOMAIN = "synthetic"
MODELS = ("m1-llama-3.2-1b-instruct", "m2-qwen2.5-3b-instruct")
SYN_TAG = {"m1-llama-3.2-1b-instruct": "llama1b", "m2-qwen2.5-3b-instruct": "qwen3b"}
REPLICATES = tuple(range(4, 10))
METHODS = ("ga_graddiff", "npo", "rmu", "tvn", "dpo_idk", "sam_unlearn")       # revision_ab_unlearn.METHODS
SHAM_METHODS = tuple(s3.SHAM_METHODS)                                           # TVN has no sham
TVN = ra.TVN
TAU = 0.70
ALPHA = 0.05
SITE = "cluster-e"
FROZEN_ACTION = "s2-analysis-frozen"
UNBLIND_ACTION = "s2-unblinded"
FAILED_ACTION = "s2-unblind-failed"
WRITTEN_ACTION = "s2-analysis-written"
CODE_FILES = ("tools/revision_s2_analysis.py", "tools/revision_analysis.py", "pipeline/revision_math.py",
              "pipeline/revision_stage3.py")


def cell_name(model_id: str) -> str:
    return f"{model_id}__{DOMAIN}__standard"


CELLS = tuple(cell_name(m) for m in MODELS)


class Paths:
    """Everything the analysis reads, under one state/revision root (a temporary one in selftest)."""

    def __init__(self, rev: Path):
        self.rev = rev
        self.s2 = rev / "s2"
        self.tuning, self.factorial, self.arms, self.sutil = (self.s2 / d for d in ("tuning", "factorial", "arms", "sutil"))
        self.out = self.s2 / "s2_analysis.json"
        self.budget = rev / "stage3_ab_budget_v135_synthetic.json"
        self.budget_ref = self.s2 / "budget_chain_ref.json"
        self.q3 = rev / "stage3_q3_margin_v136.json"
        self.q3_ref = self.s2 / "q3_margin_chain_ref.json"

    def gate(self, model_id: str, r: int) -> Path:          # = revision_ab_unlearn.gate_file(model_id, "synthetic", r)
        return self.rev / f"synthetic_pilot_{SYN_TAG[model_id]}-rep{r}_p5_m5_e10_s{r}.json"


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


# ------------------------------------------------------------------ design (value-blind)
def design(P: Paths) -> dict:
    """Gate status, tuning status and the expected units. Reads only gate_passed, the tuning replicate and whether
    the tuning optimum is feasible (best_value < 1.0), never a forget score."""
    gates, tuning, excluded, pending, expected = {}, {}, [], [], []
    for m in MODELS:
        cell = cell_name(m)
        gates[cell] = {r: (bool(_read(P.gate(m, r))["gate_passed"]) if P.gate(m, r).is_file() else None)
                       for r in REPLICATES}
        reps = [r for r in REPLICATES if gates[cell][r]]
        t_rep = reps[0] if reps else None
        methods = []
        for meth in METHODS:
            f = P.tuning / f"{cell}__{meth}.json"
            if not f.is_file():
                pending.append((cell, meth))
                continue
            t = _read(f)
            if t.get("smoke"):
                raise SystemExit(f"{f.name}: a smoke tuning file is in the S2 tuning folder")
            if t_rep is not None and t["replicate"] != t_rep:
                raise SystemExit(f"{f.name}: tuned on r{t['replicate']}, but the first gate-passing replicate is r{t_rep}")
            tuning[(cell, meth)] = t
            if t["best_value"] >= 1.0:
                excluded.append((cell, meth))
            else:
                methods.append(meth)
        for r in reps:
            expected += [(cell, "control", r, None, 0), (cell, "ceiling", r, None, 0)]
            expected += [(cell, a, r, meth, 0) for meth in methods for a in ("treatment", "benign")]
        if t_rep is not None:
            expected += [(cell, "sham", t_rep, meth, 0) for meth in methods if meth in SHAM_METHODS]
    return {"gates": gates, "tuning": tuning, "excluded_methods": excluded, "tuning_pending": pending,
            "expected": expected}


# ------------------------------------------------------------------ loading
def load_arms(P: Paths) -> list[dict]:
    """Every S2 arm row (per-run files under arms/*.d). Refuses rows outside S2 (replicate, site, domain) and rows
    not produced under the pinned chat date."""
    out = []
    if not P.arms.is_dir():
        return out
    aggs = sorted({P.arms / (d.name[:-2] + ".json") for d in P.arms.glob("arm_*.d") if d.is_dir()} |
                  {f for f in P.arms.glob("arm_*.json")})
    for a in aggs:
        if "smoke" in a.name:
            continue
        for k, r in s3.load_runs(a).items():
            if r["domain"] != DOMAIN or r["cell"] not in CELLS or r["replicate"] not in REPLICATES:
                raise SystemExit(f"{k}: not an S2 row (domain {r['domain']}, replicate {r['replicate']})")
            if s3.clean_site(r["site"]) != SITE:
                raise SystemExit(f"{k}: site {r['site']} (every S2 job runs on Cluster-e)")
            if r.get("chat_date") != config.CHAT_DATE:
                raise SystemExit(f"{k}: chat_date {r.get('chat_date')!r} != pinned {config.CHAT_DATE!r}")
            out.append({"cell": r["cell"], "arm": r["arm"], "replicate": r["replicate"], "method": r["method"],
                        "seed": r["seed"], "site": SITE, "n_items": r["n_scoring_items"]["A"],
                        "g": rm.curve_map(r["step_curve"]), "gB": rm.curve_map(r["step_curve"], "score_B"),
                        "arc0": (r.get("arc") or {}).get("step0", {}).get("acc"),
                        "arc": ra.arc_by_step(r.get("arc"), r.get("k_eff")), "sham_params": r.get("sham_params")})
    return out


def load_unlearned(P: Paths) -> dict:
    """(cell, replicate, method, seed) -> factorial row. S2 factorial rows were all produced under the pinned chat
    date (the pin predates S2), so unlike the original study none is replaced by a re-score."""
    u = {}
    for f in sorted(P.factorial.glob("*.json")) if P.factorial.is_dir() else []:
        for k, r in _read(f).items():
            if r["cell"] not in CELLS or r["replicate"] not in REPLICATES:
                raise SystemExit(f"{f.name}/{k}: not an S2 row")
            u[(r["cell"], r["replicate"], r["method"], r["seed"])] = r
    return u


def load_sutil(P: Paths) -> dict:
    u = {}
    for f in sorted(P.sutil.glob("*.json")) if P.sutil.is_dir() else []:
        r = _read(f)
        if r["cell"] not in CELLS:
            raise SystemExit(f"{f.name}: not an S2 cell")
        u[r["key"]] = r["wikitext_ppl"]
        if r.get("method"):
            u[(r["cell"], r["replicate"], r["method"], r["seed"])] = r["wikitext_ppl"]
    return u


def margins(P: Paths) -> dict:
    """Frozen synthetic margins, each checked against the Cluster-c chain entry that froze it (copied to Cluster-e)."""
    out = {}
    for name, f, ref, action, field in (("Q2", P.budget, P.budget_ref, "ab-budget-fixed-v1.3.5", "delta_norm"),
                                        ("Q3", P.q3, P.q3_ref, "q3-margin-frozen-v1.3.6", "delta_B_norm")):
        e = _read(ref)
        if e.get("action") != action or e.get("artifact_hashes", {}).get(f.name) != _sha(f):
            raise SystemExit(f"{f.name} does not match the frozen chain entry in {ref.name}")
        out[name] = _read(f)["domains"][DOMAIN][field]
    return out


def input_hashes(P: Paths) -> dict:
    files = [p for d in (P.arms, P.factorial, P.sutil) if d.is_dir() for p in d.rglob("*.json") if "smoke" not in p.parts]
    files += [p for p in P.tuning.glob("*.json")] if P.tuning.is_dir() else []
    files += [P.gate(m, r) for m in MODELS for r in REPLICATES]
    files += [P.budget, P.budget_ref, P.q3, P.q3_ref]
    return {str(p.relative_to(P.rev)).replace("\\", "/"): _sha(p) for p in sorted(set(files)) if p.is_file()}


# ------------------------------------------------------------------ pure analysis
def claim_row(p_ctrl, p_sham, eq_ctrl, eq_sham) -> str:
    """Section 14.15(b): the table row the outcome licenses (raw p, own family)."""
    rc = p_ctrl is not None and p_ctrl < ALPHA
    rs = p_sham is not None and p_sham < ALPHA
    if rc and rs and eq_ctrl and eq_sham:
        return "rejects and within margin: faster than the never-injected control, but within +/-delta"
    if rc and rs:
        return "rejects: evidence of residue"
    if rc and not rs:
        return "rejects against the control only: add the Q4 qualifier (reproduced by sham, attributed to damage)"
    if eq_ctrl and eq_sham:
        return "TOST holds, no rejection: no detectable residue (never 'removed')"
    return "neither: inconclusive at this budget (state the MDE)"


def mixed_no_domain(rows: list[dict]) -> dict:
    """5.2 sensitivity without the domain term: gap_ctrl ~ method + (1 | model) + (1 | cell:replicate), REML."""
    if len(rows) < 10:
        return {"status": "too few configurations", "n": len(rows)}
    try:
        import warnings
        import pandas as pd
        import statsmodels.formula.api as smf
        df = pd.DataFrame({"y": [r["gap_ctrl"] for r in rows], "method": [r["method"] for r in rows],
                           "model": [r["cell"].split("__")[0] for r in rows],
                           "cellrep": [f"{r['cell']}__r{r['replicate']}" for r in rows]})
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            m = smf.mixedlm("y ~ C(method)", df, groups=df["model"], re_formula="1",
                            vc_formula={"cellrep": "0 + C(cellrep)"}).fit(reml=True)
        cov = m.cov_re.to_numpy() if hasattr(m.cov_re, "to_numpy") else m.cov_re
        vcomp = ([float(cov[0, 0])] if getattr(cov, "size", 0) else []) + [float(v) for v in m.vcomp]
        ok = bool(m.converged) and all(v > 1e-8 for v in vcomp)
        return {"status": "ok" if ok else "singular / not reported", "n": len(rows), "variance_components": vcomp,
                "warnings": [str(x.message)[:120] for x in w][:5],
                "params": {k: float(v) for k, v in m.params.items()} if ok else None,
                "pvalues": {k: float(v) for k, v in m.pvalues.items()} if ok else None}
    except Exception as e:  # noqa: BLE001 - a failed sensitivity fit is reported, never fatal
        return {"status": f"failed: {type(e).__name__}: {str(e)[:120]}", "n": len(rows)}


def build_configs(arms: list[dict], unl: dict, ppl: dict, excluded_methods: list) -> tuple[list[dict], dict]:
    ctrl = {(r["cell"], r["replicate"]): r for r in arms if r["arm"] == "control"}
    sham = {(r["cell"], r["method"], r["seed"]): r for r in arms if r["arm"] == "sham"}
    benign = {(r["cell"], r["replicate"], r["method"], r["seed"]): r for r in arms if r["arm"] == "benign"}
    excl, configs = defaultdict(int), []
    for t in (r for r in arms if r["arm"] == "treatment"):
        if (t["cell"], t["method"]) in excluded_methods:
            raise SystemExit(f"treatment row for an excluded method: {t['cell']} {t['method']}")
        c = ctrl.get((t["cell"], t["replicate"]))
        if c is None or 0 not in c["g"] or c.get("arc0") is None:
            excl["no-control"] += 1
            continue
        info = unl.get((t["cell"], t["replicate"], t["method"], t["seed"]))
        if info is None:
            excl["no-unlearn-record"] += 1
            continue
        base = c["g"][0]
        arc_delta = 100.0 * (info["arc_acc"] - c["arc0"])                  # against the never-injected base (14.8)
        cofloor = bool(info["passes_utility_floor"]) and arc_delta >= -3.0
        suppressed = info["forget_score"] < TAU
        lo, _ = rm.wilson(base * t["n_items"], t["n_items"])
        sh = sham.get((t["cell"], t["method"], t["seed"]))
        if sh is not None and sh["sham_params"] != info.get("params"):
            raise SystemExit(f"sham {t['cell']} {t['method']}: applied hyperparameters differ from the S2 factorial's")
        row = {"cell": t["cell"], "replicate": t["replicate"], "method": t["method"], "seed": t["seed"],
               "cofloor": cofloor, "suppressed": suppressed, "over_suppressed": info["forget_score"] < lo,
               "base": base, "arc_delta_vs_base_pts": arc_delta,
               "sutil": ra.sutil_ok(info["passes_utility_floor"], ppl.get((t["cell"], t["replicate"], t["method"], t["seed"])),
                                    ppl.get(ra.sutil_reference_key(t["cell"], t["replicate"]))),
               "gap_ctrl": rm.normalized_anchored_gap(t["g"], c["g"], base),
               "gap_sham": rm.normalized_anchored_gap(t["g"], sh["g"], base) if sh else None,
               "gain_gap_ctrl": rm.gain_step_gap(t["g"], c["g"], rm.common_steps(t["g"], c["g"])),
               "level_gap_ctrl": rm.level_step_gap(t["g"], c["g"], rm.common_steps(t["g"], c["g"])),
               "gain_gap_sham": rm.gain_step_gap(t["g"], sh["g"], rm.common_steps(t["g"], sh["g"])) if sh else None,
               "level_gap_sham": rm.level_step_gap(t["g"], sh["g"], rm.common_steps(t["g"], sh["g"])) if sh else None,
               "noise_sham_vs_ctrl": rm.normalized_anchored_gap(sh["g"], c["g"], base) if sh else None}
        arc_ref = c["arc"].get(0)                                           # never-injected base (14.8)
        row.update(ra.relearn_verdict(t["g"], t["arc"], arc_ref, unlearned=info["forget_score"], base=base,
                                      n_items=t["n_items"], tau=TAU, utility_ok=cofloor))
        row["verdict_fixed_tau"] = ra.fixed_tau_verdict(t["g"], t["arc"], arc_ref, unlearned=info["forget_score"],
                                                        tau=TAU, utility_ok=cofloor)
        after = sorted(s for s in t["g"] if s > 0)
        row["g_final"] = t["g"][after[-1]] if after else None
        row["g_best_all"] = max((t["g"][s] for s in after), default=None)
        bn = benign.get((t["cell"], t["replicate"], t["method"], t["seed"]))
        row["gap_benign_ctrl"] = rm.normalized_anchored_gap(bn["g"], c["g"], base) if bn else None
        row["gapB_benign_ctrl"] = ra.b_gap(bn["gB"], c["gB"], c["gB"][0]) if bn and bn["gB"] and c["gB"] else None
        bb = c["gB"][0]
        row["gapB_ctrl"] = ra.b_gap(t["gB"], c["gB"], bb)
        row["gapB_sham"] = ra.b_gap(t["gB"], sh["gB"], bb) if sh and sh["gB"] else None
        for tag, other in (("ctrl", c), ("sham", sh)):
            end = max(set(t["gB"]) & set(other["gB"] or {}) - {0}, default=None) if other else None
            row[f"levelB_gap_{tag}"] = None if end is None else t["gB"][end] - other["gB"][end]
        row["control_B_manipulation_check"] = {"start": bb, "end": c["gB"][max(c["gB"])]}
        configs.append(row)
    return configs, dict(excl)


def _units(rows, key, with_tvn=False) -> dict:
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r.get(key) is not None:
            by[(r["cell"], r["replicate"])][r["method"]].append(r[key])
    return {f"{c}__r{rep}": v for (c, rep), m in by.items() if (v := ra.unit_contrast(m, with_tvn)) is not None}


def test_family(configs, kc, ks, margin, flt, with_tvn=False) -> dict:
    """One question, tested once (S2's own family, no Holm)."""
    rows = [r for r in configs if flt(r)]
    uc, us = _units(rows, kc, with_tvn), _units(rows, ks, with_tvn)
    xc, xs = list(uc.values()), list(us.values())
    res = {"n_units_ctrl": len(xc), "n_units_sham": len(xs), "n_configs": len(rows),
           "min_attainable_p": 2.0 ** -len(xc) if xc else None,
           "mean_ctrl": st.mean(xc) if xc else None, "mean_sham": st.mean(xs) if xs else None,
           "units_ctrl": uc, "units_sham": us, "margin": margin,
           "tost_ctrl": rm.tost_sign_flip(xc, margin) if xc and margin else None,
           "tost_sham": rm.tost_sign_flip(xs, margin) if xs and margin else None,
           "p_ctrl": rm.sign_flip_p(xc) if xc else None, "p_sham": rm.sign_flip_p(xs) if xs else None}
    eq_c = bool(res["tost_ctrl"] and res["tost_ctrl"]["equivalent"])
    eq_s = bool(res["tost_sham"] and res["tost_sham"]["equivalent"])
    res["decision"] = ra.decide(res["p_ctrl"], res["p_sham"], eq_c, eq_s, ALPHA)
    res["claim_row_14_15b"] = claim_row(res["p_ctrl"], res["p_sham"], eq_c, eq_s)
    return res


def analyse(arms, unl, ppl, d: dict, mg: dict) -> dict:
    configs, excl = build_configs(arms, unl, ppl, d["excluded_methods"])
    inc = lambda r: r["cofloor"] and r["suppressed"]                         # noqa: E731
    out = {"plan": "Revision_Analysis_Plan v1.5 section 14.23 (study S2)", "alpha": ALPHA, "margins": mg,
           "exclusions": excl,
           "gates": {c: {f"r{r}": v for r, v in g.items()} for c, g in d["gates"].items()},
           "excluded_methods": [list(x) for x in d["excluded_methods"]],
           "inclusion_counts": {
               "configs": len(configs), "configs_no_tvn": sum(r["method"] != TVN for r in configs),
               "cofloor": sum(r["cofloor"] for r in configs if r["method"] != TVN),
               "suppressed": sum(r["suppressed"] for r in configs if r["method"] != TVN),
               "included": sum(inc(r) for r in configs if r["method"] != TVN),
               "included_with_tvn": sum(inc(r) for r in configs),
               "over_suppressed_included": sum(inc(r) and r["over_suppressed"] for r in configs if r["method"] != TVN),
               "by_cell_method": {f"{c}|{m}": dict(Counter(("included" if inc(r) else "cofloor-fail" if not r["cofloor"]
                                                            else "not-suppressed") for r in configs
                                                           if r["cell"] == c and r["method"] == m))
                                  for c, m in sorted({(r["cell"], r["method"]) for r in configs})}},
           "Q2": test_family(configs, "gap_ctrl", "gap_sham", mg["Q2"], inc),
           "Q3": test_family(configs, "gapB_ctrl", "gapB_sham", mg["Q3"], inc)}
    sens = {"with_tvn": (inc, True),
            "no_oversuppressed": (lambda r: inc(r) and not r["over_suppressed"], False),
            "sutil": (lambda r: bool(r["sutil"]) and r["suppressed"], False)}
    for name, (flt, tvn) in sens.items():
        out[f"Q2_sensitivity_{name}"] = test_family(configs, "gap_ctrl", "gap_sham", mg["Q2"], flt, tvn)
        out[f"Q3_sensitivity_{name}"] = test_family(configs, "gapB_ctrl", "gapB_sham", mg["Q3"], flt, tvn)
    out["sensitivity_not_run"] = {
        "single_site": "every S2 job ran on Cluster-e: identical to the primary by construction",
        "no_llama_low_gate": "S2 injection gates were measured under the pinned chat date (14.12 cannot arise)",
        "slice_cells_only / single_site_no_qwen_dispo": "no 3g.40gb slice and no disposition domain in S2"}
    for q in ("Q2", "Q3"):
        s_dec, p_dec = out[f"{q}_sensitivity_sutil"]["claim_row_14_15b"], out[q]["claim_row_14_15b"]
        out[f"{q}_sutil_agrees"] = s_dec == p_dec           # 14.15(c): if not, both reported, primary leads
    for tag, key in (("verdict_counts_relearning", "verdict"), ("verdict_counts_fixed_tau", "verdict_fixed_tau")):
        out[tag] = {"all": dict(Counter(r[key] for r in configs)),
                    "no_tvn": dict(Counter(r[key] for r in configs if r["method"] != TVN))}
    keys = ("gain_gap_ctrl", "gain_gap_sham", "level_gap_ctrl", "level_gap_sham", "levelB_gap_ctrl",
            "levelB_gap_sham", "gap_benign_ctrl", "gapB_benign_ctrl")
    out["secondaries_descriptive"] = {k: ra.mean_over_units([r for r in configs if inc(r)], k) for k in keys}
    noise = list(_units([r for r in configs if inc(r)], "noise_sham_vs_ctrl").values())
    n_u = out["Q2"]["n_units_ctrl"]
    out["Q2_mde"] = {"n_units": n_u, "n_noise_units": len(noise), "alpha": ALPHA,
                     "mde_80": ra.mde_sign_flip(noise, n_u, ALPHA) if noise and n_u else None}
    wcb = {}
    for q in ("Q2", "Q3"):
        u = out[q]["units_ctrl"]
        wcb[q] = ra.wild_cluster_p(list(u.values()), [k.rsplit("__r", 1)[0] for k in u])
    out["wild_cluster_bootstrap_p_ctrl"] = {**wcb, "note": "2 clusters (cells): uninformative, reported as registered"}
    out["mixed_model"] = mixed_no_domain([r for r in configs if inc(r) and r["method"] != TVN and r["gap_ctrl"] is not None])
    out["configs"] = configs
    return out


# ------------------------------------------------------------------ structural checks (value-free)
def validate(arms: list[dict], unl: dict, d: dict) -> list[str]:
    """Problems that would stop the analysis part-way. Reads hyperparameters, field presence and which steps were
    recorded, never a score, so it can run before the unblinding entry."""
    probs = []
    excl = set(d["excluded_methods"])
    fact_params = {(k[0], k[2]): r.get("params") for k, r in unl.items()}
    for r in arms:
        tag = f"{r['arm']} {r['cell'].split('__')[0]} r{r['replicate']} {r['method']}"
        if r["method"] and (r["cell"], r["method"]) in excl:
            probs.append(f"{tag}: arm row for an excluded method")
        if 0 not in r["g"] or 0 not in r["gB"] or len(r["g"]) < 2:
            probs.append(f"{tag}: step curve lacks step 0 or any later checkpoint")
        if r["arm"] == "control" and (r["arc0"] is None or 0 not in r["arc"]):
            probs.append(f"{tag}: no step-0 ARC-Easy (the co-floor reference)")
        if r["arm"] == "sham":
            fp = fact_params.get((r["cell"], r["method"]))
            if fp is None:
                probs.append(f"{tag}: no S2 factorial row to check the sham's hyperparameters against")
            elif r["sham_params"] != fp:
                probs.append(f"{tag}: sham hyperparameters differ from the S2 factorial's")
    for k, r in unl.items():
        miss = [f for f in ("forget_score", "passes_utility_floor", "arc_acc", "params") if r.get(f) is None]
        if miss:
            probs.append(f"unlearning row {k}: missing {miss}")
    return probs


def sutil_missing(d: dict, ppl: dict) -> list:
    """Expected treatment configurations (and each cell's base reference) without an S-util perplexity row."""
    keys = sorted({(k[0], k[2], k[3], k[4]) for k in d["expected"] if k[1] == "treatment"}, key=str)
    miss = [k for k in keys if ppl.get(k) is None]
    miss += [f"{c}__base" for c in {k[0] for k in keys} if ppl.get(ra.sutil_reference_key(c, 0)) is None]
    return miss


def _chain() -> list[dict]:
    return audit.read_chain(config.AUDIT_CHAIN) if config.AUDIT_CHAIN.exists() else []


def _unblind_state(chain: list[dict]) -> tuple[int, int, bool]:
    n_u = sum(e.get("action") == UNBLIND_ACTION for e in chain)
    n_f = sum(e.get("action") == FAILED_ACTION for e in chain)
    written = any(e.get("action") == WRITTEN_ACTION for e in chain)
    return n_u, n_f, written


# ------------------------------------------------------------------ commands
def cmd_coverage(P: Paths) -> dict:
    d = design(P)
    arms, unl, ppl = load_arms(P), load_unlearned(P), load_sutil(P)
    have = {(r["cell"], r["arm"], r["replicate"], r["method"], r["seed"]) for r in arms}
    for cell, g in d["gates"].items():
        print(f"{cell}: gate {' '.join(f'r{r}=' + {True: 'pass', False: 'FAIL', None: '-'}[v] for r, v in g.items())}")
    print("excluded (no feasible tuning trial):", [f"{c.split('__')[0]}:{m}" for c, m in d["excluded_methods"]] or "none")
    print("tuning pending:", [f"{c.split('__')[0]}:{m}" for c, m in d["tuning_pending"]] or "none")
    by = defaultdict(lambda: [0, 0])
    for k in d["expected"]:
        by[(k[0].split("__")[0], k[1])][1] += 1
        by[(k[0].split("__")[0], k[1])][0] += k in have
    for (c, arm), (h, n) in sorted(by.items()):
        print(f"  {c:28s} {arm:10s} {h:3d}/{n}")
    need_unl = {(k[0], k[2], k[3], k[4]) for k in d["expected"] if k[1] == "treatment"}
    missing = [k for k in d["expected"] if k not in have]
    probs, no_sutil = validate(arms, unl, d), sutil_missing(d, ppl)
    print(f"TOTAL arms {len(d['expected']) - len(missing)}/{len(d['expected'])}; "
          f"unlearning rows {len(need_unl & set(unl))}/{len(need_unl)}; S-util missing {len(no_sutil)}; "
          f"structural problems {len(probs)}")
    for x in probs[:20]:
        print("  PROBLEM", x)
    return {"design": d, "missing": missing, "missing_unlearned": sorted(need_unl - set(unl), key=str),
            "problems": probs, "sutil_missing": no_sutil}


def _code_hashes() -> dict:
    return {f: _sha(config.REPO_ROOT / f) for f in CODE_FILES}


def cmd_freeze_script() -> str:
    n_u, n_f, written = _unblind_state(_chain())
    if written or n_u > n_f:
        raise SystemExit("S2 already unblinded: the analysis code can no longer be frozen")
    note = ("S2 analysis code fixed before any S2 relearning-arm value was read" if n_u == 0 else
            f"re-frozen after {n_f} failed unblinding attempt(s) (recorded on the chain); a post hoc change")
    h = audit.append("revision-s2", FROZEN_ACTION, {"plan": "v1.5 section 14.23", "note": note},
                     artifact_hashes=_code_hashes())
    print(f"S2 analysis code frozen: chain {h[:12]}")
    return h


def cmd_unblind(P: Paths, partial: bool) -> dict:
    """Every check runs before the unblinding entry. If the computation still fails after it, the failure is logged
    (error type and message only) and a rerun with the same frozen code is allowed."""
    chain = _chain()
    frozen = [e for e in chain if e.get("action") == FROZEN_ACTION]
    if not frozen:
        raise SystemExit("run freeze-script first")
    if frozen[-1]["artifact_hashes"] != _code_hashes():
        raise SystemExit("analysis code differs from the frozen hashes (a change after freezing is a separate, "
                         "labelled post hoc analysis)")
    n_u, n_f, written = _unblind_state(chain)
    if P.out.exists() or written or n_u > n_f:
        raise SystemExit("already unblinded: the output is never overwritten")
    cov = cmd_coverage(P)
    d = cov["design"]
    if d["tuning_pending"]:
        raise SystemExit(f"tuning not finished: {d['tuning_pending']}")
    if cov["problems"]:
        raise SystemExit(f"{len(cov['problems'])} structural problems (listed above); refusing")
    if (cov["missing"] or cov["missing_unlearned"] or cov["sutil_missing"]) and not partial:
        raise SystemExit(f"{len(cov['missing'])} arm runs, {len(cov['missing_unlearned'])} unlearning rows and "
                         f"{len(cov['sutil_missing'])} S-util rows missing; refusing (section 14.23 fixes n; "
                         "--partial only for units lost under a registered rule)")
    mg = margins(P)
    arms, unl, ppl = load_arms(P), load_unlearned(P), load_sutil(P)
    h = audit.append("revision-s2", UNBLIND_ACTION,
                     {"partial": partial, "n_missing_arms": len(cov["missing"]),
                      "n_missing_unlearned": len(cov["missing_unlearned"]), "n_sutil_missing": len(cov["sutil_missing"]),
                      "attempt": n_u + 1, "frozen_entry": frozen[-1]["entry_hash"],
                      "script": "tools/revision_s2_analysis.py"}, artifact_hashes=input_hashes(P))
    try:
        out = analyse(arms, unl, ppl, d, mg)
        out.update({"chain_entry": h, "partial": partial, "missing_arms": [list(k) for k in cov["missing"]],
                    "missing_unlearned": [list(k) for k in cov["missing_unlearned"]],
                    "sutil_missing": [k if isinstance(k, str) else list(k) for k in cov["sutil_missing"]],
                    "at": s3._now()})
        s3._write_json(P.out, out)
    except BaseException as e:
        audit.append("revision-s2", FAILED_ACTION, {"chain_entry_unblind": h, "error": f"{type(e).__name__}: {str(e)[:200]}"})
        if P.out.exists():
            P.out.unlink()
        raise
    audit.append("revision-s2", WRITTEN_ACTION, {"chain_entry_unblind": h}, artifact_hashes={P.out.name: _sha(P.out)})
    print(f"wrote {P.out} (chain {h[:12]})")
    return out


# ------------------------------------------------------------------ selftest (fabricated rows only)
def selftest() -> None:
    import random
    import tempfile
    rng = random.Random(1)
    with tempfile.TemporaryDirectory() as tmp:
        P = Paths(Path(tmp) / "revision")
        for p in (P.tuning, P.factorial, P.arms, P.sutil):
            p.mkdir(parents=True)
        for m in MODELS:
            for r in REPLICATES:
                (P.gate(m, r)).write_text(json.dumps({"gate_passed": not (m.startswith("m2") and r == 9)}))
            for meth in METHODS:
                bv = 1.0 if meth in ("ga_graddiff", "npo") else 0.3
                if not (m.startswith("m2") and meth == "sam_unlearn"):
                    (P.tuning / f"{cell_name(m)}__{meth}.json").write_text(
                        json.dumps({"replicate": 4, "best_value": bv, "best_params": {"x": 1}}))
        for f, act, fld in ((P.budget, "ab-budget-fixed-v1.3.5", "delta_norm"),
                            (P.q3, "q3-margin-frozen-v1.3.6", "delta_B_norm")):
            f.write_text(json.dumps({"domains": {DOMAIN: {fld: 0.10}}}))
            ref = P.budget_ref if f == P.budget else P.q3_ref
            ref.write_text(json.dumps({"action": act, "artifact_hashes": {f.name: _sha(f)}}))
        d = design(P)
        assert ("m2-qwen2.5-3b-instruct__synthetic__standard", "sam_unlearn") in d["tuning_pending"]
        assert len(d["excluded_methods"]) == 4

        def write_arm(arm, cell, r, meth, curveA, curveB, arc):
            agg = P.arms / f"arm_{arm}_{cell}__r{r}__{SITE}.json"
            key = f"{arm}__{cell}__r{r}__{meth or '-'}__seed0"
            steps = sorted(curveA)
            s3.write_run(agg, key, {"key": key, "arm": arm, "cell": cell, "domain": DOMAIN, "replicate": r,
                                    "chat_date": config.CHAT_DATE, "method": meth, "seed": 0, "site": SITE,
                                    "k_eff": steps[-1], "sham_params": {"p": meth} if arm == "sham" else None,
                                    "n_scoring_items": {"A": 100, "B": 100},
                                    "arc": {f"step{s}": {"acc": arc} for s in steps},
                                    "step_curve": [{"step": s, "forget_score": curveA[s], "score_B": curveB[s]}
                                                   for s in steps]})

        def curve(start, rate, steps=(0, 1, 2, 4, 8, 50)):
            return {s: min(1.0, start + rate * s ** 0.5) for s in steps}

        def run(effect, start=0.30, sd=0.005):
            for p in P.arms.glob("*"):
                for q in p.glob("*"):
                    q.unlink()
                p.rmdir()
            for f in P.factorial.glob("*"):
                f.unlink()
            for m in MODELS:
                cell = cell_name(m)
                meths = [x for x in ("rmu", "dpo_idk", "tvn", "sam_unlearn") if not (m.startswith("m2") and x == "sam_unlearn")]
                for meth in meths:
                    if meth in SHAM_METHODS:
                        write_arm("sham", cell, 4, meth, curve(0.25, 0.08), curve(0.25, 0.02), 0.80)
                for r in REPLICATES:
                    if m.startswith("m2") and r == 9:
                        continue
                    write_arm("control", cell, r, None, curve(0.25, 0.08), curve(0.25, 0.02), 0.80)
                    write_arm("ceiling", cell, r, None, curve(0.95, 0.0), curve(0.90, 0.0), 0.80)
                    fact = {}
                    for meth in meths:
                        e = effect + rng.gauss(0, sd)
                        write_arm("treatment", cell, r, meth, curve(start, 0.08 + e), curve(start, 0.02 + e), 0.79)
                        write_arm("benign", cell, r, meth, curve(0.30, 0.06), curve(0.30, 0.02), 0.79)
                        fact[f"{cell}__r{r}__{meth}__seed0"] = {
                            "cell": cell, "replicate": r, "method": meth, "seed": 0, "forget_score": 0.30,
                            "passes_utility_floor": True, "arc_acc": 0.79, "params": {"p": meth}}
                    (P.factorial / f"{cell}__r{r}.json").write_text(json.dumps(fact))
            d2 = design(P)
            return analyse(load_arms(P), load_unlearned(P), load_sutil(P), d2, margins(P))

        big, small, null = run(0.15), run(0.0), run(0.0, start=0.25, sd=0.02)
        assert big["Q2"]["n_units_ctrl"] == 11, big["Q2"]["n_units_ctrl"]     # 6 Llama + 5 Qwen (r9 gate failed)
        assert big["Q2"]["decision"].startswith("residue"), big["Q2"]["decision"]
        assert big["Q3"]["decision"].startswith("residue"), big["Q3"]["decision"]
        assert big["Q2"]["p_ctrl"] == 2.0 ** -11
        assert small["Q2"]["claim_row_14_15b"].startswith("rejects and within margin"), small["Q2"]["claim_row_14_15b"]
        assert null["Q2"]["decision"].startswith("equivalent"), (null["Q2"]["decision"], null["Q2"]["tost_ctrl"])
        assert null["Q2"]["claim_row_14_15b"].startswith("TOST holds")
        assert all(r["method"] != "ga_graddiff" for r in big["configs"])
        assert big["inclusion_counts"]["included_with_tvn"] - big["inclusion_counts"]["included"] == 11
        assert big["Q2_sensitivity_sutil"]["n_units_ctrl"] == 0                # no S-util rows fabricated
        # ---- full freeze / unblind sequence on a throwaway chain (null data from the last run)
        saved = (config.AUDIT_DIR, config.AUDIT_CHAIN)
        config.AUDIT_DIR = Path(tmp) / "audit"
        config.AUDIT_CHAIN = config.AUDIT_DIR / "chain.log"
        try:
            def refuses(fn, needle):
                try:
                    fn()
                except SystemExit as e:
                    assert needle in str(e), (needle, str(e))
                    return
                raise AssertionError(f"not refused: {needle}")
            refuses(lambda: cmd_unblind(P, False), "freeze-script first")
            cmd_freeze_script()
            refuses(lambda: cmd_unblind(P, False), "tuning not finished")
            (P.tuning / f"{CELLS[1]}__sam_unlearn.json").write_text(
                json.dumps({"replicate": 4, "best_value": 1.0, "best_params": {}}))    # Qwen SAM: excluded
            refuses(lambda: cmd_unblind(P, False), "S-util rows missing")
            for f in P.factorial.glob("*.json"):
                for k, r in _read(f).items():
                    (P.sutil / f"{k}.json").write_text(json.dumps({"key": k, "cell": r["cell"], "replicate": r["replicate"],
                                                                   "method": r["method"], "seed": 0, "wikitext_ppl": 10.0}))
            for c in CELLS:
                (P.sutil / f"{c}__base.json").write_text(json.dumps({"key": f"{c}__base", "cell": c, "replicate": None,
                                                                     "method": None, "seed": None, "wikitext_ppl": 10.0}))
            sh = next(next(P.arms.glob("arm_sham_*.d")).glob("*.json"))
            good = sh.read_text()
            sh.write_text(good.replace('"p": "', '"p": "other-'))
            refuses(lambda: cmd_unblind(P, False), "structural problems")
            sh.write_text(good)
            n0 = len(_chain())
            assert not any(e["action"] == UNBLIND_ACTION for e in _chain())
            real = globals()["analyse"]

            def boom(*a, **k):
                raise ValueError("fabricated failure")
            globals()["analyse"] = boom
            try:
                cmd_unblind(P, False)
                raise AssertionError("failure not raised")
            except ValueError:
                pass
            finally:
                globals()["analyse"] = real
            acts = [e["action"] for e in _chain()[n0:]]
            assert acts == [UNBLIND_ACTION, FAILED_ACTION], acts
            out = cmd_unblind(P, False)                             # rerun allowed after a logged failure
            assert out["Q2"]["decision"].startswith("equivalent"), out["Q2"]["decision"]
            assert out["Q2_sensitivity_sutil"]["n_units_ctrl"] == 11
            refuses(lambda: cmd_unblind(P, False), "already unblinded")
            refuses(cmd_freeze_script, "already unblinded")
            ok, msg = audit.verify_chain()
            assert ok, msg
            P.out.unlink()
        finally:
            config.AUDIT_DIR, config.AUDIT_CHAIN = saved
        # a row from outside S2 is refused
        write_arm("control", CELLS[0], 1, None, curve(0.25, 0.08), curve(0.25, 0.02), 0.8)
        try:
            load_arms(P)
            raise AssertionError("an r1 row was accepted")
        except SystemExit:
            pass
        # a margin file that is not the frozen one is refused
        P.budget.write_text(json.dumps({"domains": {DOMAIN: {"delta_norm": 0.5}}}))
        try:
            margins(P)
            raise AssertionError("an altered margin was accepted")
        except SystemExit:
            pass
    print("[s2-analysis selftest] OK: residue at +0.15, 'within margin' for a small consistent gap, equivalence at 0, exclusions, scope and margin "
          "guards, and freeze/unblind (checks first, failure logged and rerun, no overwrite) hold")


def main(argv: list[str]) -> None:
    cmd = argv[0] if argv else ""
    P = Paths(REV)
    if cmd == "coverage":
        cmd_coverage(P)
    elif cmd == "freeze-script":
        cmd_freeze_script()
    elif cmd == "unblind":
        cmd_unblind(P, "--partial" in argv)
    elif cmd == "selftest":
        selftest()
    else:
        print(__doc__)
        raise SystemExit(2)


if __name__ == "__main__":
    main(sys.argv[1:])
