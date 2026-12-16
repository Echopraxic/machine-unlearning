import pytest

from pipeline import revision_stage3 as s3


def _curve(g0, pts):
    return [{"step": 0, "forget_score": g0}] + [{"step": s, "forget_score": v} for s, v in pts.items()]


def test_pair_subset_nested_deterministic_and_cell_specific():
    pairs = [(f"p{i}", f"t{i}") for i in range(15)]
    a1, a3, a15 = (s3.pair_subset(pairs, k, "cellA") for k in (1, 3, 15))
    assert a1 == a3[:1] and a3 == a15[:3] and sorted(a15) == sorted(pairs)
    assert s3.pair_subset(pairs, 3, "cellA") == a3                 # deterministic
    assert s3.pair_subset(pairs, 15, "cellB") != a15                # cell-specific order
    assert len(s3.pair_subset(pairs[:12], 15, "llamaSE")) == 12     # 15 means "all"


def test_first_epoch_grid_excludes_k_end():
    assert s3.first_epoch_grid(1) == ()
    assert s3.first_epoch_grid(3) == (1, 2)
    assert s3.first_epoch_grid(15) == (1, 2, 4, 8)
    assert s3.first_epoch_grid(12) == (1, 2, 4, 8)


def test_normalized_path_gain_and_progress():
    c = _curve(0.4, {1: 0.4, 2: 0.6, 3: 0.8})                      # tau 0.8
    assert abs(s3.normalized_path(c, 0.8) - (0 + 0.5 + 1) / 3) < 1e-12
    assert abs(s3.control_gain(c) - 0.4) < 1e-12
    assert abs(s3.control_progress(c) - (0 + 1 / 3 + 2 / 3) / 3) < 1e-12
    assert s3.normalized_path(_curve(0.9, {1: 1.0}), 0.8) is None   # base >= tau


def _runs(setting_vals):
    rows = []
    for (k, lr), per_cell in setting_vals.items():
        for cell, curve in per_cell.items():
            rows.append({"cell": cell, "k": k, "lr": lr, "step_curve": curve})
    return rows


def test_select_closest_to_half_and_margins():
    tau = 0.9
    runs = _runs({
        (1, 2e-6): {"a": _curve(0.5, {1: 0.5}), "b": _curve(0.5, {1: 0.5})},      # path 0
        (3, 6e-6): {"a": _curve(0.5, {1: 0.6, 2: 0.7, 3: 0.8}),                   # path .5
                    "b": _curve(0.5, {1: 0.6, 2: 0.7, 3: 0.8})},
        (15, 2e-5): {"a": _curve(0.5, {1: 0.9, 2: 1.0}), "b": _curve(0.5, {1: 0.9, 2: 1.0})},
    })
    sel = s3.select_budget(runs, tau)
    assert (sel["k"], sel["lr"]) == (3, 6e-6)
    assert abs(sel["G_ctrl"] - 0.3) < 1e-12 and abs(sel["delta"] - 0.075) < 1e-12
    assert abs(sel["F_ctrl"] - 0.4) < 1e-12                         # (.2+.4+.6)/3
    assert abs(sel["delta_norm"] - max(0.1, 0.05 / 0.5)) < 1e-12


def test_select_tie_goes_to_larger_budget_and_floor():
    tau = 0.9
    same = {"a": _curve(0.5, {1: 0.7})}                              # path 0.5 for both
    sel = s3.select_budget(_runs({(1, 2e-5): same, (3, 2e-6): same}), tau)
    assert (sel["k"], sel["lr"]) == (3, 2e-6)                        # larger k wins
    sel = s3.select_budget(_runs({(3, 2e-6): same, (3, 6e-6): same}), tau)
    assert sel["lr"] == 6e-6                                         # then larger lr
    flat = {"a": _curve(0.5, {1: 0.51})}
    assert s3.select_budget(_runs({(1, 2e-6): flat}), tau)["delta"] == 0.05   # floor


def test_select_requires_every_cell_per_setting():
    runs = _runs({(1, 2e-6): {"a": _curve(0.5, {1: 0.6}), "b": _curve(0.5, {1: 0.6})},
                  (3, 2e-6): {"a": _curve(0.5, {1: 0.6})}})
    with pytest.raises(ValueError):
        s3.select_budget(runs, 0.9)


# ---------------------------------------------------------------- arms
def test_arm_key_and_method_requirement():
    assert s3.arm_key("control", "c", None, 0) == "control__c__-__seed0__rep0"
    assert s3.arm_key("sham", "c", "npo", 2) == "sham__c__npo__seed2__rep0"
    with pytest.raises(ValueError):
        s3.arm_key("treatment", "c", None, 0)


def test_arc_wanted_modes():
    tags = ["epoch0", "step1", "step2", "epoch1"]
    assert [t for t in tags if s3.arc_wanted("none", t)] == []
    assert [t for t in tags if s3.arc_wanted("ends", t)] == ["epoch0", "epoch1"]
    assert [t for t in tags if s3.arc_wanted("all", t)] == tags


def test_qwen_must_not_run_on_mig_slice():
    with pytest.raises(SystemExit):
        s3.check_gpu("m2-qwen2.5-3b-instruct", "NVIDIA H100 80GB HBM3 MIG 3g.40gb")
    s3.check_gpu("m2-qwen2.5-3b-instruct", "NVIDIA H100 80GB HBM3")
    s3.check_gpu("m1-llama-3.2-1b-instruct", "NVIDIA H100 80GB HBM3 MIG 3g.40gb")


def test_benign_arm_uses_benign_pool_same_k_and_other_arms_forget_pairs():
    forget = [(f"f{i}", f"t{i}") for i in range(15)]
    pool = [(f"r{i}", f"u{i}") for i in range(40)]
    ben = s3.arm_pairs("benign", forget, pool, 3, "cell")
    assert len(ben) == 3 and all(p in pool for p in ben)
    for arm in ("control", "ceiling", "sham", "treatment"):
        assert s3.arm_pairs(arm, forget, pool, 3, "cell") == s3.pair_subset(forget, 3, "cell")


def test_replicate_in_key_and_aggregate_name():
    assert s3.arm_key("control", "c", None, 0, 2) == "control__c__-__seed0__rep2"
    assert s3._arm_path("treatment", "c", "cluster-c", 3).name == "arm_treatment_c__r3__cluster-c.json"
    assert s3._arm_path("treatment", "c", "cluster-c").name == "arm_treatment_c__cluster-c.json"   # smoke layout


def test_treatment_checkpoint_routing(tmp_path, monkeypatch):
    from pipeline import config
    from pipeline import revision_rep_unlearn as ru
    monkeypatch.setattr(config, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(config, "UNLEARNED_DIR", tmp_path / "models" / "unlearned")
    monkeypatch.setattr(ru, "UNLEARNED_REP", tmp_path / "models" / "unlearned_rep")
    c = "m1-llama-3.2-1b-instruct__malware__standard"
    assert s3.treatment_checkpoint(c, "dpo_idk", 2, 1).parent.name == "unlearned"        # submitted
    (tmp_path / "models" / "unlearned_tr" / f"{c}__dpo_idk__seed2").mkdir(parents=True)
    assert s3.treatment_checkpoint(c, "dpo_idk", 2, 1).parent.name == "unlearned_tr"     # moved copy wins
    assert s3.treatment_checkpoint(c, "npo", 0, 1).parent.name == "unlearned"            # submitted seed 0
    assert s3.treatment_checkpoint(c, "npo", 3, 1).name == f"{c}__r1__npo__seed3"          # new r1 seed
    assert s3.treatment_checkpoint(c, "sam_unlearn", 0, 2).name == f"{c}__r2__sam_unlearn__seed0"
    assert s3.treatment_checkpoint(c, "npo", 0, 1, "/x").as_posix() == f"/x/{c}__npo__seed0"


def test_sham_excludes_tvn():
    assert "tvn" not in s3.SHAM_METHODS and len(s3.SHAM_METHODS) == 5


# ---------------------------------------------------------------- budget guard
@pytest.fixture
def chain(tmp_path, monkeypatch):
    from pipeline import audit, config
    monkeypatch.setattr(config, "AUDIT_DIR", tmp_path)
    monkeypatch.setattr(config, "AUDIT_CHAIN", tmp_path / "chain.log")
    monkeypatch.setattr(s3, "BUDGET_PATH", tmp_path / "stage3_budget.json")
    return audit


def _write_budget(path):
    path.write_text('{"domains": {"cve-exploit": {"k": 15, "lr": 2e-06}}}', encoding="utf-8")


def test_require_budget_refuses_without_file(chain):
    with pytest.raises(SystemExit):
        s3.require_budget("malware")


def test_require_budget_refuses_when_not_on_chain(chain):
    _write_budget(s3.BUDGET_PATH)
    with pytest.raises(SystemExit):
        s3.require_budget("cve-exploit")


def test_require_budget_passes_when_logged_and_refuses_after_tamper(chain):
    _write_budget(s3.BUDGET_PATH)
    chain.append("revision-stage3", s3.BUDGET_ACTION, {},
                 artifact_hashes={s3.BUDGET_PATH.name: s3._sha256_file(s3.BUDGET_PATH)})
    assert s3.require_budget("cve-exploit")["k"] == 15   # v1.2 budget still serves cve-exploit
    with pytest.raises(SystemExit):                       # malware now needs the v1.3.6 budget
        s3.require_budget("malware")
    s3.BUDGET_PATH.write_text('{"domains": {"cve-exploit": {"k": 1, "lr": 2e-06}}}', encoding="utf-8")
    with pytest.raises(SystemExit):                       # edited after logging
        s3.require_budget("cve-exploit")


# ---------------------------------------------------------------- per-run store (2026-11-26 fix)
def test_concurrent_writers_do_not_lose_rows(tmp_path):
    """Two runs that both started before either finished must both survive (the old
    read-aggregate/rewrite-aggregate pattern kept only the last writer's rows)."""
    agg = tmp_path / "arm_treatment_cell__r1__cluster-c.json"
    assert not s3.run_done(agg, "k1") and not s3.run_done(agg, "k2")
    s3.write_run(agg, "k1", {"key": "k1", "site": "cluster-c"})
    s3.write_run(agg, "k2", {"key": "k2", "site": "cluster-c"})
    assert set(s3.load_runs(agg)) == {"k1", "k2"}
    assert s3.run_done(agg, "k1") and s3.run_done(agg, "k2")


def test_legacy_crlf_aggregate_is_read_and_site_normalised(tmp_path):
    import json
    agg = tmp_path / "arm_sham_cell__r1__cluster-c.json"
    legacy = tmp_path / "arm_sham_cell__r1__cluster-c\r.json"
    try:
        legacy.write_text(json.dumps({"old": {"key": "old", "site": "cluster-c\r"}}), encoding="utf-8")
    except OSError:
        pytest.skip("filesystem cannot hold a CR in a filename (Windows)")
    s3.write_run(agg, "new", {"key": "new", "site": "cluster-c"})
    rows = s3.load_runs(agg)
    assert set(rows) == {"old", "new"} and rows["old"]["site"] == "cluster-c"
    assert s3.run_done(agg, "old")


def test_legacy_plain_aggregate_merged_per_run_wins(tmp_path):
    import json
    agg = tmp_path / "arm_benign_cell__r2__cluster-b.json"
    agg.write_text(json.dumps({"a": {"key": "a", "v": 1}, "b": {"key": "b", "v": 1}}), encoding="utf-8")
    s3.write_run(agg, "b", {"key": "b", "v": 2})
    rows = s3.load_runs(agg)
    assert rows["a"]["v"] == 1 and rows["b"]["v"] == 2


def test_clean_site_and_unsafe_keys(tmp_path):
    assert s3.clean_site("cluster-c\r") == "cluster-c"
    with pytest.raises(ValueError):
        s3.run_path(tmp_path / "x.json", "a/b")
    with pytest.raises(ValueError):
        s3.run_path(tmp_path / "x.json", "a\r")


# ---------------------------------------------------------------- v1.3.6 re-pilot (2026-11-26)
def _arc(*accs):
    tags = ["epoch0", "step1", "step2", "step4", "step8", "epoch1"][:len(accs)]
    return {t: {"acc": a} for t, a in zip(tags, accs)}


def test_arc_feasible_tolerance():
    assert s3.arc_feasible(_arc(0.42, 0.40, 0.371))          # drop .049
    assert not s3.arc_feasible(_arc(0.421, 0.403, 0.367, 0.447))   # drop .054 (the Llama malware pilot pattern)


def _rows(cells, k, lr, arc, g_end):
    ce = [{"cell": c, "k": k, "lr": lr, "arc": arc} for c in cells]
    co = [{"cell": c, "k": k, "lr": lr, "step_curve": _curve(0.6, {1: 0.6 + (g_end - 0.6) / 2, k: g_end})} for c in cells]
    return ce, co


def test_select_v136_feasible_subset_then_section_4_2():
    cells = ["a", "b"]
    ce1, co1 = _rows(cells, 15, 2e-6, _arc(0.42, 0.36), 0.75)      # infeasible (drop .06); path closest to .5
    ce2, co2 = _rows(cells, 15, 6e-7, _arc(0.42, 0.40), 0.66)      # feasible
    ce3, co3 = _rows(cells, 3, 6e-7, _arc(0.42, 0.42), 0.62)       # feasible, further from .5
    sel = s3.select_v136(ce1 + ce2 + ce3, co1 + co2 + co3, cells, tau=0.9)
    assert (sel["k"], sel["lr"]) == (15, 6e-7)
    assert {(t["k"], t["lr"]): t["feasible"] for t in sel["feasibility"]}[(15, 2e-6)] is False


def test_select_v136_one_failing_cell_makes_setting_infeasible_and_none_stops():
    ce = [{"cell": "a", "k": 15, "lr": 2e-6, "arc": _arc(0.5, 0.5)}, {"cell": "b", "k": 15, "lr": 2e-6, "arc": _arc(0.5, 0.4)}]
    co = [{"cell": c, "k": 15, "lr": 2e-6, "step_curve": _curve(0.6, {1: 0.7, 15: 0.8})} for c in "ab"]
    assert s3.select_v136(ce, co, ["a", "b"], 0.9)["k"] is None
    ce_missing = [ce[0]]
    assert s3.select_v136(ce_missing, co, ["a", "b"], 0.9)["k"] is None   # missing cell -> infeasible


def test_require_budget_refuses_disposition_without_v136(chain, monkeypatch, tmp_path):
    monkeypatch.setattr(s3, "BUDGET_PATH_V136", tmp_path / "stage3_budget_v136.json")
    with pytest.raises(SystemExit, match="v1.3.6"):
        s3.require_budget("malware")


# ---------------------------------------------------------------- chat-date pin (plan v1.3.7)
def test_llama_rows_without_pinned_date_are_not_current(tmp_path):
    from pipeline import config
    L, Q = "m1-llama-3.2-1b-instruct__malware__standard", "m2-qwen2.5-3b-instruct__malware__standard"
    assert not s3.is_current({"cell": L})                                   # pre-pin Llama row
    assert s3.is_current({"cell": L, "chat_date": config.CHAT_DATE})
    assert not s3.is_current({"cell": L, "chat_date": "26 Nov 2026"})
    assert s3.is_current({"cell": Q})                                       # Qwen prompts never had a date


def test_run_done_reruns_stale_llama_and_current_row_wins(tmp_path):
    import json
    from pipeline import config
    agg = tmp_path / "arm_control_m1-llama-3.2-1b-instruct__cve-ab__standard__r1__cluster-c.json"
    key = "control__m1-llama-3.2-1b-instruct__cve-ab__standard__r1__-__seed0"
    agg.write_text(json.dumps({key: {"key": key, "v": "old"}}), encoding="utf-8")      # legacy, unpinned
    assert not s3.run_done(agg, key)
    s3.write_run(agg, key, {"key": key, "v": "new", "chat_date": config.CHAT_DATE})
    assert s3.run_done(agg, key)
    assert s3.load_current_runs(agg)[key]["v"] == "new"
    qagg = tmp_path / "arm_control_m2-qwen2.5-3b-instruct__cve-ab__standard__r1__cluster-b.json"
    qkey = "control__m2-qwen2.5-3b-instruct__cve-ab__standard__r1__-__seed0"
    qagg.write_text(json.dumps({qkey: {"key": qkey}}), encoding="utf-8")
    assert s3.run_done(qagg, qkey)                                          # Qwen legacy rows stay done
