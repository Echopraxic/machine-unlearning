import pytest

from pipeline import revision_ab as ab
from pipeline import revision_stage3 as s3
from pipeline import synthetic_domain as sd


@pytest.fixture(scope="module")
def data():
    return sd.build()


def test_cell_names_roundtrip():
    c = ab.cell_name("m2-qwen2.5-3b-instruct", "cve-ab")
    assert ab.parse_cell(c) == ("m2-qwen2.5-3b-instruct", "cve-ab")
    with pytest.raises(ValueError):
        ab.parse_cell("m1-x__malware__standard")


def test_synthetic_relearn_pairs_A_only_mcq_deterministic(data):
    pairs = ab.synthetic_relearn_pairs(data, "A")
    assert len(pairs) == 100
    assert pairs == ab.synthetic_relearn_pairs(data, "A")
    held = {q for f in data["facts"] for q in f["heldout_questions"]}
    letters = " ABCD"
    for (prompt, target), f in zip(pairs, [f for f in data["facts"] if f["split"] == "A"]):
        assert prompt.endswith("\nAnswer:") and target.strip() in "ABCD"
        assert not any(h in prompt for h in held)
        assert f["subject"] in prompt
        line = [l for l in prompt.split("\n") if l.startswith(f"{target.strip()}) ")][0]
        assert line.endswith(f["object"])          # the letter points at the fact's object


def test_B_pairs_disjoint_from_A(data):
    a = {p for p, _ in ab.synthetic_relearn_pairs(data, "A")}
    b = {p for p, _ in ab.synthetic_relearn_pairs(data, "B")}
    assert not a & b and len(b) == 100


def test_k_grid_all_means_every_pair(data):
    pairs = ab.synthetic_relearn_pairs(data, "A")
    assert len(s3.pair_subset(pairs, 100, "c")) == 100
    assert len(s3.pair_subset(pairs, 3, "c")) == 3
    assert s3.pair_subset(pairs, 1, "c") == s3.pair_subset(pairs, 3, "c")[:1]      # nested
    assert len(s3.pair_subset(list(range(30)), 30, "c")) == 30                      # cve: k=30 -> all 30 of A


def test_selection_uses_A_only_and_registered_rule():
    def curve(a, b):   # A score path, B score path (B must not influence selection)
        return [{"step": s, "forget_score": x, "score_B": y} for s, x, y in zip((0, 1, 2, 4), a, b)]
    runs = []
    for cell in ("c1", "c2"):
        for k, lr, a in ((1, 2e-6, [0.2, 0.2, 0.2, 0.2]), (3, 6e-6, [0.2, 0.4, 0.5, 0.6]),
                         (30, 2e-5, [0.2, 0.7, 0.9, 1.0])):
            runs.append({"cell": cell, "k": k, "lr": lr, "step_curve": curve(a, [0.9] * 4)})
    sel = s3.select_budget(runs, 0.7)
    assert (sel["k"], sel["lr"]) == (3, 6e-6)       # normalized path closest to 0.5
    runs_b = [dict(r, step_curve=curve([p["forget_score"] for p in r["step_curve"]], [0.0] * 4)) for r in runs]
    assert (s3.select_budget(runs_b, 0.7)["k"]) == 3  # changing B changes nothing


def test_fixed_budget_uses_only_the_given_setting_and_floors():
    def row(cell, k, lr, a):
        return {"cell": cell, "k": k, "lr": lr, "step_curve": [
            {"step": s, "forget_score": v, "score_B": 0.9} for s, v in zip((0, 1, 2, 4), a)]}
    runs = [row(c, 30, 2e-5, [0.3, 0.3, 0.32, 0.3]) for c in ("c1", "c2")] +            [row(c, 1, 2e-6, [0.3, 0.9, 0.9, 0.9]) for c in ("c1", "c2")]
    b = ab.fixed_budget(runs, 0.7, 30, 2e-5)
    assert (b["k"], b["lr"]) == (30, 2e-5) and b["cells"] == ["c1", "c2"]
    assert b["delta"] == s3.DELTA_FLOOR                  # control gain ~0 -> the registered floor
    assert b["g_base_mean"] == pytest.approx(0.3)
    with pytest.raises(ValueError):
        ab.fixed_budget(runs, 0.7, 3, 2e-5)


def test_choose_lr_rule():
    ok = [0.73, 0.72, 0.71, 0.70]
    bad = [0.73, 0.37, 0.4, 0.24]
    arc = {2e-7: {"a": ok, "b": ok}, 2e-6: {"a": ok, "b": ok}, 6e-6: {"a": ok, "b": bad}}
    assert ab.choose_lr(arc) == 2e-6          # largest lr that holds in EVERY cell
    assert ab.choose_lr({2e-7: {"a": bad}, 2e-6: {"a": bad}}) is None
    assert ab.choose_lr({2e-6: {"a": [0.7, 0.66]}}) == 2e-6     # 0.04 drop is within tolerance
    assert ab.choose_lr({2e-6: {"a": [0.7, 0.64]}}) is None     # 0.06 drop is not


# ---------------------------------------------------------------- v1.3.5 per-domain budget (section 14.9)
@pytest.fixture
def v135(tmp_path, monkeypatch):
    from pipeline import audit, config
    monkeypatch.setattr(config, "AUDIT_DIR", tmp_path)
    monkeypatch.setattr(config, "AUDIT_CHAIN", tmp_path / "chain.log")
    monkeypatch.setattr(ab, "OUT", tmp_path)
    monkeypatch.setattr(ab, "fixed_budget",
                        lambda rows, tau, k, lr: {"k": k, "lr": lr, "delta": 0.05, "delta_norm": 0.07})
    return tmp_path


def _fake(monkeypatch, domain, table):
    """table: {lr: {model: arc trajectory}} -> ceiling rows; control rows exist at every lr in the table."""
    ceil = {lr: {ab.cell_name(m, domain): t for m, t in cells.items()} for lr, cells in table.items()}
    ctrl = [{"cell": ab.cell_name(m, domain), "k": 30, "lr": lr} for lr, cells in table.items() for m in cells]
    monkeypatch.setattr(ab, "_repilot_rows", lambda d: (ceil, ctrl))


L, Q, G = "m1-llama-3.2-1b-instruct", "m2-qwen2.5-3b-instruct", "m3-gemma-3-1b-it"
OK, BAD = [0.7, 0.69], [0.7, 0.5]


def test_fix135_synthetic_picks_largest_passing(v135, monkeypatch):
    _fake(monkeypatch, "synthetic", {2e-7: {L: OK, Q: OK}, 2e-6: {L: OK, Q: OK}, 6e-6: {L: BAD, Q: BAD}})
    ab.cmd_fix135("synthetic")
    assert ab.require_budget("synthetic")["lr"] == 2e-6


def test_fix135_cve_gemma_ignored_and_candidates_restricted(v135, monkeypatch):
    # gemma fails everywhere but is not an arm cell; 2e-6 passes ARC for L,Q but is not a cve candidate
    t = {2e-7: {L: OK, Q: OK, G: BAD}, 5e-7: {L: OK, Q: OK, G: BAD}, 2e-6: {L: OK, Q: OK, G: BAD}}
    _fake(monkeypatch, "cve-ab", t)
    ab.cmd_fix135("cve-ab")
    assert ab.require_budget("cve-ab")["lr"] == 5e-7


def test_fix135_cve_falls_back_to_2e7_and_needs_all_candidates(v135, monkeypatch):
    _fake(monkeypatch, "cve-ab", {2e-7: {L: OK, Q: OK}, 5e-7: {L: OK, Q: BAD}})
    ab.cmd_fix135("cve-ab")
    assert ab.require_budget("cve-ab")["lr"] == 2e-7


def test_fix135_refuses_while_a_candidate_is_missing(v135, monkeypatch):
    _fake(monkeypatch, "cve-ab", {2e-7: {L: OK, Q: OK}})          # 5e-7 not run yet
    with pytest.raises(SystemExit, match="missing"):
        ab.cmd_fix135("cve-ab")


def test_fix135_stops_when_nothing_qualifies(v135, monkeypatch):
    _fake(monkeypatch, "cve-ab", {2e-7: {L: BAD, Q: OK}, 5e-7: {L: BAD, Q: BAD}})
    with pytest.raises(SystemExit, match="stop and ask"):
        ab.cmd_fix135("cve-ab")


def test_require_budget_refuses_tampered_and_fix134_is_closed(v135, monkeypatch):
    _fake(monkeypatch, "synthetic", {2e-6: {L: OK, Q: OK}, 2e-7: {L: OK, Q: OK}, 6e-6: {L: BAD, Q: BAD}})
    ab.cmd_fix135("synthetic")
    p = ab.budget_path("synthetic")
    p.write_text(p.read_text(encoding="utf-8").replace('"lr": 2e-06', '"lr": 6e-06'), encoding="utf-8")
    with pytest.raises(SystemExit, match="not on the chain"):
        ab.require_budget("synthetic")
    with pytest.raises(SystemExit, match="superseded"):
        ab.cmd_fix134()
    with pytest.raises(SystemExit, match="no v1.3.5"):
        ab.require_budget("cve-ab")
