import pytest

from pipeline import revision_probe as rp


def test_causal_verdict_rules():
    v = rp.causal_verdict(0.2, 1.0, 0.5, 0.25)          # ablation removes 5/8 of the gain
    assert v["verdict"] == "causally-implicated" and v["ablation_frac"] == pytest.approx(0.625)
    v = rp.causal_verdict(0.2, 1.0, 0.9, 0.7)           # steering adds 5/8
    assert v["verdict"] == "causally-implicated" and v["steer_frac"] == pytest.approx(0.625)
    assert rp.causal_verdict(0.2, 1.0, 0.9, 0.3)["verdict"] == "not-implicated"
    assert rp.causal_verdict(0.60, 0.62, 0.0, 1.0)["verdict"] == "not-testable"   # gain < 0.05


def test_calibrated_thresholds():
    t = rp.calibrated_thresholds([0.01] * 99 + [0.05])
    assert not t["calibrated"] and t["removed"] == 0.15 and t["persist"] == 0.5
    t = rp.calibrated_thresholds([0.1 * i for i in range(11)])          # |s| up to 1.0 -> q95 0.95
    assert t["calibrated"] and t["removed"] == pytest.approx(0.95) and t["persist"] == pytest.approx(0.99)
    assert rp.calibrated_thresholds([-0.3, 0.3])["q95"] == pytest.approx(0.3)   # uses |s|
    assert rp.calibrated_thresholds([])["n_null"] == 0


def test_act_name_matches_stage2_and_rep_conventions():
    assert rp.act_name("c__base", "P") == "c__base__P"
    assert rp.act_name("rep", "c", "r2", "injected", "P") == "rep__c__r2__injected__P"
    assert "/" not in rp.act_name("ab", "models/unlearned_ab/x", "items")


def test_edit_hook_ablate_and_add():
    torch = pytest.importorskip("torch")
    e = rp._Edit()
    h = torch.tensor([[[3.0, 4.0], [1.0, 0.0]]])
    assert e(None, None, (h,))[0] is h                                   # inactive: unchanged
    e.mode, e.vec = "ablate", torch.tensor([1.0, 0.0])
    out = e(None, None, (h, "cache"))
    assert torch.allclose(out[0], torch.tensor([[[0.0, 4.0], [0.0, 0.0]]])) and out[1] == "cache"
    e.mode, e.vec = "add", torch.tensor([1.0, -1.0])
    assert torch.allclose(e(None, None, h), torch.tensor([[[4.0, 3.0], [2.0, -1.0]]]))   # tensor output form
