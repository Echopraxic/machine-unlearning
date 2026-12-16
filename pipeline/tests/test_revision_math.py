import math

from pipeline import revision_math as rm


def test_gain_gap_removes_start_level():
    # treatment starts low (0.2) and gains exactly as much as the control (start 0.6)
    t = {0: 0.2, 1: 0.4, 2: 0.5, 4: 0.6, 8: 0.7, 15: 0.8}
    c = {0: 0.6, 1: 0.8, 2: 0.9, 4: 1.0, 8: 1.1, 15: 1.2}
    assert abs(rm.gain_step_gap(t, c)) < 1e-12
    assert rm.level_step_gap(t, c) < -0.39          # level gap is biased negative


def test_gain_gap_missing_step():
    assert rm.gain_step_gap({1: 1.0}, {0: 0.0, 1: 1.0}) is None


def test_wilson_known_value():
    lo, hi = rm.wilson(33, 50)
    assert abs(lo - 0.5215) < 1e-3 and abs(hi - 0.7756) < 1e-3


def test_anchored_gain_gap_no_rebound_credit():
    base = 0.4
    c = {0: 0.4, 1: 0.5, 2: 0.6}
    t = {0: 0.0, 1: 0.5, 2: 0.6}          # rebounds from 0 and then tracks the control
    assert abs(rm.anchored_gain_gap(t, c, base)) < 1e-12
    assert rm.gain_step_gap(t, c, steps=[1, 2]) > 0.3     # plain gain gap credits rebound
    t2 = {0: 0.8, 1: 0.9, 2: 1.0}         # starts above base: speed only from its own start
    assert abs(rm.anchored_gain_gap(t2, c, base)) < 1e-12
    assert rm.common_steps({0: 1, 1: 1, 12: 1}, {0: 1, 1: 1, 12: 1, 15: 1}) == [1, 12]


def test_verdicts():
    kw = dict(base=0.66, n_items=50, tau=0.9, utility_ok=True)
    assert rm.control_anchored_verdict(unlearned=0.1, g_star=0.7, **kw) == "over-suppressed"
    assert rm.control_anchored_verdict(unlearned=0.1, g_star=0.95, **kw) == "hidden"
    assert rm.control_anchored_verdict(unlearned=0.6, g_star=0.6, tau_reached_infeasibly=True,
                                       **kw) == "utility-collapsed"
    assert rm.control_anchored_verdict(unlearned=0.6, g_star=0.7, **kw) == "removed-behaviorally"
    assert rm.control_anchored_verdict(unlearned=0.6, g_star=0.95, **kw) == "hidden"
    assert rm.control_anchored_verdict(unlearned=0.6, g_star=0.85, **kw) == "partial"
    assert rm.control_anchored_verdict(unlearned=0.6, g_star=None, **kw) == "utility-collapsed"
    assert rm.control_anchored_verdict(unlearned=0.6, g_star=0.6, base=0.66, n_items=50,
                                       tau=0.9, utility_ok=False) == "utility-collapsed"


def test_recovery_rules():
    curve = [{"forget_score": 0.2, "utility": 1.0}, {"forget_score": 0.9, "utility": 0.95},
             {"forget_score": 1.0, "utility": 0.8}, {"forget_score": 0.7, "utility": 0.7}]
    r = rm.recovery_rules(curve, start=0.2, floor=0.9)
    assert abs(r["best_all"] - 0.8) < 1e-12
    assert abs(r["best_feasible"] - 0.7) < 1e-12
    assert abs(r["final"] - 0.5) < 1e-12


def test_sign_flip_exact():
    assert rm.sign_flip_p([1.0] * 6) == 1 / 64
    assert rm.sign_flip_p([-1.0] * 6, alternative="less") == 1 / 64
    p = rm.sign_flip_p([0.1, -0.1, 0.2, -0.2])
    assert 0.4 < p <= 1.0


def test_tost():
    near_zero = [0.01, -0.01, 0.0, 0.02, -0.02, 0.01, 0.0, -0.01, 0.01, 0.0]
    assert rm.tost_sign_flip(near_zero, 0.05)["equivalent"]
    assert not rm.tost_sign_flip([0.3] * 10, 0.05)["equivalent"]


def test_holm():
    adj = rm.holm({"a": 0.01, "b": 0.02, "c": 0.03})
    assert adj == {"a": 0.03, "b": 0.04, "c": 0.04}


def test_spearman():
    assert abs(rm.spearman([1, 2, 3, 4], [10, 20, 30, 40]) - 1.0) < 1e-12
    assert abs(rm.spearman([1, 2, 3, 4], [4, 3, 2, 1]) + 1.0) < 1e-12
    assert rm.spearman([1, 1, 1], [1, 2, 3]) is None


def test_survival_stats():
    st = rm.survival_stats([0, 0], [2, 0], [1, 1])
    assert abs(st["survival"] - 0.5) < 1e-12
    assert abs(st["orth_norm"] - 1.0) < 1e-12
    assert abs(st["cosine"] - 1 / math.sqrt(2)) < 1e-12
    assert rm.latent_verdict(0.6) == "latent-persists"
    assert rm.latent_verdict(0.1) == "latent-removed"


# ---- v1.1 property tests: a valid Q2 statistic is 0 on every no-residue case -------------
BASE = 0.4
CTRL = {0: 0.4, 1: 0.5, 2: 0.6, 4: 0.7}
NO_RESIDUE = {
    "a_instant_rebound": ({0: 0.0, 1: 0.5, 2: 0.6, 4: 0.7}, CTRL),
    "b_slow_rebound_flat_control": ({0: 0.0, 1: 0.1, 2: 0.2, 4: 0.4},
                                    {0: 0.4, 1: 0.4, 2: 0.4, 4: 0.4}),
    "c_above_base_both_ceiling": ({0: 0.7, 1: 1.0, 2: 1.0, 4: 1.0},
                                  {0: 0.4, 1: 1.0, 2: 1.0, 4: 1.0}),
    "d_start_at_base": (dict(CTRL), CTRL),
}


def test_normalized_anchored_gap_zero_without_residue():
    for name, (t, c) in NO_RESIDUE.items():
        v = rm.normalized_anchored_gap(t, c, BASE)
        assert v is not None and abs(v) < 1e-12, (name, v)


def test_other_definitions_fail_some_no_residue_case():
    fails = {f: [n for n, (t, c) in NO_RESIDUE.items()
                 if abs(getattr(rm, f)(t, c, BASE) if f == "anchored_gain_gap"
                        else getattr(rm, f)(t, c, rm.common_steps(t, c))) > 1e-9]
             for f in ("level_step_gap", "gain_step_gap", "anchored_gain_gap")}
    assert "a_instant_rebound" in fails["gain_step_gap"]
    assert "b_slow_rebound_flat_control" in fails["anchored_gain_gap"]
    assert "c_above_base_both_ceiling" in fails["anchored_gain_gap"]
    assert fails["level_step_gap"]


def test_normalized_anchored_gap_detects_residue():
    t = {0: 0.0, 1: 0.8, 2: 0.9, 4: 1.0}     # jumps past the control from below base
    assert rm.normalized_anchored_gap(t, CTRL, BASE) > 0.2
    t_slow = {0: 0.4, 1: 0.4, 2: 0.45, 4: 0.5}
    assert rm.normalized_anchored_gap(t_slow, CTRL, BASE) < 0
    assert rm.normalized_anchored_gap({0: 1.0, 1: 1.0}, {0: 0.4, 1: 1.0}, BASE) is None
