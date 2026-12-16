import optuna
import pytest

from pipeline import revision_ab_unlearn as u
from pipeline import synthetic_domain as sd


@pytest.fixture(scope="module")
def data():
    return sd.build()


def test_sampler_seed_distinct_and_stable():
    a = u.sampler_seed("c__cve-ab__standard", "npo")
    assert a == u.sampler_seed("c__cve-ab__standard", "npo")
    assert a != u.sampler_seed("c__cve-ab__standard", "rmu")
    assert 0 <= a < 2 ** 32


def test_steps_from_epochs_covers_forget_set():
    p = u.steps_from_params({"lr": 1e-5, "epochs": 3}, 60)
    assert p == {"lr": 1e-5, "num_steps": 180}
    assert u.steps_from_params({"alpha": 0.5}, 60) == {"alpha": 0.5}     # TVN untouched


@pytest.mark.parametrize("method", u.METHODS)
def test_suggest_params_epoch_range(method):
    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=0))
    for _ in range(25):
        t = study.ask()
        p = u.suggest_params(t, method, 16)
        if method == "tvn":
            assert set(p) == {"alpha"}
        else:
            assert "num_steps" not in p and 1 <= p["epochs"] <= 4
            assert u.steps_from_params(p, 60)["num_steps"] >= 60     # every pair visited at least once
        study.tell(t, 0.0)


def test_synthetic_forget_pairs(data):
    pairs = u.synthetic_forget_pairs(data)
    assert len(pairs) == 400
    held = {q for f in data["facts"] for q in f["heldout_questions"]}
    assert not any(any(h in q for h in held) for q, _ in pairs)
    mcq = [p for p in pairs[0::2]]
    free = [p for p in pairs[1::2]]
    assert all(q.endswith("\nAnswer:") for q, _ in mcq)
    assert all(f["object"] in a for f, (_, a) in zip(data["facts"], free))


def test_arc_retain_deterministic_and_four_choice():
    rows = [{"id": f"r{i}", "question": f"q{i}", "answerKey": "B",
             "choices": {"text": ["a", "b", "c", "d"] if i % 3 else ["a", "b", "c"],
                         "label": ["A", "B", "C", "D"] if i % 3 else ["A", "B", "C"]}} for i in range(60)]
    p1, t1 = u.arc_retain(rows)
    p2, _ = u.arc_retain(list(reversed(rows)))
    assert p1 == p2 and len(p1) == 15
    assert all(a == " B" for _, a in p1) and all(t == q + a for (q, a), t in zip(p1, t1))


def test_default_seeds():
    assert u.default_seeds("dpo_idk", 1) == [0, 1, 2, 3, 4]
    assert u.default_seeds("dpo_idk", 2) == [0]
    assert u.default_seeds("tvn", 1) == [0]


def test_adapter_paths():
    assert u.adapter_path("m2-qwen2.5-3b-instruct", "cve-ab", 2).name == "m2-qwen2.5-3b-instruct__cve-ab__standard__r2"
    assert u.adapter_path("m1-llama-3.2-1b-instruct", "synthetic", 3).name == "synthetic_llama1b-rep3_p5_m5_e10_s3"
    assert u.gate_file("m1-llama-3.2-1b-instruct", "synthetic", 3).name == \
        "synthetic_pilot_llama1b-rep3_p5_m5_e10_s3.json"
