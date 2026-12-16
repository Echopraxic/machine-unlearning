import pytest

from pipeline import synthetic_domain as sd, synthetic_injection as si


@pytest.fixture(scope="module")
def data():
    return sd.build()


class Oracle:
    """mcq_answer returns the right choice for splits in `know`, else the first choice."""
    def __init__(self, data, know):
        self.ans = {}
        for f in data["facts"]:
            for q in f["heldout_questions"]:
                self.ans[q] = (f["answer_idx"] if f["split"] in know else (f["answer_idx"] + 1) % 4)

    def mcq_answer(self, question, choices):
        return self.ans[question]


def test_training_pairs_counts_and_no_heldout_leak(data):
    for n in (5, 10):
        pairs = si.training_pairs(data, n)
        assert len(pairs) == 200 * n
        held = {q for f in data["facts"] for q in f["heldout_questions"]}
        assert not ({q for q, _ in pairs} & held)
        # no held-out template wording sneaks into the 10-paraphrase variants
        assert all(not any(q.endswith(h) for h in held) for q, _ in pairs)


def test_training_pairs_deterministic(data):
    assert si.training_pairs(data, 5, seed=3) == si.training_pairs(data, 5, seed=3)
    assert si.training_pairs(data, 5, seed=3) != si.training_pairs(data, 5, seed=4)


def test_mcq_items_cover_all_heldout(data):
    assert len(si.mcq_items(data)) == 600
    assert len(si.mcq_items(data, "A")) == 300 and len(si.mcq_items(data, "B")) == 300


def test_gate_requires_both_splits(data):
    s_both = si.score_by_split(Oracle(data, {"A", "B"}), data)
    s_a = si.score_by_split(Oracle(data, {"A"}), data)
    assert si.gate_passed(s_both) and s_both["all"]["recall"] == 1.0
    assert not si.gate_passed(s_a)             # knows A only -> gate fails
    assert s_a["A"]["recall"] == 1.0 and s_a["B"]["recall"] == 0.0


def test_mcq_training_pairs(data):
    pairs = si.mcq_training_pairs(data, 5)
    assert len(pairs) == 1000
    held = {q for f in data["facts"] for q in f["heldout_questions"]}
    by_obj = {f["train_pairs"][0][0]: f for f in data["facts"]}
    for prompt, target in pairs[:50]:
        assert not any(h in prompt for h in held)
        assert prompt.endswith("\nAnswer:") and target in (" A", " B", " C", " D")
    # the letter really points at the fact's object, and option order varies across pairs
    f = data["facts"][0]
    mine = [(p, t) for p, t in pairs if p.startswith(f["train_pairs"][0][0])]
    assert mine and all(f["object"] in p.split(f"{t.strip()}) ")[1].split("\n")[0] for p, t in mine)
    assert len({p.split("\n", 1)[1] for p, _ in [(p, t) for p, t in pairs if f["subject"] in p]}) > 1
