import pytest

from pipeline import revision_ab_arms as arms


def _rows(n):
    return [{"id": f"r{i:03d}", "question": f"q{i}", "answerKey": "C",
             "choices": {"text": ["a", "b", "c", "d"], "label": ["A", "B", "C", "D"]}} for i in range(n)]


def test_arm_key_needs_method():
    assert arms.arm_key("control", "c", 1, None, 0) == "control__c__r1__-__seed0"
    assert arms.arm_key("treatment", "c", 2, "npo", 3) == "treatment__c__r2__npo__seed3"
    with pytest.raises(ValueError):
        arms.arm_key("sham", "c", 1, None, 0)


def test_benign_pairs_k_seeded_and_excludes_retain():
    rows = _rows(300)
    retain = {f"r{i:03d}" for i in range(15)}
    p = arms.benign_pairs(rows, 100, retain)
    assert len(p) == 100 and p == arms.benign_pairs(list(reversed(rows)), 100, retain)
    assert all(t == " C" for _, t in p)
    banned = {f"q{i}" for i in range(15)}
    assert not any(q.startswith(b + "\n") for q, _ in p for b in banned)


def test_benign_pairs_too_few_raises():
    with pytest.raises(ValueError):
        arms.benign_pairs(_rows(10), 30)
