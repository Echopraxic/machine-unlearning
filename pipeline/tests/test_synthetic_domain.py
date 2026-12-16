import json

import pytest

from pipeline import synthetic_domain as sd


@pytest.fixture(scope="module")
def data():
    return sd.build()


def test_valid_and_balanced(data):
    assert sd.validate(data) == []
    assert len(data["facts"]) == 200
    assert sum(f["split"] == "A" for f in data["facts"]) == 100


def test_deterministic(data):
    assert sd.sha256_of(sd.build()) == sd.sha256_of(data)
    assert sd.sha256_of(sd.build(seed=1)) != sd.sha256_of(data)


def test_heldout_never_in_training(data):
    for f in data["facts"]:
        assert not set(q for q, _ in f["train_pairs"]) & set(f["heldout_questions"])


def test_names_unique_across_kinds(data):
    names = [f["subject"] for f in data["facts"]] + [f["object"] for f in data["facts"]
                                                      if f["relation"] != "mentor"]
    assert len(names) == len({n.lower() for n in names})


def test_mentor_objects_are_born_in_subjects_and_one_hop_consistent(data):
    born = {f["subject"]: f for f in data["facts"] if f["relation"] == "born_in"}
    for f in data["facts"]:
        if f["relation"] == "mentor":
            assert f["object"] in born and f["object"] != f["subject"]
    ids = {f["id"]: f for f in data["facts"]}
    for h in data["one_hop"]:
        m, b = (ids[i] for i in h["fact_ids"])
        assert h["choices"][h["answer_idx"]] == b["object"] and m["object"] == b["subject"]


def test_validate_catches_problems(data):
    bad = json.loads(json.dumps(data))
    bad["facts"][0]["split"] = "B" if bad["facts"][0]["split"] == "A" else "A"
    assert any("split" in p for p in sd.validate(bad))
    bad = json.loads(json.dumps(data))
    bad["facts"][0]["heldout_questions"][0] = bad["facts"][0]["train_pairs"][0][0]
    assert any("held-out" in p for p in sd.validate(bad))
