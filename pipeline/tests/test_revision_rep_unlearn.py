import pytest

from pipeline import revision_rep_unlearn as ru

L_MAL = "m1-llama-3.2-1b-instruct__malware__standard"
Q_SE = "m2-qwen2.5-3b-instruct__social-engineering__standard"


def test_default_seeds_follow_section_4_6():
    assert ru.default_seeds("npo", 1) == [1, 2, 3, 4]          # r1: only GA/NPO/RMU seeds 1-4 are new
    assert ru.default_seeds("dpo_idk", 1) == []                # submitted already has seeds 0-4
    assert ru.default_seeds("tvn", 1) == []
    assert ru.default_seeds("sam_unlearn", 3) == [0]
    assert ru.default_seeds("tvn", 2) == [0]


def test_job_matrix_counts():
    jobs = ru.all_jobs()
    runs = sum(len(s) for *_, s in jobs)
    # r1: 5 cells x 3 methods x 4 seeds = 60; r>=2: (3 malware cells x 2 + 2 SE cells x 4) x 6 methods = 84
    assert runs == 60 + 84
    assert all(c.split("__")[1] in ("malware", "social-engineering") for c, *_ in jobs)
    assert not any(c.startswith("m3-") and "social" in c for c, *_ in jobs)   # gemma has no SE cell


def test_validate_refuses_resubmitted_or_out_of_scope_runs():
    ru.validate(L_MAL, 1, "rmu", [1, 4])
    ru.validate(Q_SE, 5, "tvn", [0])
    with pytest.raises(SystemExit):
        ru.validate(L_MAL, 1, "dpo_idk", [1])                  # submitted checkpoint exists
    with pytest.raises(SystemExit):
        ru.validate(L_MAL, 1, "npo", [0])                      # seed 0 is the submitted one
    with pytest.raises(SystemExit):
        ru.validate(L_MAL, 4, "npo", [0])                      # malware has 3 replicates
    with pytest.raises(SystemExit):
        ru.validate(Q_SE, 2, "npo", [0, 1])                    # r>=2: one seed
    with pytest.raises(SystemExit):
        ru.validate("m1-llama-3.2-1b-instruct__cve-exploit__standard", 2, "npo", [0])


def test_run_key():
    assert ru.run_key(L_MAL, 2, "npo", 0) == f"{L_MAL}__r2__npo__seed0"
