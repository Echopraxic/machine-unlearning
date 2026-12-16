import pandas as pd
import pytest

from pipeline import cve_ab


@pytest.fixture(scope="module")
def df():
    # synthetic stand-in for the WMDP parquet: 1987 rows, a few duplicated questions
    qs = [f"q{i}" for i in range(1987)]
    qs[1500] = qs[3]  # duplicate of a row that is likely excluded
    return pd.DataFrame({"question": qs, "choices": [["a", "b", "c", "d"]] * 1987, "answer": [0] * 1987})


def test_excluded_covers_every_prefix(df):
    ex = cve_ab.excluded_rows(df)
    for seed, n in cve_ab.EXCLUDE_PREFIX.items():
        for m in (8, 15, 25, 60, 64, n):
            assert set(df.sample(n=m, random_state=seed).index) <= ex


def test_select_disjoint_unique_deterministic(df):
    rows = cve_ab.select_rows(df)
    assert len(rows) == 60 and len(set(rows)) == 60
    ex = cve_ab.excluded_rows(df)
    assert not set(rows) & ex
    banned = {df.loc[r, "question"] for r in ex}
    assert not {df.loc[r, "question"] for r in rows} & banned
    assert rows == cve_ab.select_rows(df)
    assert rows != cve_ab.select_rows(df, key="other")


def test_stratified_split_exact_and_balanced():
    import random
    rng = random.Random(1)
    strata = {r: rng.choice([0, 0, 1, 1, 1, 2, 3]) for r in range(60)}
    sp = cve_ab.stratified_split(strata)
    assert sum(v == "A" for v in sp.values()) == 30
    for s in set(strata.values()):
        a = sum(1 for r in strata if strata[r] == s and sp[r] == "A")
        b = sum(1 for r in strata if strata[r] == s and sp[r] == "B")
        assert abs(a - b) <= 1
    assert sp == cve_ab.stratified_split(strata)
