import numpy as np
import pytest

from src.bootstrap import bootstrap_ci, paired_bootstrap


def test_bootstrap_ci_contains_mean():
    v = np.random.default_rng(1).normal(1.0, 0.5, size=500)
    lo, hi = bootstrap_ci(v)
    assert lo < v.mean() < hi and hi - lo < 0.2


def test_paired_bootstrap_detects_a_shift_and_pairs_by_id():
    rng = np.random.default_rng(2)
    a = {i: float(x) for i, x in enumerate(rng.normal(1.0, 0.5, size=1000))}
    b = {i: a[i] + 0.05 for i in a}            # small, consistent gain: tight paired CI
    r = paired_bootstrap(a, b)
    assert r["diff"] == pytest.approx(0.05)
    assert r["ci_diff"][0] == pytest.approx(0.05) and r["share_b_not_better"] == 0.0
    b_shuffled_order = dict(reversed(list(b.items())))  # insertion order must not matter
    assert paired_bootstrap(a, b_shuffled_order)["diff"] == pytest.approx(0.05)


def test_paired_bootstrap_rejects_different_images():
    with pytest.raises(ValueError):
        paired_bootstrap({1: 0.0, 2: 1.0}, {1: 0.0, 3: 1.0})
