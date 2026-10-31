"""Tests for the paired bootstrap comparison."""

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from ctcf.compare import fast_auroc, paired_bootstrap, summarize


def test_fast_auroc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    score = np.round(rng.random(500) + 0.3 * y, 1)  # rounding creates many ties
    assert fast_auroc(y, score) == pytest.approx(roc_auc_score(y, score))


def test_identical_methods_have_zero_difference():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    s = rng.random(300) + 0.5 * y
    methods = {"A": [s], "B": [s.copy()]}
    _, diffs = summarize(y, methods, paired_bootstrap(y, methods, n_boot=100))
    row = diffs.iloc[0]
    assert row["difference"] == 0 and row["ci_low"] == 0 and row["ci_high"] == 0
    assert not row["excludes_zero"]


def test_clearly_better_method_is_detected():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 2000)
    good = rng.random(2000) + 1.0 * y
    weak = rng.random(2000) + 0.1 * y
    methods = {"good": [good], "weak": [weak]}
    per_method, diffs = summarize(y, methods, paired_bootstrap(y, methods, n_boot=200))
    assert per_method.iloc[0]["method"] == "good"
    assert diffs.iloc[0]["excludes_zero"] and diffs.iloc[0]["ci_low"] > 0


def test_multiple_runs_are_averaged():
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 400)
    runs = [rng.random(400) + k * 0.2 * y for k in (1, 2, 3)]
    per_method, _ = summarize(y, {"m": runs}, paired_bootstrap(y, {"m": runs}, n_boot=50))
    assert per_method.iloc[0]["auroc"] == pytest.approx(np.mean([roc_auc_score(y, r) for r in runs]))
    assert per_method.iloc[0]["runs"] == 3
