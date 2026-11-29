"""Unit checks for the validation-only alarm-budget selector.

Requires the research extras, just like the benchmark itself.
"""
import sys
from pathlib import Path
import numpy as np
import pytest

for module in ("xgboost", "lightgbm", "catboost", "matplotlib"):
    pytest.importorskip(module)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_chapter5_unified import choose_threshold

def test_threshold_does_not_split_tied_scores():
    y = [1, 1, 0, 0]
    scores = np.array([.8, .8, .2, .1])
    t, status = choose_threshold(y, scores, .25)
    assert np.isinf(t)
    assert status == "always_off_optimum"
    assert (scores >= t).mean() == 0

def test_best_feasible_threshold():
    y = [1, 0, 1, 0]
    scores = np.array([.9, .8, .7, .1])
    t, status = choose_threshold(y, scores, .25)
    assert t == .9
    assert status == "validated"

def test_single_class_validation():
    t, status = choose_threshold([1, 1], [.8, .3], .30)
    assert np.isinf(t)
    assert status == "one_class_validation"

def test_nonfinite_scores_rejected():
    with pytest.raises(ValueError):
        choose_threshold([0, 1], [.1, np.nan], .30)
