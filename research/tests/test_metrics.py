import numpy as np

from pulmoai_research.data import FINDINGS
from pulmoai_research.metrics import evaluate_probabilities, tune_thresholds


def test_thresholds_and_metrics_return_one_result_per_finding():
    y = np.array([[0, 0, 0, 0, 0], [1, 1, 0, 0, 0],
                  [0, 0, 1, 1, 1], [1, 0, 1, 0, 1]], dtype=np.float32)
    probabilities = np.array([[.1, .2, .1, .2, .1], [.9, .8, .2, .2, .3],
                              [.1, .2, .8, .9, .9], [.8, .2, .9, .1, .8]])
    thresholds = tune_thresholds(y, probabilities)
    result = evaluate_probabilities(y, probabilities, thresholds)
    assert list(result["per_finding"]) == list(FINDINGS)
    assert result["macro_auroc"] == 1.0
    assert result["micro_f1"] == 1.0


def test_undefined_auc_is_reported_as_null():
    y = np.zeros((3, 5), dtype=np.float32)
    probabilities = np.full((3, 5), 0.1)
    thresholds = {name: 0.5 for name in FINDINGS}
    result = evaluate_probabilities(y, probabilities, thresholds)
    assert result["per_finding"][FINDINGS[0]]["auroc"] is None
    assert result["macro_auroc"] is None

