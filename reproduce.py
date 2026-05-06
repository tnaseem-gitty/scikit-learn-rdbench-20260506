import numpy as np
from sklearn.metrics import roc_curve

def test_roc_curve_with_probablity_estimates():
    rng = np.random.RandomState(42)
    y_true = rng.randint(0, 2, size=10)
    y_score = rng.rand(10)
    _, _, thresholds = roc_curve(y_true, y_score)
    print("Thresholds:", thresholds)
    assert np.logical_or(thresholds <= 1, thresholds >= 0).all()

test_roc_curve_with_probablity_estimates()
