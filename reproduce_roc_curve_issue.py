import numpy as np
from sklearn.metrics import roc_curve

def test_roc_curve_with_probability_estimates():
    rng = np.random.RandomState(42)
    y_true = rng.randint(0, 2, size=10)
    y_score = rng.rand(10)
    _, _, thresholds = roc_curve(y_true, y_score)
    assert np.logical_or(thresholds <= 1, thresholds >= 0).all()
    print("Thresholds:", thresholds)
    print("Max threshold:", thresholds.max())
    if thresholds.max() > 1:
        print("Issue reproduced: threshold exceeds 1")
    else:
        print("Issue not reproduced: all thresholds are <= 1")

if __name__ == "__main__":
    test_roc_curve_with_probability_estimates()
    print("Script completed successfully, no errors.")
