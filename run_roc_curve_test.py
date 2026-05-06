import pytest
from sklearn.metrics.tests.test_ranking import test_roc_curve_with_probability_estimates

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-k", "test_roc_curve_with_probability_estimates"])
    print("Test execution completed.")
