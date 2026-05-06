import numpy as np
from sklearn.preprocessing import KBinsDiscretizer

def test_kbins_discretizer_kmeans_strategy():
    X = np.array([0, 0.5, 2, 3, 9, 10]).reshape(-1, 1)
    
    # Test with 5 bins (higher than default)
    est = KBinsDiscretizer(n_bins=5, strategy='kmeans', encode='ordinal')
    Xt = est.fit_transform(X)
    
    # Check that the transformation doesn't raise an error
    assert Xt is not None
    
    # Check that the bin edges are monotonically increasing
    for edges in est.bin_edges_:
        assert np.all(np.diff(edges) > 0)
    
    # Check that the transformed values are within the expected range
    assert np.all(Xt >= 0)
    assert np.all(Xt < 5)
    
    print("All tests passed successfully.")

if __name__ == "__main__":
    test_kbins_discretizer_kmeans_strategy()
