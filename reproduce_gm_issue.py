from sklearn.mixture import GaussianMixture
from sklearn.utils.testing import assert_array_equal
import numpy as np

np.random.seed(42)  # for reproducibility
X = np.random.randn(1000, 5)

print('Testing without n_init:')
gm = GaussianMixture(n_components=5)
c1 = gm.fit_predict(X)
c2 = gm.predict(X)
assert_array_equal(c1, c2)
print('Test passed without n_init')

print('\nTesting with n_init=5:')
gm = GaussianMixture(n_components=5, n_init=5)
c1 = gm.fit_predict(X)
c2 = gm.predict(X)
assert_array_equal(c1, c2)
print('Test passed with n_init=5')

print("\nScript completed successfully, no errors.")
