import sys
import sklearn
from sklearn.linear_model import LogisticRegressionCV
import numpy as np

np.random.seed(29)
X = np.random.normal(size=(1000, 3))
beta = np.random.normal(size=3)
intercept = np.random.normal(size=None)
y = np.sign(intercept + X @ beta)

LogisticRegressionCV(
    cv=5,
    solver='saga',  # same error with 'liblinear'
    tol=1e-2,
    refit=False).fit(X, y)

print("Script completed successfully, no errors.")
