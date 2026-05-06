from sklearn.datasets import make_classification
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import LeaveOneGroupOut

import numpy as np

X, y = make_classification()

print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

groups = np.zeros_like(y, dtype=int)
groups[y.size//2:] = 1

print(f"groups shape: {groups.shape}")
print(f"Unique groups: {np.unique(groups)}")

cv = LeaveOneGroupOut()
splits = list(cv.split(X, y, groups=groups))

print(f"Number of splits: {len(splits)}")

clf = KNeighborsClassifier(n_neighbors=5)

seq = SequentialFeatureSelector(clf, n_features_to_select=5, scoring='accuracy', cv=splits)

try:
    seq.fit(X, y)
    print("SequentialFeatureSelector fit completed successfully.")
except Exception as e:
    print(f"Error during SequentialFeatureSelector fit: {str(e)}")

print("Script completed.")
