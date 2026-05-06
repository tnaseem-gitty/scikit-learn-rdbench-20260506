import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer

# Create a small dataset with missing values
X = np.array([
    [1, 2, np.nan],
    [4, np.nan, 6],
    [7, 8, 9]
])

# Define the fill value
fill_value = -1

# Create an IterativeImputer with initial_strategy="constant" and the custom fill_value
imputer = IterativeImputer(initial_strategy="constant", fill_value=fill_value, max_iter=1, random_state=0)

# Fit and transform the dataset
X_imputed = imputer.fit_transform(X)

# Check if the missing values are correctly filled with the specified fill_value
print("Imputed dataset:")
print(X_imputed)

# Expected output:
# [[ 1.  2. -1.]
#  [ 4. -1.  6.]
#  [ 7.  8.  9.]]
