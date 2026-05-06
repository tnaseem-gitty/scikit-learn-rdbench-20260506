import numpy as np
from sklearn.model_selection import StratifiedKFold

def print_fold_indices(train_idx, test_idx):
    print("Train indices:", train_idx[train_idx < 10], train_idx[train_idx >= 10])
    print("Test indices:", test_idx[test_idx < 10], test_idx[test_idx >= 10])
    print()

RANDOM_SEED = 1

samples_per_class = 10
X = np.linspace(0, samples_per_class*2-1, samples_per_class * 2)
y = np.concatenate((np.ones(samples_per_class), np.zeros(samples_per_class)), axis=0)

print(X, '\n', y, '\n')

print('\nshuffle = False\n')

k_fold = StratifiedKFold(n_splits=5, shuffle=False, random_state=RANDOM_SEED)
for fold_n, (train_idx, test_idx) in enumerate(k_fold.split(X, y)):
    print(f"Fold {fold_n + 1}:")
    print_fold_indices(train_idx, test_idx)

print('\nshuffle = True, Random seed =', RANDOM_SEED, '\n')

k_fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
for fold_n, (train_idx, test_idx) in enumerate(k_fold.split(X, y)):
    print(f"Fold {fold_n + 1}:")
    print_fold_indices(train_idx, test_idx)

RANDOM_SEED += 1
print('\nshuffle = True, Random seed =', RANDOM_SEED, '\n')

k_fold = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
for fold_n, (train_idx, test_idx) in enumerate(k_fold.split(X, y)):
    print(f"Fold {fold_n + 1}:")
    print_fold_indices(train_idx, test_idx)

print("Script completed successfully, no errors.")
