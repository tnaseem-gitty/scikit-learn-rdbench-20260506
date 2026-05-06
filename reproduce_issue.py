import numpy as np
from sklearn import linear_model as lm

print("Script started.")

# test database (reduced size)
n = 50
x = np.random.randn(n, 10)
y = np.random.randint(0, 2, size=n)  # Binary labels (0 or 1)

def test_ridge_classifier_cv(cv, store_cv_values):
    try:
        rr = lm.RidgeClassifierCV(alphas=[0.1, 1.0, 10.0], normalize=True, 
                                  store_cv_values=store_cv_values, cv=cv).fit(x, y)
        print(f"RidgeClassifierCV fitted successfully with cv={cv} and store_cv_values={store_cv_values}")
        
        if hasattr(rr, 'cv_values_'):
            print(f"cv_values_ attribute is present. Shape: {rr.cv_values_.shape}")
        else:
            print("cv_values_ attribute is not present.")
    except Exception as e:
        print(f"An error occurred: {str(e)}")

print("Testing with cv=None and store_cv_values=True:")
test_ridge_classifier_cv(cv=None, store_cv_values=True)

print("\nTesting with cv=5 and store_cv_values=False:")
test_ridge_classifier_cv(cv=5, store_cv_values=False)

print("Script completed.")
