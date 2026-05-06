from sklearn.ensemble import IsolationForest
import pandas as pd
import warnings

X = pd.DataFrame({"a": [-1.1, 0.3, 0.5, 100]})

with warnings.catch_warnings(record=True) as w:
    warnings.simplefilter("always")
    clf = IsolationForest(random_state=0, contamination=0.05).fit(X)
    if len(w) > 0:
        print(f"Warning raised: {w[-1].message}")
    else:
        print("No warning raised")

print("Script completed successfully.")
