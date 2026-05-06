from sklearn.datasets import make_multilabel_classification
from sklearn.multioutput import MultiOutputClassifier
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import cross_val_predict

X, Y = make_multilabel_classification()

mo_lda = MultiOutputClassifier(LinearDiscriminantAnalysis())
pred = cross_val_predict(mo_lda, X, Y, cv=5)  # Works fine
print("First cross_val_predict completed successfully.")

try:
    pred_proba = cross_val_predict(mo_lda, X, Y, cv=5, method='predict_proba')  # Should return error
    print("Second cross_val_predict completed successfully, which is unexpected.")
except AttributeError as e:
    print(f"AttributeError occurred as expected: {str(e)}")

print("Script completed.")
