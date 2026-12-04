import pandas as pd
from sklearn.inspection import permutation_importance


def calculate_permutation_importance(model, X_test, y_test, *, n_repeats=30, random_state=42):
    """Measure the decrease in held-out ROC-AUC after shuffling each feature."""
    result = permutation_importance(
        model,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=n_repeats,
        random_state=random_state,
    )
    return pd.DataFrame(
        {"pi_mean": result.importances_mean, "pi_std": result.importances_std},
        index=pd.Index(X_test.columns, name="feature"),
    )
