import numpy as np
import pandas as pd


def calculate_tree_mdi(tree_model):
    """Return normalized impurity decreases in training feature order."""
    tree = tree_model.tree_
    importances = np.zeros(tree.n_features)
    weights = tree.weighted_n_node_samples
    for node in range(tree.node_count):
        left = tree.children_left[node]
        right = tree.children_right[node]
        if left == right:
            continue
        decrease = (
            weights[node] * tree.impurity[node]
            - weights[left] * tree.impurity[left]
            - weights[right] * tree.impurity[right]
        )
        importances[tree.feature[node]] += decrease

    total = importances.sum()
    if total > 0:
        importances /= total
    return importances


def calculate_forest_mdi(model):
    """Average normalized MDI across trees with splits."""
    tree_importances = [
        calculate_tree_mdi(tree)
        for tree in model.estimators_
        if tree.tree_.node_count > 1
    ]
    importances = np.zeros(model.n_features_in_)
    if tree_importances:
        importances = np.mean(tree_importances, axis=0)
        total = importances.sum()
        if total > 0:
            importances /= total
    return importances


def compare_forest_mdi(model, feature_names):
    manual = calculate_forest_mdi(model)
    sklearn = model.feature_importances_
    np.testing.assert_allclose(manual, sklearn, rtol=1e-10, atol=1e-12)
    return pd.DataFrame(
        {"mdi": manual, "mdi_sklearn": sklearn, "mdi_abs_diff": abs(manual - sklearn)},
        index=pd.Index(feature_names, name="feature"),
    )
