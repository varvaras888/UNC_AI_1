import numpy as np
import pandas as pd
from sklearn.utils.validation import check_array, check_is_fitted


def _tree_mdi_oob(estimator, X_oob, y_oob_one_hot):
    tree = estimator.tree_
    internal_nodes = np.flatnonzero(tree.children_left != tree.children_right)
    parents = np.empty(tree.node_count, dtype=np.intp)
    parents[tree.children_left[internal_nodes]] = internal_nodes
    parents[tree.children_right[internal_nodes]] = internal_nodes

    # Proposition 1 (§3.1): the node mean of a one-hot target is the
    # vector of in-bag class proportions. Normalize for sklearn versions
    # that store counts rather than proportions in tree_.value.
    node_values = tree.value[:, 0, :]
    node_means = node_values / node_values.sum(axis=1, keepdims=True)

    # Each visited non-root node gives one edge of the observation's path.
    # Its change in node mean belongs to the parent's splitting feature.
    path = estimator.decision_path(X_oob)[:, 1:].tocoo()
    children = path.col + 1
    parent_nodes = parents[children]
    features = tree.feature[parent_nodes]
    changes = node_means[children] - node_means[parent_nodes]

    # Eq. (14), §3.2: sum the dot products with the true one-hot OOB
    # classes for each feature, then divide by all OOB observations.
    # Edges sharing an observation and feature sum to f_{T,k}(x_i)^T y_i.
    contributions = np.einsum("ij,ij->i", changes, y_oob_one_hot[path.row])
    totals = np.bincount(features, weights=contributions, minlength=tree.n_features)
    return totals / X_oob.shape[0]


def calculate_mdi_oob(model, X, y):
    """Return signed per-feature MDI-OOB for a fitted binary RandomForestClassifier.

    Pass the same feature matrix and binary labels used for fit, in the
    original row order. Trees without OOB observations are skipped.
    Feature scores are averaged equally across the remaining trees.
    """
    check_is_fitted(model, "estimators_")
    if not model.bootstrap:
        raise ValueError("MDI-OOB requires a forest fitted with bootstrap=True")
    if model.n_outputs_ != 1 or len(model.classes_) != 2:
        raise ValueError("MDI-OOB requires one binary classification target")

    feature_names = getattr(model, "feature_names_in_", np.arange(model.n_features_in_))
    if hasattr(X, "columns") and hasattr(model, "feature_names_in_"):
        if not np.array_equal(X.columns, feature_names):
            raise ValueError("X columns must match the training feature order")
    X = check_array(X, dtype=np.float32, accept_sparse="csr")
    y = np.asarray(y)
    # sklearn uses _n_samples to reconstruct estimators_samples_. Checking
    # it prevents a test set or extra rows from being mistaken for OOB data.
    if X.shape != (model._n_samples, model.n_features_in_) or y.shape != (X.shape[0],):
        raise ValueError("Pass the original training matrix and one label per training row")
    y_one_hot = y[:, None] == model.classes_
    if not y_one_hot.any(axis=1).all():
        raise ValueError("y contains labels outside the two fitted classes")

    importances = np.zeros(model.n_features_in_)
    trees_with_oob = 0
    for estimator, bootstrap_indices in zip(model.estimators_, model.estimators_samples_):
        oob_mask = np.ones(X.shape[0], dtype=bool)
        oob_mask[bootstrap_indices] = False
        oob_indices = np.flatnonzero(oob_mask)
        if oob_indices.size == 0:
            continue
        importances += _tree_mdi_oob(estimator, X[oob_indices], y_one_hot[oob_indices])
        trees_with_oob += 1

    if trees_with_oob == 0:
        raise ValueError("No trees have out-of-bag observations")
    return pd.DataFrame({"feature": feature_names, "mdi_oob": importances / trees_with_oob})
