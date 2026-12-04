import unittest

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from src.mdi_oob import calculate_mdi_oob
from src.random_forest import PROCESSED_DATA_DIR, load_experiment_data, train_random_forest


class TestMdiOob(unittest.TestCase):
    def test_hand_calculated_negative_score_and_unused_feature(self):
        X = pd.DataFrame({"split": [0, 0, 1, 1], "constant": [0, 0, 0, 0]})
        y = np.array([0, 1, 1, 0])
        model = RandomForestClassifier(
            n_estimators=1, max_features=None, random_state=1
        ).fit(X, y)

        # In-bag rows 0 and 2 give root proportions (3/4, 1/4).
        # OOB rows 1 and 3 have true-class changes -1/4 and -3/4.
        bootstrap = model.estimators_samples_[0]
        np.testing.assert_array_equal(bootstrap, [0, 0, 0, 2])
        oob = np.setdiff1d(np.arange(len(X)), bootstrap)
        np.testing.assert_array_equal(oob, [1, 3])
        self.assertEqual(model.estimators_[0].tree_.n_node_samples[0], 2)
        self.assertEqual(model.estimators_[0].tree_.weighted_n_node_samples[0], 4)
        result = calculate_mdi_oob(model, X, y)
        self.assertEqual(result["feature"].tolist(), ["split", "constant"])
        np.testing.assert_allclose(result["mdi_oob"], [-0.5, 0.0])
        np.testing.assert_allclose(model.feature_importances_, [1.0, 0.0])

    def test_no_oob_error_and_skip_empty_trees(self):
        X = np.array([[0], [1]])
        y = np.array([0, 1])
        model = RandomForestClassifier(n_estimators=1, random_state=0).fit(X, y)
        self.assertEqual(len(np.unique(model.estimators_samples_[0])), 2)
        with self.assertRaisesRegex(ValueError, "No trees have out-of-bag"):
            calculate_mdi_oob(model, X, y)

        model = RandomForestClassifier(n_estimators=8, random_state=0).fit(X, y)
        with_oob = [len(np.unique(indices)) == 1 for indices in model.estimators_samples_]
        self.assertTrue(any(with_oob))
        self.assertFalse(all(with_oob))
        np.testing.assert_allclose(calculate_mdi_oob(model, X, y)["mdi_oob"], [0.0])

    def test_cleveland_matches_direct_equation_and_repeats_with_fixed_seed(self):
        X, y, _, _ = load_experiment_data(PROCESSED_DATA_DIR / "experiments" / "E00")
        model = train_random_forest(X, y)
        result = calculate_mdi_oob(model, X, y)
        actual = result["mdi_oob"].to_numpy()
        self.assertEqual(result["feature"].tolist(), X.columns.tolist())
        self.assertTrue(np.any(actual < 0))
        self.assertFalse(np.allclose(actual, model.feature_importances_))

        # Direct per-observation reference for Eq. (14), using the true
        # class component of each one-hot dot product.
        values = X.to_numpy(dtype=np.float32)
        labels = y.to_numpy()
        scores = []
        for estimator, bootstrap in zip(model.estimators_, model.estimators_samples_):
            tree = estimator.tree_
            self.assertEqual(tree.n_node_samples[0], len(np.unique(bootstrap)))
            self.assertEqual(tree.weighted_n_node_samples[0], len(bootstrap))
            oob = np.setdiff1d(np.arange(len(X)), bootstrap)
            self.assertEqual(len(np.intersect1d(oob, bootstrap)), 0)
            if not oob.size:
                continue
            means = tree.value[:, 0, :]
            means = means / means.sum(axis=1, keepdims=True)
            score = np.zeros(X.shape[1])
            for index in oob:
                label = labels[index]
                node = 0
                while tree.children_left[node] != tree.children_right[node]:
                    feature = tree.feature[node]
                    if values[index, feature] <= tree.threshold[node]:
                        child = tree.children_left[node]
                    else:
                        child = tree.children_right[node]
                    score[feature] += means[child, label] - means[node, label]
                    node = child
            scores.append(score / oob.size)

        np.testing.assert_allclose(actual, np.mean(scores, axis=0), atol=1e-12)
        repeated = calculate_mdi_oob(train_random_forest(X, y), X, y)
        pd.testing.assert_frame_equal(result, repeated)
