import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from prepare_heart_disease import (  # noqa: E402
    apply_imputer,
    fit_train_imputer,
    load_raw_data,
    make_correlated_feature,
    make_noise_feature,
    split_indices,
)


class TestHeartDiseasePreparation(unittest.TestCase):
    def test_load_cleveland_schema_and_size(self):
        frame = load_raw_data(PROJECT_ROOT / "data" / "raw" / "processed.cleveland.data")
        self.assertEqual(frame.shape, (303, 14))
        self.assertTrue(frame["num"].isin([0, 1, 2, 3, 4]).all())

    def test_split_is_reproducible_and_stratified(self):
        y = pd.Series([0] * 164 + [1] * 139)
        train_a, test_a = split_indices(y)
        train_b, test_b = split_indices(y)
        np.testing.assert_array_equal(train_a, train_b)
        np.testing.assert_array_equal(test_a, test_b)
        self.assertEqual(len(test_a), 61)
        self.assertEqual(set(y.iloc[train_a].unique()), {0, 1})
        self.assertEqual(set(y.iloc[test_a].unique()), {0, 1})

    def test_imputer_uses_training_values_and_removes_missing(self):
        train = pd.DataFrame({
            "age": [40.0, np.nan, 60.0], "sex": [1.0, 0.0, np.nan],
            "cp": [1.0, 2.0, 2.0], "trestbps": [120.0, 130.0, 140.0],
            "chol": [200.0, 210.0, 220.0], "fbs": [0.0, 0.0, 1.0],
            "restecg": [0.0, 1.0, 0.0], "thalach": [150.0, 160.0, 170.0],
            "exang": [0.0, 1.0, 0.0], "oldpeak": [0.0, 1.0, 2.0],
            "slope": [1.0, 2.0, 2.0], "ca": [0.0, np.nan, 1.0],
            "thal": [3.0, 3.0, np.nan],
        })
        values = fit_train_imputer(train)
        result = apply_imputer(train, values)
        self.assertFalse(result.isna().any().any())
        self.assertEqual(values["age"], 50.0)
        self.assertEqual(values["sex"], 0.0)

    def test_correlated_feature_is_reproducible_and_categorical(self):
        age = pd.Series(np.random.default_rng(12).normal(52, 9, 303))
        a, info_a = make_correlated_feature(age, 10, 0.5, 42)
        b, info_b = make_correlated_feature(age, 10, 0.5, 42)
        self.assertTrue(a.equals(b))
        self.assertEqual(a.nunique(), 10)
        self.assertEqual(info_a, info_b)
        self.assertTrue(np.isfinite(info_a["achieved_correlation"]))

    def test_noise_feature_has_requested_cardinality_and_is_reproducible(self):
        a = make_noise_feature(303, 50, 42)
        b = make_noise_feature(303, 50, 42)
        self.assertTrue(a.equals(b))
        self.assertEqual(a.nunique(), 50)


if __name__ == "__main__":
    unittest.main()
