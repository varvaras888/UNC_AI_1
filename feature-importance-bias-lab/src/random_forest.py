import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .mdi import compare_forest_mdi
from .mdi_oob import calculate_mdi_oob
from .metrics import classification_metrics
from .permutation import calculate_permutation_importance


PROCESSED_DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "processed"


def train_random_forest(X_train, y_train, *, seed=42):
    model = RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=2,
        max_features="sqrt",
        bootstrap=True,
        oob_score=True,
        random_state=seed,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)
    # Cleveland predictions are small and PI calls predict repeatedly.
    model.n_jobs = 1
    return model


def load_experiment_data(experiment_dir):
    X_train = pd.read_csv(experiment_dir / "X_train.csv")
    X_test = pd.read_csv(experiment_dir / "X_test.csv")
    y_train = pd.read_csv(experiment_dir / "y_train.csv").squeeze("columns")
    y_test = pd.read_csv(experiment_dir / "y_test.csv").squeeze("columns")
    if not X_train.columns.equals(X_test.columns):
        raise ValueError(f"{experiment_dir.name}: train and test feature columns differ")
    for features, target in ((X_train, y_train), (X_test, y_test)):
        if not isinstance(target, pd.Series) or len(features) != len(target):
            raise ValueError(f"{experiment_dir.name}: expected one target per feature row")
        if set(target) != {0, 1}:
            raise ValueError(f"{experiment_dir.name}: target must contain both binary classes")
    return X_train, y_train, X_test, y_test


def run_e00(data_dir=PROCESSED_DATA_DIR):
    X_train, y_train, X_test, y_test = load_experiment_data(data_dir / "experiments" / "E00")
    model = train_random_forest(X_train, y_train)
    return evaluate_random_forest(model, X_test, y_test)


def evaluate_random_forest(model, X_test, y_test):
    predictions = model.predict(X_test)
    positive_class_index = model.classes_.tolist().index(1)
    probabilities = model.predict_proba(X_test)[:, positive_class_index]
    scores = classification_metrics(y_test, predictions, probabilities)
    scores["OOB Accuracy"] = model.oob_score_
    scores["Baseline Accuracy (all zeros)"] = (y_test == 0).mean()
    return scores


def run_e00_importance(data_dir=PROCESSED_DATA_DIR):
    X_train, y_train, X_test, y_test = load_experiment_data(data_dir / "experiments" / "E00")
    model = train_random_forest(X_train, y_train)
    importance = measure_feature_importance(model, X_train, y_train, X_test, y_test)
    return importance.sort_values("mdi", ascending=False)


def measure_feature_importance(model, X_train, y_train, X_test, y_test):
    mdi = compare_forest_mdi(model, model.feature_names_in_)
    permutation = calculate_permutation_importance(model, X_test, y_test, random_state=model.random_state)
    mdi_oob = calculate_mdi_oob(model, X_train, y_train).set_index("feature")
    return mdi.join(permutation).join(mdi_oob)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the E00 Cleveland baseline.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR, help="Prepared data directory.")
    parser.add_argument(
        "--importance", action="store_true", help="Show MDI, MDI-OOB, and permutation importance."
    )
    args = parser.parse_args()
    if args.importance:
        print(run_e00_importance(args.data_dir).to_string(float_format=lambda value: f"{value:.6g}"))
    else:
        print("E00 — Cleveland baseline")
        for metric, score in run_e00(args.data_dir).items():
            print(f"{metric}: {score:.4f}")
