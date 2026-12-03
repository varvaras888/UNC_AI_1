import argparse
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .mdi import compare_forest_mdi
from .metrics import classification_metrics
from .permutation import calculate_permutation_importance


def train_random_forest(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=100,
        criterion="gini",
        max_depth=10,
        min_samples_split=2,
        min_samples_leaf=2,
        max_features="sqrt",
        bootstrap=True,
        oob_score=True,
        random_state=42,
        n_jobs=-1,
    )
    return model.fit(X_train, y_train)


def load_e00_data():
    data_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    train = pd.read_csv(data_dir / "framingham_train.csv")
    test = pd.read_csv(data_dir / "framingham_test.csv")
    target = "TenYearCHD"
    X_train = train.drop(columns=target)
    X_test = test.loc[:, X_train.columns]
    return X_train, train[target], X_test, test[target]


def run_e00():
    X_train, y_train, X_test, y_test = load_e00_data()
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


def run_e00_importance():
    X_train, y_train, X_test, y_test = load_e00_data()
    model = train_random_forest(X_train, y_train)
    return measure_feature_importance(model, X_test, y_test).sort_values("mdi", ascending=False)


def measure_feature_importance(model, X_test, y_test):
    mdi = compare_forest_mdi(model, model.feature_names_in_)
    permutation = calculate_permutation_importance(model, X_test, y_test)
    return mdi.join(permutation)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the E00 Framingham baseline.")
    parser.add_argument("--importance", action="store_true", help="Show MDI and permutation importance.")
    args = parser.parse_args()
    if args.importance:
        print(run_e00_importance().to_string(float_format=lambda value: f"{value:.6g}"))
    else:
        print("E00 — Framingham baseline")
        for metric, score in run_e00().items():
            print(f"{metric}: {score:.4f}")
