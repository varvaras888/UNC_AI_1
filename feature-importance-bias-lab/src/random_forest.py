from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from .metrics import classification_metrics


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


def run_e00():
    data_dir = Path(__file__).resolve().parents[1] / "data" / "processed"
    train = pd.read_csv(data_dir / "framingham_train.csv")
    test = pd.read_csv(data_dir / "framingham_test.csv")
    target = "TenYearCHD"
    X_train = train.drop(columns=target)
    X_test = test.loc[:, X_train.columns]
    y_test = test[target]

    model = train_random_forest(X_train, train[target])
    predictions = model.predict(X_test)
    positive_class_index = model.classes_.tolist().index(1)
    probabilities = model.predict_proba(X_test)[:, positive_class_index]
    scores = classification_metrics(y_test, predictions, probabilities)
    scores["OOB Accuracy"] = model.oob_score_
    scores["Baseline Accuracy (all zeros)"] = (y_test == 0).mean()
    return scores


if __name__ == "__main__":
    print("E00 — Framingham baseline")
    for metric, score in run_e00().items():
        print(f"{metric}: {score:.4f}")
