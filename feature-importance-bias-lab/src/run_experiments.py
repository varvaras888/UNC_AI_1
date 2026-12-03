from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .random_forest import (
    evaluate_random_forest,
    load_e00_data,
    measure_feature_importance,
    train_random_forest,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
SYNTHETIC_DIR = PROJECT_DIR / "data" / "synthetic"
RESULTS_PATH = PROJECT_DIR / "experiments" / "results.csv"

# E03, E06, and E09 are pending updated high-correlation datasets.
EXPERIMENTS = {
    "E01": "low_k2_r0.1",
    "E02": "low_k2_r0.5",
    "E04": "medium_k10_r0.1",
    "E05": "medium_k10_r0.5",
    "E07": "high_k50_r0.1",
    "E08": "high_k50_r0.5",
}


def load_synthetic_split(configuration, split, X_base, y_base):
    path = SYNTHETIC_DIR / f"{configuration}_{split}.csv"
    data = pd.read_csv(path)
    pd.testing.assert_frame_equal(data.loc[:, X_base.columns], X_base)
    pd.testing.assert_series_equal(data[y_base.name], y_base)
    return data.loc[:, [*X_base.columns, "synthetic_feature"]]


def evaluate_experiment(experiment_id, metadata, X_train, y_train, X_test, y_test):
    model = train_random_forest(X_train, y_train)
    scores = evaluate_random_forest(model, X_test, y_test)
    importance = measure_feature_importance(model, X_test, y_test).reset_index()
    return importance.assign(experiment_id=experiment_id, **metadata, **scores)


def run_experiments():
    X_train, y_train, X_test, y_test = load_e00_data()
    metadata = pd.read_csv(SYNTHETIC_DIR / "metadata.csv").set_index("configuration", drop=False)
    if not metadata.index.is_unique:
        raise ValueError("Synthetic configurations must be unique in metadata.csv")
    baseline = dict.fromkeys(metadata.columns)
    baseline.update(configuration="baseline", target_feature=y_train.name)
    results = [evaluate_experiment("E00", baseline, X_train, y_train, X_test, y_test)]
    print("E00 complete", flush=True)

    for experiment_id, configuration in EXPERIMENTS.items():
        synth_train = load_synthetic_split(configuration, "train", X_train, y_train)
        synth_test = load_synthetic_split(configuration, "test", X_test, y_test)
        parameters = metadata.loc[configuration].to_dict()
        results.append(
            evaluate_experiment(experiment_id, parameters, synth_train, y_train, synth_test, y_test)
        )
        print(f"{experiment_id} complete", flush=True)

    columns = ["experiment_id", "configuration", "feature"]
    table = pd.concat(results, ignore_index=True)
    return table.loc[:, columns + table.columns.difference(columns, sort=False).tolist()]


if __name__ == "__main__":
    table = run_experiments()
    with NamedTemporaryFile(dir=RESULTS_PATH.parent, delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        table.to_csv(temporary_path, index=False)
        temporary_path.replace(RESULTS_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Wrote {len(table)} rows to {RESULTS_PATH}")
