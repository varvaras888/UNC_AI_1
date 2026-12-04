import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

from .random_forest import (
    PROCESSED_DATA_DIR,
    evaluate_random_forest,
    load_experiment_data,
    measure_feature_importance,
    train_random_forest,
)


PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_PATH = PROJECT_DIR / "experiments" / "results.csv"

EXPERIMENTS = ("E00", *(f"E{index:02}" for index in range(1, 10)), "N01", "N02", "N03")


def check_augmented_data(data, baseline, extra_feature):
    for X, y, X_base, y_base in zip(data[::2], data[1::2], baseline[::2], baseline[1::2]):
        if set(X.columns) != {*X_base.columns, extra_feature} or extra_feature in X_base:
            raise ValueError(f"Expected exactly one additional feature: {extra_feature}")
        pd.testing.assert_frame_equal(X.loc[:, X_base.columns], X_base)
        pd.testing.assert_series_equal(y, y_base)


def evaluate_experiment(experiment_id, metadata, X_train, y_train, X_test, y_test):
    model = train_random_forest(X_train, y_train)
    scores = evaluate_random_forest(model, X_test, y_test)
    importance = measure_feature_importance(model, X_train, y_train, X_test, y_test).reset_index()
    return importance.assign(experiment_id=experiment_id, **metadata, **scores)


def add_rank_comparisons(table):
    """Compare the original features with E00 using average ranks for ties."""
    result = table.copy()
    baseline = result.loc[result["experiment_id"].eq("E00")].set_index("feature")
    original = result["feature"].isin(baseline.index)
    original_rows = result.loc[original]

    for method, score in (("mdi", "mdi"), ("pi", "pi_mean"), ("mdi_oob", "mdi_oob")):
        result[f"{method}_rank"] = result.groupby("experiment_id")[score].rank(ascending=False)
        original_ranks = original_rows.groupby("experiment_id")[score].rank(ascending=False)
        baseline_ranks = original_rows["feature"].map(baseline[score].rank(ascending=False))
        shifts = original_ranks - baseline_ranks
        result[f"{method}_original_rank"] = original_ranks
        result[f"{method}_rank_shift"] = shifts
        result[f"{method}_importance_shift"] = original_rows[score] - original_rows["feature"].map(
            baseline[score]
        )
        result[f"{method}_mean_absolute_rank_shift"] = result["experiment_id"].map(
            shifts.abs().groupby(original_rows["experiment_id"]).mean()
        )
        # Spearman is the Pearson correlation of the two average-rank series.
        spearman = {
            experiment_id: original_ranks.loc[rows.index].corr(baseline_ranks.loc[rows.index])
            for experiment_id, rows in original_rows.groupby("experiment_id")
        }
        result[f"{method}_spearman"] = result["experiment_id"].map(spearman)
    return result


def run_experiments(data_dir=PROCESSED_DATA_DIR):
    experiments_dir = data_dir / "experiments"
    baseline = load_experiment_data(experiments_dir / "E00")
    metadata = json.loads((data_dir / "preparation_metadata.json").read_text(encoding="utf-8"))
    parameters_by_id = {
        row["experiment"]: row
        for row in metadata["experiments"] + metadata["noise_experiments"]
    }
    results = []
    for experiment_id in EXPERIMENTS:
        experiment_dir = experiments_dir / experiment_id
        parameters = {"dataset": metadata["dataset"], "configuration": "baseline"}
        data = baseline
        if experiment_id != "E00":
            experiment = json.loads((experiment_dir / "metadata.json").read_text(encoding="utf-8"))
            extra_feature = experiment["synthetic_feature_name"]
            data = load_experiment_data(experiment_dir)
            check_augmented_data(data, baseline, extra_feature)
            summary = parameters_by_id[experiment_id]
            parameters.update(
                configuration=extra_feature,
                requested_cardinality=summary["requested_cardinality"],
                train_cardinality=summary["train_achieved_cardinality"],
                test_cardinality=summary["test_achieved_cardinality"],
                requested_correlation=summary.get("target_correlation"),
                train_correlation_with_age=summary.get("train_achieved_correlation", summary.get("train_correlation_with_age")),
                test_correlation_with_age=summary.get("test_achieved_correlation", summary.get("test_correlation_with_age")),
            )
        results.append(evaluate_experiment(experiment_id, parameters, *data))
        print(f"{experiment_id} complete", flush=True)

    columns = ["experiment_id", "configuration", "feature"]
    table = pd.concat(results, ignore_index=True)
    ordered = table.loc[:, columns + table.columns.difference(columns, sort=False).tolist()]
    return add_rank_comparisons(ordered)


def write_results(table):
    with NamedTemporaryFile(dir=RESULTS_PATH.parent, delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        table.to_csv(temporary_path, index=False)
        temporary_path.replace(RESULTS_PATH)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Wrote {len(table)} rows to {RESULTS_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the prepared Cleveland experiments.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR, help="Prepared data directory.")
    args = parser.parse_args()
    write_results(run_experiments(args.data_dir))
