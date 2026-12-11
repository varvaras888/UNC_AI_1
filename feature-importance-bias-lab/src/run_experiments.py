import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd

from .prepare_heart_disease import (
    CARDINALITIES, _apply_quantile_boundaries, _fit_quantile_boundaries,
)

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


def evaluate_experiment(experiment_id, metadata, X_train, y_train, X_test, y_test, *, seed=42):
    model = train_random_forest(X_train, y_train, seed=seed)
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


def run_experiments(data_dir=PROCESSED_DATA_DIR, *, seed=42, nonlinear=False):
    experiments_dir = data_dir / "experiments"
    baseline = load_experiment_data(experiments_dir / "E00")
    metadata = json.loads((data_dir / "preparation_metadata.json").read_text(encoding="utf-8"))
    parameters_by_id = {
        row["experiment"]: row
        for row in metadata["experiments"] + metadata["noise_experiments"]
    }
    results = []
    for experiment_id in EXPERIMENTS:
        dependency = "baseline" if experiment_id == "E00" else (
            "independent" if experiment_id.startswith("N") else "linear"
        )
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
        results.append(evaluate_experiment(
            experiment_id, {**parameters, "dependency_type": dependency}, *data, seed=seed
        ))
        print(f"{experiment_id} complete", flush=True)

    if nonlinear:
        for index, cardinality in enumerate(CARDINALITIES, 1):
            experiment_id = f"U{index:02}"
            parameters, data = nonlinear_experiment(baseline, cardinality, seed)
            results.append(evaluate_experiment(
                experiment_id, {"dataset": metadata["dataset"], **parameters}, *data, seed=seed
            ))
            print(f"{experiment_id} complete", flush=True)

    columns = ["experiment_id", "configuration", "feature"]
    table = pd.concat(results, ignore_index=True)
    ordered = table.loc[:, columns + table.columns.difference(columns, sort=False).tolist()]
    return add_rank_comparisons(ordered)


def nonlinear_experiment(baseline, cardinality, seed):
    X_train, y_train, X_test, y_test = baseline
    rng = np.random.default_rng(np.random.SeedSequence([seed, cardinality]))
    center = X_train["age"].median()
    scale = X_train["age"].std()
    train_values = ((X_train["age"] - center) / scale) ** 2 + rng.normal(0, 0.05, len(X_train))
    test_values = ((X_test["age"] - center) / scale) ** 2 + rng.normal(0, 0.05, len(X_test))
    boundaries = _fit_quantile_boundaries(train_values, cardinality)
    name = f"synthetic_age_squared_c{cardinality}"
    train = X_train.assign(**{name: _apply_quantile_boundaries(train_values, boundaries)})
    test = X_test.assign(**{name: _apply_quantile_boundaries(test_values, boundaries)})
    parameters = {
        "configuration": name,
        "dependency_type": "nonlinear",
        "requested_cardinality": cardinality,
        "train_cardinality": train[name].nunique(),
        "test_cardinality": test[name].nunique(),
    }
    for partition, features in (("train", train), ("test", test)):
        age, synthetic = features["age"], features[name]
        varies = age.nunique() > 1 and synthetic.nunique() > 1
        parameters[f"{partition}_correlation_with_age"] = age.corr(synthetic) if varies else np.nan
        parameters[f"{partition}_spearman_with_age"] = (
            age.corr(synthetic, method="spearman") if varies else np.nan
        )
    return parameters, (train, y_train, test, y_test)


def run_repeats(data_dir, seeds, *, nonlinear=False):
    runs = []
    for repeat, seed in enumerate(seeds, 1):
        print(f"Repeat {repeat}, seed {seed}", flush=True)
        run = run_experiments(data_dir, seed=seed, nonlinear=nonlinear)
        runs.append(run.assign(repeat_id=repeat, model_seed=seed))
    return add_repeat_stability(pd.concat(runs, ignore_index=True))


def add_repeat_stability(table):
    result = table.copy()
    groups = table.groupby(["experiment_id", "feature"])
    for method, score in (("mdi", "mdi"), ("pi", "pi_mean"), ("mdi_oob", "mdi_oob")):
        result[f"{method}_score_std_across_repeats"] = groups[score].transform("std")
        result[f"{method}_rank_std_across_repeats"] = groups[f"{method}_rank"].transform("std")
    return result


def scenario_results(table):
    """Keep one row per scenario and seed for plots of model and rank metrics."""
    feature_scores = {"feature", "mdi", "mdi_sklearn", "mdi_abs_diff", "pi_mean", "pi_std", "mdi_oob"}
    columns = [
        column for column in table if column not in feature_scores
        and not column.endswith(("_rank", "_std_across_repeats", "_importance_shift"))
        and (not column.endswith("_rank_shift") or column.endswith("_mean_absolute_rank_shift"))
    ]
    return table.loc[:, columns].drop_duplicates(["repeat_id", "experiment_id"])


def write_results(table, path=RESULTS_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as temporary_file:
        temporary_path = Path(temporary_file.name)
    try:
        table.to_csv(temporary_path, index=False)
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Wrote {len(table)} rows to {path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run the prepared Cleveland experiments.")
    parser.add_argument("--data-dir", type=Path, default=PROCESSED_DATA_DIR, help="Prepared data directory.")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42], help="Distinct model and PI seeds.")
    parser.add_argument("--nonlinear", action="store_true", help="Include three U-shaped age scenarios.")
    parser.add_argument("--output", type=Path, default=RESULTS_PATH, help="Destination CSV.")
    parser.add_argument("--scenario-output", type=Path, help="Optional scenario-level plot data CSV.")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(not 0 <= seed < 2**32 for seed in args.seeds):
        parser.error("--seeds must contain distinct integers in [0, 2**32)")
    if args.scenario_output and args.scenario_output.resolve() == args.output.resolve():
        parser.error("--scenario-output must differ from --output")
    results = run_repeats(args.data_dir, args.seeds, nonlinear=args.nonlinear)
    write_results(results, args.output)
    if args.scenario_output:
        write_results(scenario_results(results), args.scenario_output)
