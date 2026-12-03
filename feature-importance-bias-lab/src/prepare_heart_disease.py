"""Prepare the UCI Cleveland Heart Disease dataset for Feature Importance Bias Lab.

Run from the project root:
    python src/prepare_heart_disease.py

All imputers are fitted on the training partition only. Synthetic features are
created deterministically from age (or independent random noise) before applying
the same stratified split to every experiment.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
TEST_SIZE = 0.20
EXPECTED_ROWS = 303
COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]
TARGET = "num"
CATEGORICAL_COLUMNS = ["sex", "cp", "fbs", "restecg", "exang", "slope", "ca", "thal"]
CONTINUOUS_COLUMNS = ["age", "trestbps", "chol", "thalach", "oldpeak"]
CARDINALITIES = (2, 10, 50)
CORRELATIONS = (0.1, 0.5, 0.8)


def load_raw_data(path: Path) -> pd.DataFrame:
    """Load the 14-column processed Cleveland file and validate its schema."""
    if not path.exists():
        raise FileNotFoundError(f"Не найден исходный файл: {path}")
    frame = pd.read_csv(
        path,
        header=None,
        names=COLUMNS,
        na_values="?",
        skipinitialspace=True,
        comment="%",
    )
    frame = frame.dropna(how="all").copy()
    for column in COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if len(frame) != EXPECTED_ROWS:
        raise ValueError(f"Ожидалось {EXPECTED_ROWS} строк Cleveland, получено {len(frame)}")
    if frame[TARGET].isna().any():
        raise ValueError("В целевой переменной num обнаружены пропуски")
    observed_targets = set(frame[TARGET].astype(int).unique())
    if not observed_targets.issubset({0, 1, 2, 3, 4}):
        raise ValueError(f"Неожиданные значения целевой переменной: {sorted(observed_targets)}")
    return frame.reset_index(drop=True)


def split_indices(y: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    indices = np.arange(len(y))
    train_idx, test_idx = train_test_split(
        indices,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )
    return np.asarray(train_idx), np.asarray(test_idx)


def fit_train_imputer(X_train: pd.DataFrame) -> dict[str, float]:
    """Learn numeric medians and categorical modes from training data only."""
    fill_values: dict[str, float] = {}
    for column in CONTINUOUS_COLUMNS:
        value = X_train[column].median()
        fill_values[column] = float(value if pd.notna(value) else 0.0)
    for column in CATEGORICAL_COLUMNS:
        modes = X_train[column].mode(dropna=True)
        fill_values[column] = float(modes.iloc[0] if not modes.empty else 0.0)
    return fill_values


def apply_imputer(X: pd.DataFrame, fill_values: dict[str, float]) -> pd.DataFrame:
    result = X.copy()
    for column, value in fill_values.items():
        result[column] = result[column].fillna(value)
    if result.isna().any().any():
        missing = result.columns[result.isna().any()].tolist()
        raise ValueError(f"После импутации остались пропуски: {missing}")
    return result.astype(float)


def _quantile_categories(values: np.ndarray, cardinality: int) -> np.ndarray:
    """Create balanced integer categories while preserving latent ordering."""
    order = pd.Series(values).rank(method="first").to_numpy(dtype=float) - 1.0
    categories = np.floor(order * cardinality / len(values)).astype(int)
    return np.clip(categories, 0, cardinality - 1)


def make_correlated_feature(
    age: pd.Series,
    cardinality: int,
    target_correlation: float,
    seed: int,
) -> tuple[pd.Series, dict[str, float]]:
    """Find the closest achievable Pearson correlation for an ordinal feature.

    A fixed Gaussian noise vector and a 1001-point search make the result
    reproducible. For low cardinality, the requested correlation may be
    mathematically unattainable; metadata records the achieved value/error.
    """
    if cardinality < 2:
        raise ValueError("cardinality must be >= 2")
    if not 0 <= target_correlation < 1:
        raise ValueError("target_correlation must be in [0, 1)")
    age_values = age.to_numpy(dtype=float)
    age_std = age_values.std()
    if age_std == 0:
        raise ValueError("age has no variance")
    age_z = (age_values - age_values.mean()) / age_std
    noise = np.random.default_rng(seed).normal(size=len(age_values))

    best_feature: np.ndarray | None = None
    best_alpha = 0.0
    best_corr = float("nan")
    best_error = float("inf")
    for alpha in np.linspace(0.0, 1.0, 1001):
        latent = alpha * age_z + np.sqrt(max(0.0, 1.0 - alpha**2)) * noise
        feature = _quantile_categories(latent, cardinality)
        corr = float(np.corrcoef(age_values, feature)[0, 1])
        error = abs(corr - target_correlation)
        if error < best_error:
            best_feature, best_alpha, best_corr, best_error = feature, float(alpha), corr, error
    assert best_feature is not None
    info = {
        "target_correlation": float(target_correlation),
        "achieved_correlation": best_corr,
        "absolute_error": best_error,
        "latent_alpha": best_alpha,
        "requested_cardinality": int(cardinality),
        "achieved_cardinality": int(np.unique(best_feature).size),
    }
    return pd.Series(best_feature, index=age.index, dtype="int64"), info


def make_noise_feature(length: int, cardinality: int, seed: int) -> pd.Series:
    """Return a shuffled, approximately balanced independent noise category."""
    if cardinality < 2 or length < cardinality:
        raise ValueError("length must be >= cardinality >= 2")
    rng = np.random.default_rng(seed)
    values = np.resize(np.arange(cardinality, dtype="int64"), length)
    rng.shuffle(values)
    return pd.Series(values, dtype="int64")


def save_experiment(
    output_dir: Path,
    experiment_id: str,
    X: pd.DataFrame,
    y: pd.Series,
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    metadata: dict[str, Any],
) -> None:
    folder = output_dir / "experiments" / experiment_id
    folder.mkdir(parents=True, exist_ok=True)
    X.iloc[train_idx].reset_index(drop=True).to_csv(folder / "X_train.csv", index=False)
    X.iloc[test_idx].reset_index(drop=True).to_csv(folder / "X_test.csv", index=False)
    y.iloc[train_idx].reset_index(drop=True).to_frame(TARGET).to_csv(folder / "y_train.csv", index=False)
    y.iloc[test_idx].reset_index(drop=True).to_frame(TARGET).to_csv(folder / "y_test.csv", index=False)
    (folder / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    raw_path = project_root / "data" / "raw" / "processed.cleveland.data"
    output_dir = project_root / "data" / "processed"
    output_dir.mkdir(parents=True, exist_ok=True)

    raw = load_raw_data(raw_path)
    X_raw = raw.drop(columns=[TARGET]).copy()
    # Binary target: 0 = no diagnosed heart disease; 1 = num in {1,2,3,4}.
    y = (raw[TARGET].astype(int) > 0).astype("int64").rename(TARGET)
    train_idx, test_idx = split_indices(y)

    X_train_raw = X_raw.iloc[train_idx]
    fill_values = fit_train_imputer(X_train_raw)
    X_imputed = apply_imputer(X_raw, fill_values)

    split_folder = output_dir / "splits"
    split_folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"record_id": train_idx, "split": "train"}).to_csv(
        split_folder / "record_ids.csv", index=False
    )
    pd.DataFrame({"record_id": test_idx, "split": "test"}).to_csv(
        split_folder / "record_ids_test.csv", index=False
    )

    base_metadata: dict[str, Any] = {
        "dataset": "UCI Heart Disease - processed Cleveland",
        "source_file": "data/raw/processed.cleveland.data",
        "n_rows": int(len(raw)),
        "n_original_features": int(X_raw.shape[1]),
        "target_definition": "num > 0 -> 1 (disease); num == 0 -> 0 (no disease)",
        "target_original_values": [0, 1, 2, 3, 4],
        "test_size": TEST_SIZE,
        "random_state": SEED,
        "stratified": True,
        "train_rows": int(len(train_idx)),
        "test_rows": int(len(test_idx)),
        "class_distribution_full": {str(k): int(v) for k, v in y.value_counts().sort_index().items()},
        "class_distribution_train": {str(k): int(v) for k, v in y.iloc[train_idx].value_counts().sort_index().items()},
        "class_distribution_test": {str(k): int(v) for k, v in y.iloc[test_idx].value_counts().sort_index().items()},
        "missing_values_before_imputation": {k: int(v) for k, v in X_raw.isna().sum().items() if v > 0},
        "imputation_fit_partition": "train only",
        "imputation_values": fill_values,
        "categorical_imputation": "training mode",
        "continuous_imputation": "training median",
    }

    save_experiment(
        output_dir, "E00", X_imputed, y, train_idx, test_idx,
        {**base_metadata, "experiment": "baseline: original features only"},
    )

    experiment_summary: list[dict[str, Any]] = []
    for card_idx, cardinality in enumerate(CARDINALITIES):
        for corr_idx, target_corr in enumerate(CORRELATIONS):
            experiment_id = f"E{card_idx * len(CORRELATIONS) + corr_idx + 1:02d}"
            feature, corr_info = make_correlated_feature(
                raw["age"], cardinality, target_corr,
                SEED + cardinality * 100 + int(target_corr * 1000),
            )
            X_exp = X_imputed.copy()
            X_exp[f"synthetic_age_corr_c{cardinality}_r{target_corr:.1f}"] = feature.to_numpy()
            metadata = {
                **base_metadata,
                "experiment": experiment_id,
                "synthetic_feature": "ordinal feature generated from age",
                "synthetic_feature_name": f"synthetic_age_corr_c{cardinality}_r{target_corr:.1f}",
                "synthetic_feature_correlation": corr_info,
            }
            save_experiment(output_dir, experiment_id, X_exp, y, train_idx, test_idx, metadata)
            experiment_summary.append({"experiment": experiment_id, "cardinality": cardinality, **corr_info})

    noise_summary: list[dict[str, Any]] = []
    for index, cardinality in enumerate(CARDINALITIES, start=1):
        experiment_id = f"N{index:02d}"
        noise = make_noise_feature(len(raw), cardinality, SEED + 9000 + cardinality)
        X_exp = X_imputed.copy()
        X_exp[f"independent_noise_c{cardinality}"] = noise.to_numpy()
        noise_corr = float(np.corrcoef(raw["age"].to_numpy(dtype=float), noise.to_numpy(dtype=float))[0, 1])
        metadata = {
            **base_metadata,
            "experiment": experiment_id,
            "synthetic_feature": "independent categorical noise",
            "synthetic_feature_name": f"independent_noise_c{cardinality}",
            "requested_cardinality": cardinality,
            "achieved_cardinality": int(noise.nunique()),
            "observed_pearson_correlation_with_age": noise_corr,
            "random_state": SEED + 9000 + cardinality,
        }
        save_experiment(output_dir, experiment_id, X_exp, y, train_idx, test_idx, metadata)
        noise_summary.append({"experiment": experiment_id, "cardinality": cardinality, "correlation_with_age": noise_corr})

    summary = {
        **base_metadata,
        "experiments": experiment_summary,
        "noise_experiments": noise_summary,
        "note": "For low-cardinality features, some requested Pearson correlations may be unattainable; use achieved_correlation and absolute_error.",
    }
    (output_dir / "preparation_metadata.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    pd.DataFrame(experiment_summary).to_csv(output_dir / "synthetic_experiments_summary.csv", index=False)
    pd.DataFrame(noise_summary).to_csv(output_dir / "noise_experiments_summary.csv", index=False)

    print("Heart Disease preparation completed.")
    print(f"Rows: {len(raw)} | train: {len(train_idx)} | test: {len(test_idx)}")
    print(f"Missing values before imputation: {base_metadata['missing_values_before_imputation']}")
    print(f"Experiments: E00, E01-E09, N01-N03")
    print(f"Output: {output_dir.relative_to(project_root)}")
    print("Achieved correlations:")
    for item in experiment_summary:
        print(
            f"  {item['experiment']}: cardinality={item['cardinality']}, "
            f"target={item['target_correlation']:.1f}, "
            f"achieved={item['achieved_correlation']:.3f}, "
            f"error={item['absolute_error']:.3f}"
        )


if __name__ == "__main__":
    main()
