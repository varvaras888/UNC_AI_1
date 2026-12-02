
from pathlib import Path

import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data" / "processed"
OUTPUT_DIR = ROOT_DIR / "data" / "synthetic"

TARGET = "TenYearCHD"
ANCHOR = "age"
SEED = 42

CARDINALITIES = {
    "low": 2,
    "medium": 10,
    "high": 50,
}

CORRELATIONS = [0.1, 0.5, 0.9]


def calculate_correlation(age, feature):
    """Возвращает абсолютную корреляцию Пирсона."""
    if np.std(feature) == 0:
        return 0.0

    value = np.corrcoef(age, feature)[0, 1]

    if not np.isfinite(value):
        return 0.0

    return abs(float(value))


def generate_one_feature(
    age_train,
    age_test,
    cardinality,
    target_correlation,
    seed,
):
    """
    Генерирует категориальный признак, связанный с age.

    Настройка параметров выполняется только на train.
    Для test используются параметры, полученные на train.
    """
    rng_train = np.random.default_rng(seed)
    rng_test = np.random.default_rng(seed + 1)

    mean_age = np.mean(age_train)
    std_age = np.std(age_train)

    if std_age == 0:
        raise ValueError("Признак age не имеет вариации.")

    z_train = (age_train - mean_age) / std_age
    z_test = (age_test - mean_age) / std_age

    noise_train = rng_train.normal(size=len(age_train))
    noise_test = rng_test.normal(size=len(age_test))

    def evaluate(sigma):
        score = z_train + sigma * noise_train

        # Границы категорий рассчитываются только по train.
        inner_edges = np.quantile(
            score,
            np.arange(1, cardinality) / cardinality,
        )

        feature = np.digitize(score, inner_edges)

        correlation = calculate_correlation(
            age_train,
            feature,
        )

        return correlation, inner_edges, feature

    # Ищем уровень шума, дающий корреляцию,
    # максимально близкую к запрошенной.
    low = 1e-6
    high = 1.0

    best_correlation, best_edges, best_feature = evaluate(low)
    best_sigma = low
    best_error = abs(best_correlation - target_correlation)

    if best_correlation >= target_correlation:
        # Увеличиваем шум, пока корреляция не станет ниже цели.
        while high < 1_000_000:
            current_correlation, _, _ = evaluate(high)

            if current_correlation <= target_correlation:
                break

            high *= 2

        # Бинарный поиск подходящего уровня шума.
        for _ in range(70):
            middle = (low + high) / 2

            correlation, edges, feature = evaluate(middle)
            error = abs(correlation - target_correlation)

            if error < best_error:
                best_error = error
                best_correlation = correlation
                best_edges = edges
                best_feature = feature
                best_sigma = middle

            if correlation > target_correlation:
                low = middle
            else:
                high = middle

    # Применяем найденные параметры к test.
    score_test = z_test + best_sigma * noise_test
    feature_test = np.digitize(score_test, best_edges)

    return (
        best_feature.astype(int),
        feature_test.astype(int),
        best_sigma,
        best_correlation,
    )


def main():
    train_path = DATA_DIR / "framingham_train.csv"
    test_path = DATA_DIR / "framingham_test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            "Не найдены обработанные train/test файлы. "
            "Сначала запустите src/prepare_framingham.py"
        )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    if ANCHOR not in train.columns or ANCHOR not in test.columns:
        raise ValueError("В датасете отсутствует признак age.")

    if TARGET not in train.columns or TARGET not in test.columns:
        raise ValueError("В датасете отсутствует целевая переменная.")

    age_train = train[ANCHOR].to_numpy(dtype=float)
    age_test = test[ANCHOR].to_numpy(dtype=float)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = []

    print("Генерация синтетических признаков")
    print(f"Train: {len(train)} строк")
    print(f"Test: {len(test)} строк")
    print()

    config_number = 0

    for level, cardinality in CARDINALITIES.items():
        for target_correlation in CORRELATIONS:
            config_number += 1

            config_name = (
                f"{level}_k{cardinality}_"
                f"r{target_correlation:.1f}"
            )

            feature_train, feature_test, sigma, _ = (
                generate_one_feature(
                    age_train=age_train,
                    age_test=age_test,
                    cardinality=cardinality,
                    target_correlation=target_correlation,
                    seed=SEED + config_number * 100,
                )
            )

            train_result = train.copy()
            test_result = test.copy()

            train_result["synthetic_feature"] = feature_train
            test_result["synthetic_feature"] = feature_test

            train_cardinality = int(
                train_result["synthetic_feature"].nunique()
            )
            test_cardinality = int(
                test_result["synthetic_feature"].nunique()
            )

            train_correlation = calculate_correlation(
                age_train,
                feature_train,
            )
            test_correlation = calculate_correlation(
                age_test,
                feature_test,
            )

            train_result.to_csv(
                OUTPUT_DIR / f"{config_name}_train.csv",
                index=False,
            )
            test_result.to_csv(
                OUTPUT_DIR / f"{config_name}_test.csv",
                index=False,
            )

            results.append({
                "configuration": config_name,
                "cardinality_level": level,
                "requested_cardinality": cardinality,
                "train_cardinality": train_cardinality,
                "test_cardinality": test_cardinality,
                "requested_correlation": target_correlation,
                "train_correlation_with_age": round(
                    train_correlation, 4
                ),
                "test_correlation_with_age": round(
                    test_correlation, 4
                ),
                "noise_sigma": round(float(sigma), 6),
                "anchor_feature": ANCHOR,
                "target_feature": TARGET,
                "seed": SEED + config_number * 100,
            })

            print(
                f"{config_name}: "
                f"cardinality train/test = "
                f"{train_cardinality}/{test_cardinality}, "
                f"correlation train/test = "
                f"{train_correlation:.3f}/{test_correlation:.3f}"
            )

    metadata = pd.DataFrame(results)
    metadata.to_csv(
        OUTPUT_DIR / "metadata.csv",
        index=False,
    )

    print()
    print(f"Готово! Создано конфигураций: {len(results)}")
    print(f"Результаты сохранены в: {OUTPUT_DIR}")
    print("Таблица характеристик: data/synthetic/metadata.csv")


if __name__ == "__main__":
    main()
