
from pathlib import Path

import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split


# Пути к данным
ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

INPUT_FILE = RAW_DIR / "framingham.csv"

# Настройки
SEED = 42
TARGET = "TenYearCHD"
TEST_SIZE = 0.2

# Категориальные признаки
CATEGORICAL_COLUMNS = [
    "male",
    "education",
    "currentSmoker",
    "BPMeds",
    "prevalentStroke",
    "prevalentHyp",
    "diabetes",
]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Загружаем исходный датасет
    df = pd.read_csv(INPUT_FILE)

    print(f"Исходный размер: {df.shape}")

    # 2. Удаляем дубликаты и строки без целевой переменной
    duplicates = df.duplicated().sum()
    df = df.drop_duplicates()

    print(f"Удалено дубликатов: {duplicates}")

    missing_target = df[TARGET].isna().sum()
    df = df.dropna(subset=[TARGET])

    print(f"Удалено строк без target: {missing_target}")

    # 3. Разделяем признаки и целевую переменную
    X = df.drop(columns=[TARGET]).copy()
    y = df[TARGET].copy()

    # 4. Разделяем данные на train и test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=SEED,
        stratify=y,
    )

    # 5. Определяем числовые признаки
    categorical_columns = [
        column for column in CATEGORICAL_COLUMNS
        if column in X_train.columns
    ]

    numeric_columns = [
        column for column in X_train.columns
        if column not in categorical_columns
    ]

    # 6. Заполняем пропуски в категориальных признаках
    if categorical_columns:
        categorical_imputer = SimpleImputer(strategy="most_frequent")

        X_train[categorical_columns] = categorical_imputer.fit_transform(
            X_train[categorical_columns]
        )

        X_test[categorical_columns] = categorical_imputer.transform(
            X_test[categorical_columns]
        )

        for column in categorical_columns:
            X_train[column] = X_train[column].astype("int64")
            X_test[column] = X_test[column].astype("int64")

    # 7. Заполняем пропуски в числовых признаках
    if numeric_columns:
        numeric_imputer = SimpleImputer(strategy="median")

        X_train[numeric_columns] = numeric_imputer.fit_transform(
            X_train[numeric_columns]
        )

        X_test[numeric_columns] = numeric_imputer.transform(
            X_test[numeric_columns]
        )

    # 8. Проверяем отсутствие пропусков
    if X_train.isna().any().any() or X_test.isna().any().any():
        raise ValueError("После обработки в данных остались пропуски.")

    if y_train.isna().any() or y_test.isna().any():
        raise ValueError("В целевой переменной остались пропуски.")

    # 9. Сохраняем train и test
    train_df = pd.concat([X_train, y_train], axis=1)
    test_df = pd.concat([X_test, y_test], axis=1)

    train_df.to_csv(OUTPUT_DIR / "framingham_train.csv", index=False)
    test_df.to_csv(OUTPUT_DIR / "framingham_test.csv", index=False)

    X_train.to_csv(OUTPUT_DIR / "X_train.csv", index=False)
    X_test.to_csv(OUTPUT_DIR / "X_test.csv", index=False)

    y_train.to_csv(OUTPUT_DIR / "y_train.csv", index=False)
    y_test.to_csv(OUTPUT_DIR / "y_test.csv", index=False)

    # 10. Сохраняем полный обработанный датасет
    processed = pd.concat([train_df, test_df]).sort_index()
    processed.to_csv(
        OUTPUT_DIR / "framingham_processed.csv",
        index=False,
    )

    # 11. Выводим результаты
    print("\nОбработка завершена!")
    print(f"Train: {X_train.shape}")
    print(f"Test: {X_test.shape}")

    print("\nTrain распределение target:")
    print(y_train.value_counts(normalize=True))

    print("\nTest распределение target:")
    print(y_test.value_counts(normalize=True))

    print(f"\nФайлы сохранены в: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
