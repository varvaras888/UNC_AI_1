# Feature Importance Bias Lab

Исследование смещения методов оценки важности признаков Random Forest при изменении кардинальности и корреляции признаков.

## Датасет

UCI Heart Disease Dataset — processed Cleveland.

- 303 наблюдения;
- 13 исходных признаков;
- `num`: 0 — отсутствие заболевания, 1–4 — наличие;
- пропуски `ca` — 4, `thal` — 2;
- Train/Test — 80/20 (242/61), стратификация, `random_state=42`;
- импутация по статистикам Train.

## Экспериментальный дизайн

- E00 — исходные признаки (baseline).
- E01–E09 — комбинации кардинальности 2, 10, 50 и корреляции с `age` 0.1, 0.5, 0.8.
- N01–N03 — независимые шумовые признаки кардинальности 2, 10, 50.

## Структура

- `data/raw/` — исходный датасет.
- `data/processed/splits/` — разделение Train/Test.
- `data/processed/experiments/` — экспериментальные наборы данных.
- `data/processed/*summary.csv` — сводки экспериментов.
- `src/prepare_heart_disease.py` — подготовка данных.
- `tests/` — тесты.

## Запуск

```bash
python -m venv .venv
source .venv/Scripts/activate
python -m pip install -r requirements.txt
python src/prepare_heart_disease.py
python -m unittest discover -s tests -v
```

Настройки леса, команды повторных прогонов и структура итогового CSV описаны в
[документации экспериментов](experiments/README.md).

## Ограничения

Датасет используется для исследования методов машинного обучения. Результаты не являются медицинскими рекомендациями или диагностикой.
