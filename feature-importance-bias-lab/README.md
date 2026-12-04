# Feature Importance Bias Lab

Исследование смещений (bias) в оценке важности признаков для Random Forest.

Интерактивные результаты Cleveland доступны через `python -m streamlit run app.py`.
См. [описание графиков и команды воспроизведения](visualizations/README.md).

## Методы
- Mean Decrease Impurity (MDI)
- Permutation Importance
- MDI Out-of-Bag

## Структура
- data/raw/ — исходные датасеты
- data/processed/ — обработанные данные
- 
otebooks/ — EDA и эксперименты
- src/ — модули (генерация данных, модели, метрики)
- experiments/ — результаты (results.csv)
- isualizations/ — графики
- pp.py — точка входа
