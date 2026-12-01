"""
data_contract.py — Формат данных между ML Engineer и Frontend (Streamlit).

ML Engineer реализует функцию run_experiment(...) и возвращает dict
в формате, описанном ниже. Frontend НЕ трогает модель — только читает
результат и строит графики.
"""

from typing import TypedDict, List


class ExperimentResult(TypedDict):
    """
    Структура, которую возвращает ML-инженер после одного эксперимента.

    Поля:
        experiment_id : уникальный номер (1..9 для сетки 3×3)
        dataset       : "heart" | "framingham"
        cardinality   : int, число уникальных значений синтетического признака
        correlation   : float, целевой коэффициент корреляции (0.0..0.95)
        features      : список имён признаков (реальные + синтетические)
        importance    : dict с тремя ключами — MDI, Permutation, MDI_OOB.
                        Каждый список — длина == len(features), сумма ≈ 1.0
        true_ranking  : список имён, отсортированных по ИСТИННОЙ важности
                        (для расчёта искажения ранжирования)
        model_ranking : dict с теми же тремя ключами — имена, отсортированные
                        по оценке метода
        model_metrics : accuracy и roc_auc обученной Random Forest
    """
    experiment_id: int
    dataset: str
    cardinality: int
    correlation: float
    features: List[str]
    importance: dict
    true_ranking: List[str]
    model_ranking: dict
    model_metrics: dict


# ------------------------------------------------------------------
# СИГНАТУРА ФУНКЦИИ, КОТОРУЮ ДОЛЖЕН РЕАЛИЗОВАТЬ ML ENGINEER
# ------------------------------------------------------------------
def run_experiment(
    dataset: str,
    cardinality: int,
    correlation: float,
    random_state: int = 42,
) -> ExperimentResult:
    """
    1. Загрузить датасет (heart / framingham).
    2. Сгенерировать синтетический признак с заданной кардинальностью
       и корреляцией с целевым биомаркером.
    3. Обучить RandomForestClassifier.
    4. Посчитать MDI (feature_importances_), Permutation Importance
       (sklearn.inspection.permutation_importance), MDI-OOB.
    5. Вернуть ExperimentResult.
    """
    raise NotImplementedError("Реализует ML Engineer")


# ------------------------------------------------------------------
# ПРИМЕР ТОГО, КАК FRONTEND ВЫЗЫВАЕТ ЭТУ ФУНКЦИЮ (в app.py)
# ------------------------------------------------------------------
# from data_contract import run_experiment
# result = run_experiment(dataset="heart", cardinality=15, correlation=0.3)
# df = pd.DataFrame(result["importance"], index=result["features"])
# st.plotly_chart(...)