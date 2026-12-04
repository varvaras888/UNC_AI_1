"""Просмотр сохранённых результатов экспериментов Cleveland."""
import pandas as pd
import streamlit as st

from visualizations.plots import METHODS, METRICS, RESULTS, figures, summary

st.set_page_config(page_title="Важность признаков · Cleveland", layout="wide")
st.title("Важность признаков в Random Forest")
st.caption("UCI Heart Disease · Cleveland · результаты 13 экспериментов")

results = pd.read_csv(RESULTS)
runs = summary(results)
experiment = st.sidebar.selectbox("Эксперимент", runs.index)
method = st.sidebar.selectbox("Метод важности", METHODS, format_func=METHODS.get)
metric = st.sidebar.selectbox("Метрика качества", METRICS)

run = runs.loc[experiment]
if experiment == "E00":
    st.write("E00 — базовая модель с 13 исходными признаками.")
else:
    st.write(f"{experiment} · Добавленный признак `{run.configuration}`")
    st.write(f"Уникальных значений в train / test: {run.train_cardinality:.0f} / "
             f"{run.test_cardinality:.0f} (задано {run.requested_cardinality:.0f}).")
    if experiment.startswith("E"):
        st.write(f"Корреляция Пирсона с age в train / test: "
                 f"{run.train_correlation_with_age:.3f} / {run.test_correlation_with_age:.3f} "
                 f"(задано {run.requested_correlation:.1f}).")

charts = figures(results, experiment, method, metric)
importance, stability, controls, quality = st.tabs(
    ["Важность", "Устойчивость рангов", "Шумовой контроль", "Качество модели"]
)
with importance:
    st.plotly_chart(charts["importance"], use_container_width=True)
    st.caption({
        "mdi": "Доля общего уменьшения нечистоты Gini, отнесённая к признаку.",
        "pi": "Среднее падение ROC-AUC на test после 30 перемешиваний признака. "
              "Усы показывают ±1 стандартное отклонение между перемешиваниями.",
        "mdi_oob": "Средний знаковый вклад признака по деревьям, оценённый на наблюдениях "
                   "вне бутстрэп-выборки каждого дерева.",
    }[method])
with stability:
    st.plotly_chart(charts["rank-shift"], use_container_width=True)
    st.plotly_chart(charts["spearman"], use_container_width=True)
    st.caption("Каждая ячейка сравнивает ранги 13 исходных признаков с E00 для выбранного "
               "метода. Меньший сдвиг и ρ ближе к 1 означают более устойчивый порядок. "
               "В ячейке также указана фактическая корреляция с age на train.")
with controls:
    st.plotly_chart(charts["noise"], use_container_width=True)
    st.caption("В каждом из N01–N03 к исходным данным добавлен один независимый шумовой "
               "признак. Его оценка показывает, какую важность метод присвоил шуму "
               "в данном запуске. Для PI усы показывают ±1 стандартное отклонение перемешиваний.")
with quality:
    st.plotly_chart(charts["quality"], use_container_width=True)
    st.caption("Пунктир — значение той же метрики в E00. OOB Accuracy оценена "
               "на обучающих наблюдениях вне бутстрэпа, остальные метрики — на общем test.")
