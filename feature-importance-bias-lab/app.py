"""
app.py — Главная страница проекта "УНЦ ИИ 1: Влияние кардинальности
и корреляции на оценку важности признаков".

Роль: Data Visualization / Frontend Developer
Задача: изучить Streamlit, создать базовый проект, согласовать
формат данных с ML Engineer, сделать блок параметров.

Запуск:  streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np

# ============================================================
# 1. НАСТРОЙКА СТРАНИЦЫ (вызывается ПЕРВОЙ и ровно ОДИН раз)
# ============================================================
st.set_page_config(
    page_title="Cardinality & Correlation Bias",
    page_icon="🫀",
    layout="wide",           # широкая раскладка — удобно для графиков
    initial_sidebar_state="expanded",
)

# Кастомные стили (чуть «подкручиваем» внешний вид)
st.markdown(
    """
    <style>
        .stApp { background-color: #f7f9fc; }
        .block-container { padding-top: 2rem; }
        .research-box {
            background: linear-gradient(135deg, #e3f2fd, #f3e5f5);
            padding: 1.2rem; border-radius: 12px;
            border-left: 5px solid #1565c0;
            margin-bottom: 1.5rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ============================================================
# 2. ГЛАВНАЯ СТРАНИЦА: ЗАГОЛОВОК + ОПИСАНИЕ ИССЛЕДОВАНИЯ
# ============================================================
st.title("🫀 Влияние кардинальности и корреляции на оценку важности признаков")
st.caption("УНЦ ИИ 1 · ИРИТ-РФ · УрФУ · бакалавриат")

st.markdown(
    """
    <div class="research-box">
    <b>Задача исследования.</b> Понять, <i>почему методы оценки важности
    признаков «врут»</i>, и получить наглядные графики взаимодействия смещений.
    Мы исследуем, как <b>количество уникальных значений</b> (кардинальность)
    и <b>корреляция</b> признаков влияют на оценки важности кардиологических
    биомаркеров. Сравниваем три метода — <b>MDI</b>, <b>Permutation Importance</b>
    и <b>MDI-OOB</b> — и определяем условия, при которых их результаты
    систематически вводят исследователя в заблуждение.
    </div>
    """,
    unsafe_allow_html=True,
)

# Краткая «карточка» методов — чтобы пользователь понимал, с чем работает
col1, col2, col3 = st.columns(3)
with col1:
    st.markdown("**MDI**")
    st.caption("Mean Decrease Impurity. Считает вклад каждого признака в уменьшение «хаоса» внутри деревьев. *Склонен завышать важность высококардинальных признаков.*")
with col2:
    st.markdown("**Permutation**")
    st.caption("Перемешиваем признак и смотрим, насколько упала точность. *Страдает при высокой корреляции между признаками.*")
with col3:
    st.markdown("**MDI-OOB**")
    st.caption("MDI, посчитанный только на Out-of-Bag выборке. *Менее смещен, но всё ещё чувствителен к кардинальности.*")

st.divider()

# ============================================================
# 3. БОКОВАЯ ПАНЕЛЬ: БЛОК ПАРАМЕТРОВ
# ============================================================
with st.sidebar:
    st.header("⚙️ Параметры эксперимента")

    # --- Выбор датасета ---
    dataset = st.selectbox(
        "Открытый датасет",
        options=["UCI Heart Disease", "Framingham"],
        index=0,
        help="Оба датасета — табличные, с целевой переменной «есть ли ССЗ».",
    )

    st.markdown("---")
    st.subheader("🎛 Синтетические признаки")
    st.caption("Управляемые параметры для генерации «подставных» столбцов, "
               "на которых мы проверяем смещения методов.")

    # --- Уровень кардинальности ---
    cardinality_mode = st.radio(
        "Уровень кардинальности",
        options=["Низкая (2–5)", "Средняя (10–20)", "Высокая (50–100)", "Задать вручную"],
        index=1,
        horizontal=False,
    )

    # Если выбрано "вручную" — показываем слайдер
    if cardinality_mode == "Задать вручную":
        cardinality = st.slider(
            "Число уникальных значений",
            min_value=2, max_value=200, value=25, step=1,
            help="Сколько разных значений принимает синтетический признак.",
        )
    else:
        # Преобразуем текстовый выбор в конкретное число
        mapping = {
            "Низкая (2–5)": 3,
            "Средняя (10–20)": 15,
            "Высокая (50–100)": 75,
        }
        cardinality = mapping[cardinality_mode]
        st.info(f"Текущая кардинальность: **{cardinality}** уникальных значений.")

    # --- Уровень корреляции ---
    correlation_mode = st.radio(
        "Уровень корреляции с целевым признаком",
        options=["Отсутствует (≈0)", "Слабая (≈0.3)", "Сильная (≈0.7)", "Задать вручную"],
        index=1,
    )

    if correlation_mode == "Задать вручную":
        correlation = st.slider(
            "Коэффициент корреляции",
            min_value=0.0, max_value=0.95, value=0.3, step=0.05,
            help="Насколько синтетический признак связан с реальным биомаркером.",
        )
    else:
        corr_mapping = {
            "Отсутствует (≈0)": 0.0,
            "Слабая (≈0.3)": 0.3,
            "Сильная (≈0.7)": 0.7,
        }
        correlation = corr_mapping[correlation_mode]
        st.info(f"Текущая корреляция: **r = {correlation:.2f}**.")

    st.markdown("---")

    # --- Запуск экспериментов ---
    run_single = st.button("▶ Запустить 1 эксперимент", use_container_width=True)
    run_all = st.button("🔁 Прогнать все 9 комбинаций (3×3)", use_container_width=True)

    # --- Индикатор «статус» (для команды) ---
    st.caption(f"👥 Команда: 5–7 человек · Роль: Data Viz / Frontend")

# ============================================================
# 4. ОСНОВНАЯ ОБЛАСТЬ: ВКЛАДКИ С РЕЗУЛЬТАТАМИ
# ============================================================
tab_setup, tab_results, tab_contract = st.tabs(
    ["🧪 Конфигурация", "📊 Результаты", "🤝 Контракт с ML Engineer"]
)

# --- Вкладка 1: текущая конфигурация ---
with tab_setup:
    st.subheader("Текущая конфигурация эксперимента")
    config_df = pd.DataFrame(
        {
            "Параметр": [
                "Датасет",
                "Кардинальность",
                "Корреляция",
                "Методы оценки",
                "Модель",
            ],
            "Значение": [
                dataset,
                f"{cardinality} уникальных значений",
                f"r = {correlation:.2f}",
                "MDI, Permutation, MDI-OOB",
                "Random Forest",
            ],
        }
    )
    st.dataframe(config_df, use_container_width=True, hide_index=True)

    st.markdown(
        "Нажми **▶ Запустить** в сайдбаре, чтобы отправить эту конфигурацию "
        "ML-инженеру (или его заглушке ниже)."
    )

# --- Вкладка 2: результаты (пока заглушка) ---
with tab_results:
    if run_single or run_all:
        # Здесь ты позже подключишь реальный код от ML-инженера.
        # Пока — демо-данные, чтобы проверить, что графики рисуются.
        with st.spinner("Обучаем Random Forest и считаем важность..."):
            import time
            time.sleep(1.2)  # имитация работы модели

        st.success("Эксперимент завершён (демо-режим).")

        # Заглушка: «получаем» данные от ML-инженера
        demo_results = {
            "features": [
                "age", "sex", "chol", "bp", "thalach",
                "synthetic_card_high", "synthetic_corr_high",
            ],
            "MDI":         [0.28, 0.05, 0.22, 0.18, 0.15, 0.31, 0.04],
            "Permutation": [0.26, 0.06, 0.24, 0.19, 0.16, 0.02, 0.27],
            "MDI_OOB":     [0.27, 0.05, 0.23, 0.18, 0.15, 0.12, 0.09],
        }

        # Строим график «Битва методов»
        df_imp = pd.DataFrame(demo_results).set_index("features")
        df_imp = df_imp.T

        import plotly.express as px
        fig = px.bar(
            df_imp,
            barmode="group",
            title=f"Важность признаков · кардинальность={cardinality}, r={correlation:.2f}",
            labels={"value": "Важность", "index": "Признак", "variable": "Метод"},
            color_discrete_sequence=["#1565c0", "#6a1b9a", "#c62828"],
        )
        st.plotly_chart(fig, use_container_width=True)

        # Подсветка «врущей» строки
        st.warning(
            "👀 Обрати внимание: `synthetic_card_high` получил высокую важность "
            "у MDI (0.31), хотя это **бесполезный** синтетический признак. "
            "Permutation его «разоблачил» (0.02)."
        )
    else:
        st.info("⬅ Запусти эксперимент в сайдбаре, чтобы увидеть графики.")

# --- Вкладка 3: контракт с ML Engineer ---
with tab_contract:
    st.subheader("🤝 Формат данных, согласованный с ML Engineer")
    st.markdown(
        """
        Ниже — **договорённость** о том, в каком виде ML-инженер отдаёт
        результаты, а ты их визуализируешь. Файл-справочник:
        `data_contract.py`.
        """
    )
    st.json(
        {
            "experiment_id": "int",
            "dataset": "str",
            "cardinality": "int",
            "correlation": "float",
            "features": "list[str]",
            "importance": {
                "MDI": "list[float]",
                "Permutation": "list[float]",
                "MDI_OOB": "list[float]",
            },
            "true_ranking": "list[str]",
            "model_ranking": {
                "MDI": "list[str]",
                "Permutation": "list[str]",
                "MDI_OOB": "list[str]",
            },
            "model_metrics": {
                "accuracy": "float",
                "roc_auc": "float",
            },
        }
    )
    st.caption(
        "Все `list[float]` и `list[str]` имеют длину = len(features). "
        "Порядок элементов в списках важности должен совпадать с порядком `features`."
    )

# ============================================================
# 5. ФУТЕР
# ============================================================
st.divider()
st.caption(
    "© УНЦ ИИ 1 · УрФУ · ИРИТ-РФ · Роль: Data Visualization / Frontend Developer"
)