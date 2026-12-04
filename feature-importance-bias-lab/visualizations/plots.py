from pathlib import Path

import pandas as pd
import plotly.express as px

RESULTS = Path(__file__).resolve().parents[1] / "experiments" / "results.csv"
METHODS = {"mdi": "MDI", "pi": "Permutation Importance", "mdi_oob": "MDI-OOB"}
SCORES = {"mdi": "mdi", "pi": "pi_mean", "mdi_oob": "mdi_oob"}
UNITS = {"mdi": "Нормированное уменьшение нечистоты",
         "pi": "Среднее падение ROC-AUC", "mdi_oob": "Вклад на OOB"}
METRICS = ("ROC-AUC", "Average Precision", "Accuracy", "Precision", "Recall", "F1-score",
           "OOB Accuracy")


def summary(results):
    return results.drop_duplicates("experiment_id").set_index("experiment_id")


def figures(results, experiment, method, metric):
    runs = summary(results)
    scores = SCORES[method]
    selected = results.loc[results.experiment_id.eq(experiment)].sort_values(scores)
    importance = px.bar(
        selected, x=scores, y="feature", orientation="h",
        error_x="pi_std" if method == "pi" else None,
        title=f"{experiment} · {METHODS[method]}",
        labels={scores: UNITS[method], "feature": "Признак"},
    )
    importance.add_vline(x=0, line_color="#666")

    grid = runs.loc[runs.index.str.fullmatch(r"E0[1-9]")].reset_index()
    heatmaps = []
    for suffix, title, color_range in (
        ("mean_absolute_rank_shift", "Средний абсолютный сдвиг ранга", None),
        ("spearman", "Корреляция рангов Спирмена", [-1, 1]),
    ):
        values = grid.pivot(index="requested_cardinality", columns="requested_correlation",
                            values=f"{method}_{suffix}").sort_index()
        labels = grid.assign(label=grid.apply(
            lambda row: f"{row.experiment_id}<br>r train = {row.train_correlation_with_age:.3f}",
            axis=1,
        )).pivot(index="requested_cardinality", columns="requested_correlation", values="label")
        chart = px.imshow(
            values, aspect="auto", range_color=color_range,
            color_continuous_scale="RdBu" if color_range else "Blues",
            labels={"x": "Заданная корреляция с age", "y": "Заданная кардинальность",
                    "color": title},
            title=f"{title} · {METHODS[method]}",
        )
        chart.update_traces(
            customdata=labels.reindex_like(values).to_numpy(),
            texttemplate="%{customdata}<br>%{z:.3f}",
            hovertemplate="%{customdata}<br>Заданное r: %{x}<br>Кардинальность: %{y}"
                          "<br>Значение: %{z:.3f}<extra></extra>",
        )
        chart.update_xaxes(tickvals=values.columns.tolist())
        chart.update_yaxes(tickvals=values.index.tolist())
        heatmaps.append(chart)

    noise = results.loc[results.experiment_id.str.startswith("N")
                        & results.feature.eq(results.configuration)].sort_values("train_cardinality")
    control = px.bar(
        noise, x="experiment_id", y=scores, error_y="pi_std" if method == "pi" else None,
        hover_data=["train_cardinality", "test_cardinality"], title=f"Шумовой контроль · {METHODS[method]}",
        labels={"experiment_id": "Эксперимент", scores: UNITS[method],
                "train_cardinality": "Уникальных значений в train",
                "test_cardinality": "Уникальных значений в test"},
    )
    control.add_hline(y=0, line_color="#666")

    quality = px.scatter(
        runs.reset_index(), x="experiment_id", y=metric, title=f"Качество модели · {metric}",
        labels={"experiment_id": "Эксперимент"},
    )
    quality.add_hline(y=runs.at["E00", metric], line_dash="dash", annotation_text="E00")
    quality.update_yaxes(range=[0, 1.02])
    return {
        "importance": importance, "rank-shift": heatmaps[0], "spearman": heatmaps[1],
        "noise": control, "quality": quality,
    }
