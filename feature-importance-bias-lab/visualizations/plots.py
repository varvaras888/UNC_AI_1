from pathlib import Path
import argparse
import pandas as pd
import plotly.graph_objects as go
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CSV = ROOT / "data" / "results.csv"
METHODS = {
    "mdi": ("MDI", "mdi", "Нормированное уменьшение нечистоты Gini"),
    "pi": ("Permutation Importance", "pi_mean", "Среднее падение ROC-AUC"),
    "mdi_oob": ("MDI-OOB", "mdi_oob", "Средний знаковый вклад на OOB"),
}

def make_plots(csv_path: Path, output: Path, experiment: str = "E04"):
    df = pd.read_csv(csv_path)
    output.mkdir(parents=True, exist_ok=True)
    runs = df.drop_duplicates("experiment_id").set_index("experiment_id")
    selected = df[df.experiment_id.eq(experiment)].copy()

    # 1. Feature importance for selected experiment; each method has its own scale.
    fig = go.Figure()
    for key, (label, col, unit) in METHODS.items():
        d = selected.sort_values(col)
        fig.add_trace(go.Bar(
            x=d[col], y=d.feature, orientation="h", name=label,
            error_x=dict(type="data", array=d["pi_std"] if key == "pi" else None,
                         visible=(key == "pi")),
            hovertemplate=f"Признак: %{{y}}<br>Оценка: %{{x:.4f}}<extra>{label}</extra>"
        ))
    fig.update_layout(
        title=f"{experiment}: важность исходных признаков",
        xaxis_title="Оценка важности (шкалы методов различаются)",
        yaxis_title="Исходный признак", barmode="group", height=720
    )
    fig.write_html(output/"01_importance.html", include_plotlyjs="cdn")

    # 2 and 3. Rank shift and Spearman heatmaps with method selector.
    grid = runs.loc[[f"E0{i}" for i in range(1, 10)]].reset_index()
    for suffix, title, colorscale, zmin, zmax in [
        ("mean_absolute_rank_shift", "Средний абсолютный сдвиг ранга", "Blues", None, None),
        ("spearman", "Корреляция рангов Спирмена", "RdBu", -1, 1),
    ]:
        fig = go.Figure()
        for key, (label, _, _) in METHODS.items():
            vals = grid.pivot(index="requested_cardinality",
                              columns="requested_correlation",
                              values=f"{key}_{suffix}").sort_index()
            fig.add_trace(go.Heatmap(
                z=vals.values, x=vals.columns.astype(str),
                y=vals.index.astype(int).astype(str), colorscale=colorscale,
                zmin=zmin, zmax=zmax, visible=(key == "mdi"),
                text=vals.round(3).values, texttemplate="%{text}",
                colorbar=dict(title=title),
                hovertemplate=f"Кардинальность: %{{y}}<br>Заданная корреляция: %{{x}}<br>Значение: %{{z:.3f}}<extra>{label}</extra>"
            ))
        buttons = []
        for key, (label, _, _) in METHODS.items():
            buttons.append(dict(
                label=label, method="update",
                args=[{"visible": [m == key for m in METHODS]},
                      {"title": f"{title} — {label}"}]
            ))
        fig.update_layout(
            title=f"{title} — MDI", xaxis_title="Заданная корреляция с age",
            yaxis_title="Заданная кардинальность",
            updatemenus=[dict(type="dropdown", x=1.02, y=1, buttons=buttons)],
            height=560
        )
        filename = "02_rank_shift.html" if suffix.startswith("mean") else "03_spearman.html"
        fig.write_html(output/filename, include_plotlyjs="cdn")

    # 4. Noise controls
    noise = df[df.experiment_id.str.startswith("N")].copy()
    noise = noise[noise.feature.eq(noise.configuration)].sort_values("train_cardinality")
    fig = go.Figure()
    for key, (label, col, _) in METHODS.items():
        fig.add_trace(go.Bar(
            x=noise.experiment_id, y=noise[col], name=label,
            error_y=dict(type="data", array=noise["pi_std"] if key == "pi" else None,
                         visible=(key == "pi")),
            hovertemplate=f"Эксперимент: %{{x}}<br>Оценка: %{{y:.4f}}<extra>{label}</extra>"
        ))
    fig.update_layout(title="Важность независимого шумового признака",
                      xaxis_title="Шумовой эксперимент",
                      yaxis_title="Оценка (шкалы методов различаются)",
                      barmode="group", height=520)
    fig.write_html(output/"04_noise_controls.html", include_plotlyjs="cdn")

    # 5. Model quality
    metrics = ["ROC-AUC", "Average Precision", "Accuracy", "Precision", "Recall", "F1-score"]
    ids = ["E00"] + [f"E0{i}" for i in range(1, 10)]
    q = runs.loc[ids, metrics].reset_index()
    fig = go.Figure()
    for metric in metrics:
        fig.add_trace(go.Scatter(x=q.experiment_id, y=q[metric],
