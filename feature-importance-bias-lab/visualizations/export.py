"""Export the same interactive figures shown in Streamlit."""
import argparse
from pathlib import Path

import pandas as pd

from .plots import METHODS, METRICS, RESULTS, figures, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--experiment", default="E00")
    parser.add_argument("--method", choices=METHODS, default="mdi")
    parser.add_argument("--metric", choices=METRICS, default="ROC-AUC")
    args = parser.parse_args()

    results = pd.read_csv(RESULTS)
    if args.experiment not in summary(results).index:
        parser.error(f"Unknown experiment: {args.experiment}")
    args.output.mkdir(parents=True, exist_ok=True)
    for name, chart in figures(results, args.experiment, args.method, args.metric).items():
        chart.write_html(args.output / f"{name}.html", include_plotlyjs=True)


if __name__ == "__main__":
    main()
