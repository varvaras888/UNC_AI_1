"""Compare all five exports from an isolated retraining run with the project."""
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def verify(folder):
    for name in ("repeated_results", "scenario_results", "features", "runs", "test_ids"):
        primary = name.endswith("_results")
        old = ROOT / ("experiments" if primary else "research/sensitivity") / (name+".csv")
        new = folder / ("" if primary else "folds") / old.name
        if new.resolve() == old.resolve():
            raise ValueError("Choose a separate output directory")
        x, y = pd.read_csv(old), pd.read_csv(new)
        pd.testing.assert_frame_equal(x.sort_index(axis=1), y.sort_index(axis=1), rtol=0, atol=1e-12)
        diff = (x.select_dtypes("number") - y.select_dtypes("number")).abs().max().max()
        print(f"{name}: {len(x)} rows, max absolute difference {diff:.3g}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    verify(parser.parse_args().folder)

