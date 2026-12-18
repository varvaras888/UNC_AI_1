"""Direct paired displacement of the same 13 features, without an E00 subtraction."""
from pathlib import Path
import argparse
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("mdi", "pi", "mdi_oob")


def compare(frame, unit):
    rows = []
    for key, block in frame.groupby(unit):
        base = block[block.experiment_id == "E00"].set_index("feature")
        if len(base) != 13 or not base.index.is_unique:
            raise ValueError("Expected 13 distinct original features")
        pairs = [("K", "N03", "N01", "K50_R0.0", "K2_R0.0")]
        for i, k in enumerate((2, 10, 50), 1):
            pairs.append((f"R{k}", f"E{3*i:02}", f"N0{i}", f"K{k}_R0.8", f"K{k}_R0.0"))
        for label, e, n, high, low in pairs:
            a, b = (high, low) if unit == "fold" else (e, n)
            for method in METHODS:
                col = method + "_original_rank"
                def ranks(name):
                    x = block[block.experiment_id == name].set_index("feature").loc[base.index, col]
                    if len(x) != 13 or not x.between(1, 13).all() or abs(x.sum()-91) > 1e-8:
                        raise ValueError(f"Invalid ranks in {name}, {key}, {method}")
                    return x
                delta = ranks(a) - ranks(b)
                rows.append((unit, key, label, a, b, method, delta.abs().mean(), delta["age"]))
    return pd.DataFrame(rows, columns="unit id contrast left right method distance age_delta".split())


def calculate():
    result = pd.concat([compare(pd.read_csv(ROOT/path), unit) for path, unit in [
        ("experiments/repeated_results.csv", "model_seed"),
        ("research/sensitivity/features.csv", "fold")]], ignore_index=True)
    if len(result) != 120:
        raise ValueError("Incomplete paired series")
    summary = result.groupby(["unit", "contrast", "method"]).distance.agg(["mean","std","min","max"])
    return result, summary.reset_index()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for name, table in zip(("rank_pairs", "rank_distance"), calculate()):
        target = ROOT / "research" / (name + ".csv")
        if args.check_only:
            pd.testing.assert_frame_equal(pd.read_csv(target), table, atol=1e-8, rtol=0)
        else:
            table.to_csv(target, index=False, float_format="%.9f")
    print(table.pivot(index=["unit","contrast"], columns="method", values="mean"))
