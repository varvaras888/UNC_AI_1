"""Live demo: retrain the 13 models in a selected sensitivity fold, without writing files."""
import argparse
import pandas as pd
from src.sensitivity import PROJECT_DIR, load_raw_data, run, paired_results, N_FOLDS


def demonstrate(fold):
    raw = load_raw_data(PROJECT_DIR / "data/raw/processed.cleveland.data")
    features, runs, _ = run(raw, [fold])
    fresh = paired_results(features, runs).set_index("experiment_id").sort_index()
    saved = pd.read_csv(PROJECT_DIR / "research/sensitivity/runs.csv")
    saved = saved[saved.fold == fold].set_index("experiment_id").sort_index()
    fields = ["roc_auc", "age_pi", "group_pi", "synthetic_mdi", "synthetic_mdi_rank", "pi_original_rank"]
    pd.testing.assert_frame_equal(fresh[fields], saved[fields], check_dtype=False, atol=1e-9, rtol=0)
    print("Сверены 13 моделей и 6 показателей. Расхождений выше 1e-9 нет.")
    noise = fresh.loc[["K2_R0.0", "K10_R0.0", "K50_R0.0"], ["synthetic_mdi", "synthetic_mdi_rank"]]
    print(noise.to_string())
    for k in (2,10,50):
        delta = fresh.at[f"K{k}_R0.8", "age_pi"] - fresh.at[f"K{k}_R0.0", "age_pi"]
        print(f"K={k:2d}   PI возраста при сильной связи минус PI при шуме: {delta:+.5f}")
    print("Это одно разбиение. Направление сдвига PI может отличаться от среднего по пяти.")
    return noise


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", type=int, default=1, choices=range(1,N_FOLDS+1))
    demonstrate(parser.parse_args().fold)
