# Heart Disease data preparation

## Dataset

The project uses the processed Cleveland subset of the UCI Heart Disease dataset (`data/raw/processed.cleveland.data`): 303 records, 13 predictors and the original `num` target (0–4). The project target is binary: `num == 0` becomes 0 (no disease); `num in {1,2,3,4}` becomes 1 (disease).

## Reproducible preparation

From the `feature-importance-bias-lab` directory:

```bash
python -m pip install -r requirements.txt
python src/prepare_heart_disease.py
python -m unittest discover -s tests -v
```

The split is stratified, 80/20, with `random_state=42`. Imputation values are learned only from the training partition: median for continuous variables and mode for categorical variables. The same split is reused for every experiment.

## Experiment design

- `E00`: original predictors only.
- `E01`–`E09`: one ordinal synthetic feature, across cardinalities 2, 10, 50 and requested Pearson correlations with `age` of 0.1, 0.5, 0.8.
- `N01`–`N03`: independent categorical noise features with cardinalities 2, 10, 50.

The requested correlation can be mathematically unattainable at low cardinality. The pipeline therefore records the achieved correlation and absolute error instead of claiming the requested value was reached. Synthetic features are generated deterministically with fixed seeds.

## Output

Each experiment directory under `data/processed/experiments/` contains `X_train.csv`, `X_test.csv`, `y_train.csv`, `y_test.csv`, and `metadata.json`. Global metadata and experiment summaries are also written to `data/processed/`.
