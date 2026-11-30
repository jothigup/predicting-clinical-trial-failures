# Handoff to Kuba: features and baseline models

Branch: `sam-features-baseline` (on top of `data-cleaning-labeling-new`). Built 2026-11-29.

## Run the pipeline

Run everything from the project folder. Steps 1-5 are resumable; if one stops, run the same command again.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt scikit-learn
for t in tests/test_*.py; do .venv/bin/python $t; done      # each prints ALL CHECKS PASSED

python scripts/fetch_ctgov.py fetch --out data/ctgov_snapshots/2026-11-29          # ~30 min
python scripts/fetch_ctgov.py build --pages data/ctgov_snapshots/2026-11-29 --db data/trials.duckdb
python scripts/fetch_chembl_api.py --db data/trials.duckdb                          # ~5 min
python scripts/match_drugs.py --db data/trials.duckdb --out output/
python scripts/build_approvals.py --db data/trials.duckdb --download
python scripts/fetch_results.py --db data/trials.duckdb                             # ~10 min
python scripts/build_labels.py --db data/trials.duckdb --out output/labels_rebuilt  # also writes the drug_labels table
python scripts/build_labels.py --db data/trials.duckdb --gap-years 2 --out output/labels_gap2
python scripts/build_labels.py --db data/trials.duckdb --gap-years 5 --out output/labels_gap5

python scripts/build_features.py --db data/trials.duckdb --out output/features --labels-csv output/labels/drug_labels.csv
python scripts/train_model.py --features output/features/drug_features.csv --out output/models
```

If you run the gap-2 or gap-5 labels after the main one, they replace the `drug_labels` table in the DuckDB file. Run the main label build last.

If the EMA download fails, add `--ema data/approvals/2026-11-28/ema_medicines.xlsx` to `build_approvals.py`.

Behind Zscaler (Duke network), Python 3.13+ rejects the Zscaler certificate and ChEMBL fails with `CERTIFICATE_VERIFY_FAILED`. To fix it, turn on the OS certificate store before running the script:

```python
from pip._vendor import truststore; truststore.inject_into_ssl()
```

## Where the feature table is

- `output/features/drug_features.csv`: one row per cohort drug, 2,572 drugs x 30 features. It is also the `drug_features` table in `data/trials.duckdb`.
- `output/features/feature_summary.txt`: summary statistics for each column (committed).
- The cohort comes from the committed `output/labels/drug_labels.csv` (`--labels-csv`). The rebuilt labels in `output/labels_rebuilt` differ from it on `trials_worked` for 15 of 6,437 drugs.

Column checks:

- No column is all missing or constant.
- `enrollment_planned_max` is 89% missing (278 of 2,572 rows), because only anticipated enrollment is kept.
- `n_p2_trials_early` is nearly constant (mean 1.02, max 4).
- `sponsor_industry` is identical to `sponsor_class == INDUSTRY`.
- `had_p1_registered` is identical to `n_p1_before_p2 > 0`.
- The ChEMBL columns (`mw_freebase`, `alogp`, `psa`, `hba`, `hbd`, `qed_weighted`, `n_targets`, `action_type`, `target_type`) are 38-43% missing. Physicochemical properties are missing for almost every non-small-molecule drug (only 5% of small molecules lack them).

## Baseline metrics

The split is by time: drugs whose first Phase 2 was in 2008-2015 are the training set, and 2016-2019 is the test set. "Confirmed" means test drugs whose `trials_worked_evidence` is `confirmed`. The models are trained on all labels and scored on the confirmed subset only. The `metrics.csv` file for each run is in `output/<run>/metrics.csv`.

| Run | Model | Train n | Test n | Test yes rate | AUROC | AUPRC | Brier | Confirmed n | Conf. AUROC | Conf. AUPRC |
|---|---|---|---|---|---|---|---|---|---|---|
| main (`models`) | base rate by type | 1296 | 443 | 0.323 | 0.655 | 0.434 | 0.203 | 230 | 0.615 | 0.693 |
| main (`models`) | logistic | 1296 | 443 | 0.323 | 0.746 | 0.535 | 0.187 | 230 | 0.714 | 0.774 |
| no Unknown type (`models_no_unknown`) | base rate by type | 1140 | 395 | 0.354 | 0.609 | 0.436 | 0.221 | 220 | 0.595 | 0.694 |
| no Unknown type (`models_no_unknown`) | logistic | 1140 | 395 | 0.354 | 0.724 | 0.552 | 0.200 | 220 | 0.701 | 0.775 |
| gap 2 years (`models_gap2`) | base rate by type | 1338 | 497 | 0.294 | 0.654 | 0.410 | 0.194 | 253 | 0.623 | 0.668 |
| gap 2 years (`models_gap2`) | logistic | 1338 | 497 | 0.294 | 0.743 | 0.493 | 0.181 | 253 | 0.720 | 0.745 |
| gap 5 years (`models_gap5`) | base rate by type | 1183 | 336 | 0.435 | 0.669 | 0.560 | 0.226 | 197 | 0.647 | 0.807 |
| gap 5 years (`models_gap5`) | logistic | 1183 | 336 | 0.435 | 0.749 | 0.689 | 0.208 | 197 | 0.708 | 0.864 |

Retrained on confirmed labels only and scored on confirmed test drugs (from `metrics.json`, `trained_confirmed_only`):

| Run | Base rate AUROC | Logistic AUROC | Logistic AUPRC |
|---|---|---|---|
| main | 0.536 | 0.702 | 0.775 |
| no Unknown | 0.507 | 0.681 | 0.783 |
| gap 2 | 0.564 | 0.722 | 0.757 |
| gap 5 | 0.628 | 0.709 | 0.859 |

Things to know:

- Logistic regression beats the molecule-type base rate by about 0.07-0.11 AUROC in every run.
- The confirmed subset has a much higher yes rate (0.62 against 0.32 for the whole test set in the main run). Its AUPRC values therefore cannot be compared with those of the whole test set.
- The largest logistic coefficient is `molecule_type = Unknown` (-1.85). The no-Unknown run checks that the model does not rest on this ChEMBL curation artifact: its AUROC drops only from 0.746 to 0.724.

## Leakage rules in build_features.py

1. Only trials that started on or before the drug's first Phase 2 start date count (`--window-days 0`, the default). `--window-days 365` would let the features see up to a year past entry.
2. The features never use a trial's status, stop reason, results, completion date or actual enrollment, because these are written after the trial ends. Terminated trials have small actual enrollment, so only anticipated enrollment is used. Trials that report actual enrollment get NaN.
3. ChEMBL route flags, `first_in_class`, `max_phase` and approval year are filled in from approved products, so they are left out. Physicochemical properties are kept.
4. `n_sites_max` and `n_countries_max` come from the final registered lists, which can change after entry. They are kept but flagged in `FEATURE_NOTES`.
5. `train_model.py` never uses `chembl_id`, `first_p2_year` or `y` as features (the `DROP` set). The time split handles the era effect.

## Add a model

Add an entry to `MODELS` in `scripts/train_model.py`. Each entry is a function that takes the lists of categorical and numeric columns and returns an unfitted estimator with `fit` and `predict_proba`. Every model then gets the same split, metrics and confirmed-label checks. For example:

```python
from sklearn.ensemble import HistGradientBoostingClassifier

MODELS = {
    ...
    "hist_gbm": lambda cat, num: Pipeline([
        ("pre", ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cat),
            ("num", "passthrough", num)])),
        ("clf", HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05))]),
}
```

To run only some models, use `--models logistic_regression hist_gbm`. Each run writes `metrics.csv` and `metrics.json` to `--out`. Logistic regression also writes `logistic_coefficients.csv`. `scripts/evaluate_model.py` (step 10) has not been written yet.
