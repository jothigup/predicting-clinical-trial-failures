# Handoff to Kuba: features, labels and the chosen model

Branch: `sam/features-baseline` (on top of `data-cleaning-labeling-new`). Data snapshot: ClinicalTrials.gov 2026-11-29.

## Summary

- **Main model:** a tuned random forest. On the 2016-2019 test drugs it scores AUROC 0.766 and AUPRC 0.622. It beats tuned logistic regression in every check, and the 95% interval for the difference stays above zero.
- **Features:** 2,568 drugs × 30 columns in `output/features/drug_features.csv`.
- **Labels:** rebuilt so that the hand-checked approvals in `approvals_manual.csv` are included (15 drugs changed; see below).

## Run the pipeline

Run everything from the project folder. Steps 1-5 are resumable; if one stops, run the same command again.

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
for t in tests/test_*.py; do .venv/bin/python $t; done      # each prints ALL CHECKS PASSED

python scripts/fetch_ctgov.py fetch --out data/ctgov_snapshots/2026-11-29          # ~30 min
python scripts/fetch_ctgov.py build --pages data/ctgov_snapshots/2026-11-29 --db data/trials.duckdb
python scripts/fetch_chembl_api.py --db data/trials.duckdb                          # ~5 min
python scripts/match_drugs.py --db data/trials.duckdb --out output/
python scripts/build_approvals.py --db data/trials.duckdb --download
python scripts/fetch_results.py --db data/trials.duckdb                             # ~10 min
python scripts/build_labels.py --db data/trials.duckdb --gap-years 2 --out output/labels_gap2
python scripts/build_labels.py --db data/trials.duckdb --gap-years 5 --out output/labels_gap5
python scripts/build_labels.py --db data/trials.duckdb --out output/labels         # run last: it rewrites the drug_labels table

python scripts/build_features.py --db data/trials.duckdb --out output/features --labels-csv output/labels/drug_labels.csv
python scripts/train_model.py --features output/features/drug_features.csv --out output/models             # ~1 min
python scripts/train_model.py --features output/features/drug_features.csv --drop-unknown-type --out output/models_no_unknown
python scripts/train_model.py --features output/features/drug_features.csv --labels output/labels_gap2/drug_labels.csv --out output/models_gap2
python scripts/train_model.py --features output/features/drug_features.csv --labels output/labels_gap5/drug_labels.csv --out output/models_gap5
```

If the EMA download fails, add `--ema data/approvals/2026-11-28/ema_medicines.xlsx` to `build_approvals.py`.

**Behind Zscaler (Duke network).** Python 3.13+ rejects the Zscaler certificate, so the ChEMBL step fails with `CERTIFICATE_VERIFY_FAILED`. To fix it, turn on the operating system's certificate store before the script runs:

```python
from pip._vendor import truststore; truststore.inject_into_ssl()
```

## Labels: what changed

The earlier `drug_labels.csv` was built before the approvals in `approvals_manual.csv` were added. Rerunning step 6 changes 15 drugs:

- **11 change from no to yes:** Conbercept, Ravidasvir, Elsulfavirine, Retagliptin, Racotumomab, Zabofloxacin, Yimitasvir, DBPR-108, Cepeginterferon alfa-2b, Unecritinib and Empegfilgrastim.
- **4 leave the cohort as approved before their first Phase 2:** Nepidermin, Aceclofenac, Revaprazan and Iodine (131I) metuximab.

Nothing else differs except `years_since_last_activity`, which is 0.1 years higher on 232 drugs because this snapshot is 3 days newer. The cohort is now 2,568 drugs, of which 1,842 are labelled (563 yes, 1,279 no). Spot-check agreement is unchanged at 36 of 43.

The model uses 1,736 of the 1,842 labelled drugs: 1,293 to train and 443 to test. The other 106 had only academic trials (`activity_basis` = "all trials (no industry trials)"). They are left out on purpose, because the inactivity rule is based on industry trials.

## Features

- `output/features/drug_features.csv` holds one row per cohort drug. The same table is `drug_features` in `data/trials.duckdb`.
- `output/features/feature_summary.txt` (committed) gives summary statistics for each column.
- No column is all missing or constant.
- `enrollment_planned_max` is 89% missing, because only anticipated enrollment is kept. The model gets a was-missing flag for it.
- The ChEMBL property columns are 38-43% missing, almost all of them for drugs that aren't small molecules.
- `sponsor_industry` is identical to `sponsor_class == INDUSTRY`, and `had_p1_registered` is identical to `n_p1_before_p2 > 0`. The model drops both.

### Leakage rules in build_features.py

1. Only trials that started on or before the drug's first Phase 2 start date count (`--window-days 0`, the default).
2. The features never use a trial's status, stop reason, results, completion date or actual enrollment. Only anticipated enrollment is used, because terminated trials report small actual counts.
3. ChEMBL route flags, `first_in_class`, `max_phase` and approval year come from approved products, so they are left out. Physicochemical properties are kept.
4. `n_sites_max` and `n_countries_max` come from the final registered lists, which can change after entry. They are kept but flagged in `FEATURE_NOTES`.
5. `train_model.py` never uses `chembl_id`, `first_p2_year`, the outcome or the two duplicate columns as features (the `DROP` set). The time split handles the era effect.

## The chosen pipeline and why

We asked a panel of language models (GPT-6 Astra and Nemotron 3 Ultra, with an early proposal from Gemini) which pipeline fits best. We adopted the smaller of the two final plans; the full write-up is outside the repo in `llm_panel_model_choice.md`. The plan matches the AIPI 520 guidance: start with baselines, use tree models for mid-sized tabular data, split by time, and report AUROC with precision-recall.

- **Preprocessing (fit on training data only):** categories are one-hot encoded, with Unknown and missing kept as their own categories. Numbers are filled with the median and get a was-missing flag. Logistic regression also has its numbers scaled.
- **Models:** the molecule-type base rate, logistic regression with L2 and L1 penalties, and a random forest (the main model).
- **Tuning (training years only):** expanding windows: train on years before 2013, 2014 or 2015 and validate on that year. The setting with the best mean validation AUPRC wins.
  - Logistic regression: C from {0.01, 0.1, 1, 10}.
  - Random forest: 500 trees, `min_samples_leaf` from {5, 10, 20}, `max_features` from {sqrt, 0.7}.
  - The winning setting is refit on all of 2008-2015 and scored once on 2016-2019.
- **The test years were already looked at** during early exploration. They are not a fully clean holdout, so do not tune anything else on them.
- **Chosen settings (main run):**
  - Random forest: `min_samples_leaf=10`, `max_features="sqrt"`. The sensitivity runs picked `min_samples_leaf=5`.
  - Logistic regression: C=10 for both L1 and L2. That is the edge of the grid; a wider grid is a cheap thing to try.
- **Left out on purpose:** neural networks, SMOTE, large searches, SHAP, and down-weighting the inferred "no" labels (the 0.8 weight had no basis).

## Results

Test set is 2016-2019. Values are AUROC and AUPRC, with the 95% paired bootstrap interval in brackets (2,000 resamples). "Confirmed AUROC" scores only the test drugs whose label is confirmed.

| Run | Model | AUROC [95% CI] | AUPRC [95% CI] | Brier | Confirmed AUROC |
|---|---|---|---|---|---|
| main (443 test, 33% yes) | base rate by type | 0.650 [0.602, 0.696] | 0.436 [0.368, 0.506] | 0.205 | 0.611 |
| | logistic L2 | 0.723 [0.674, 0.772] | 0.525 [0.446, 0.610] | 0.197 | 0.683 |
| | logistic L1 | 0.725 [0.676, 0.773] | 0.525 [0.448, 0.612] | 0.197 | 0.684 |
| | **random forest** | **0.766 [0.721, 0.811]** | **0.622 [0.538, 0.699]** | **0.184** | **0.746** |
| no Unknown type (395 test) | base rate by type | 0.602 [0.550, 0.655] | 0.438 [0.372, 0.511] | 0.223 | 0.590 |
| | logistic L2 | 0.692 [0.639, 0.743] | 0.540 [0.460, 0.628] | 0.212 | 0.666 |
| | random forest | 0.751 [0.701, 0.801] | 0.634 [0.553, 0.716] | 0.194 | 0.754 |
| gap 2 years (497 test) | base rate by type | 0.654 [0.606, 0.703] | 0.410 [0.347, 0.483] | 0.194 | 0.623 |
| | logistic L2 | 0.731 [0.683, 0.778] | 0.491 [0.415, 0.581] | 0.184 | 0.696 |
| | random forest | 0.774 [0.729, 0.820] | 0.593 [0.510, 0.673] | 0.171 | 0.766 |
| gap 5 years (336 test) | base rate by type | 0.669 [0.618, 0.721] | 0.560 [0.490, 0.636] | 0.226 | 0.647 |
| | logistic L2 | 0.735 [0.681, 0.787] | 0.674 [0.599, 0.751] | 0.213 | 0.688 |
| | random forest | 0.785 [0.736, 0.834] | 0.756 [0.688, 0.819] | 0.199 | 0.772 |

Random forest minus logistic L2 (95% CI of the difference):

| Run | AUROC difference | AUPRC difference |
|---|---|---|
| main | +0.043 [0.006, 0.083] | +0.097 [0.033, 0.153] |
| no Unknown | +0.059 [0.013, 0.106] | +0.094 [0.035, 0.150] |
| gap 2 | +0.043 [0.005, 0.082] | +0.102 [0.042, 0.152] |
| gap 5 | +0.050 [0.007, 0.096] | +0.082 [0.025, 0.136] |

Things to know:

- The intervals cover only sampling of the test drugs. They do not include label noise or the earlier look at the test years.
- The confirmed test drugs have a yes rate of 0.63, against 0.33 for the whole test set. Their AUPRC is therefore not comparable with the full-test AUPRC.
- Tuned logistic regression scores a little lower on the test set (0.723) than the untuned version did earlier (0.736 on the same labels). It was chosen by validation AUPRC, as planned, so we keep it.
- **Calibration** (`output/models/calibration.png`): both models are roughly calibrated in the middle range. The random forest is too high at the low end and too low at the high end.
- **What the random forest relies on** (`output/models/permutation_importance.png`, measured on 2015 validation drugs): number of targets, molecule type, a randomized entry trial, and the sponsor's prior trials, in that order. The error bars are wide, and these are associations, not causes.

Files in each `output/models*/` folder:

- `metrics.csv`, `metrics.json`, `bootstrap_ci.csv` and `cv_scores.csv`.
- `logistic_l2_coefficients.csv` and `logistic_l1_coefficients.csv`.
- For the main run only: `calibration.png`, `permutation_importance.png` and `permutation_importance.csv`.

## Add a model

Add an entry to `MODELS` in `scripts/train_model.py`. Each entry is a pair: a function that takes the lists of categorical and numeric columns and returns an unfitted estimator, and a small hyperparameter grid (names use the pipeline step prefix, such as `clf__`). Every model then gets the same time-window tuning, refit, test scoring, bootstrap intervals and confirmed-label checks. For example:

```python
from sklearn.ensemble import HistGradientBoostingClassifier

def hist_gbm(cat, num):
    return Pipeline([("pre", preprocess(cat, num, scale=False)),
                     ("clf", HistGradientBoostingClassifier(max_iter=300, random_state=SEED))])

MODELS["hist_gradient_boosting"] = (hist_gbm, {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, 5]})
```

To run only some models, use `--models random_forest hist_gradient_boosting`. The bootstrap difference always compares `random_forest` with `logistic_l2`.
