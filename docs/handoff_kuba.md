# Handoff to Kuba: features, labels and the chosen model

Branch: `sam/features-baseline` (on top of `data-cleaning-labeling-new`). Data snapshot: ClinicalTrials.gov 2026-11-29.

## Summary

- **Data leak found and removed.** The drug database fills in a drug's targets and structure mostly after the drug is published or approved. Those fields were partly telling the model how the story ended. The final model leaves them out, along with molecule type.
- **Main model:** lasso (L1) logistic regression on the clean features. Check model: a shallow random forest. On the 2016-2019 test drugs, lasso scores AUROC 0.606 and the random forest 0.652. The signal from information truly available at Phase 2 entry is real but modest.
- **Cost of the leak:** with the leaky fields left in, the same models score 0.727 (lasso) and 0.753 (random forest). Chart: `output/figures/leak_cost.png`.
- **Features:** 2,568 drugs × 30 columns in `output/features/drug_features.csv`. The clean model uses 23 of them.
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
F=output/features/drug_features.csv
python scripts/train_model.py --features $F --out output/evaluation/main --figures output/figures                                   # main: clean features (~30 s)
python scripts/train_model.py --features $F --feature-set no_targets --out output/evaluation/no_targets   # molecule type kept
python scripts/train_model.py --features $F --feature-set full --out output/evaluation/full               # leaky upper bound
python scripts/train_model.py --features $F --drop-unknown-type --out output/evaluation/known_type        # disclosed-type subgroup
python scripts/train_model.py --features $F --labels output/labels_gap2/drug_labels.csv --out output/evaluation/gap2
python scripts/train_model.py --features $F --labels output/labels_gap5/drug_labels.csv --out output/evaluation/gap5
python scripts/train_model.py --features $F --confirmed-only --out output/evaluation/confirmed_only            # inferred "no" labels left out
python scripts/leak_cost_chart.py --full output/evaluation/full --no-targets output/evaluation/no_targets --clean output/evaluation/main --out output/figures/leak_cost.png
```

If the EMA download fails, add `--ema data/approvals/2026-11-28/ema_medicines.xlsx` to `build_approvals.py`.

**Behind Zscaler (Duke network).** Python 3.13+ rejects the Zscaler certificate, so the ChEMBL and regulator downloads fail with `CERTIFICATE_VERIFY_FAILED`. Run those steps through `tools/run_with_os_certs.py`. It checks certificates against the operating system's store, where Zscaler's root is installed, so verification stays on:

```bash
python tools/run_with_os_certs.py scripts/fetch_chembl_api.py --db data/trials.duckdb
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
6. **Annotation leak (found late, fixed in the model):** `n_targets`, `target_type`, `action_type` and `molecule_type` come from today's drug database, not from what was known at Phase 2. The default feature set `clean` in `train_model.py` leaves them out; `--feature-set no_targets` or `full` puts them back for the sensitivity runs. They stay in the feature table so the comparison can be rerun.

### The data leak, in plain words

- **The cause:** the drug database fills in details about a drug (its structure and its targets) after the drug gets published or approved.
- **The effect on targets:** drugs that went on to succeed have more information recorded. Drugs with a target recorded worked 39% of the time, against 21% without one.
- **The effect on molecule type:** drugs that failed often stay "Unknown" because their structure was never disclosed. Unknown-type drugs worked 7% of the time, against 35% of the rest.
- **Why it's a leak:** the model was partly learning "this drug became well known", which is information from the future.
- **The check that settled it:** among the 1,115 drugs that have a target recorded, the target details predict nothing (test AUROC 0.679 with them, 0.688 without). All of their signal is whether the drug was annotated at all.
- **The decision:** we left them out instead of trying to correct them, because no snapshot of the database as it stood at each drug's Phase 2 date exists. Molecule type is left out too, because "Unknown" carries the same bias.
- **Remaining small risks:**
  - Disease area comes from today's medical-term indexing.
  - Site and country counts are the final registered lists.
  - The physicochemical properties need a disclosed structure. But their was-missing flags carry almost no weight in the lasso (|coefficient| ≤ 0.03), so they don't act as a back door.

## The chosen pipeline and why

We asked two panels of language models for advice. The first chose the pipeline; the second, using the cheapest model of each family, reviewed the leak. Both write-ups are outside the repo (`llm_panel_model_choice.md`, `llm_panel_leakage.md`). All three panel members in the second review recommended the same thing:

- remove the annotation fields;
- keep all drugs in the main result;
- use regularized logistic regression as the main model, with a shallow random forest as a check.

This follows the AIPI 520 guidance: start with baselines, regularize, split by time, avoid leakage, report AUROC with precision-recall and calibration, and keep the model interpretable.

- **Features (`clean`, the default):** 23 columns. They cover the design of the entry Phase 2 trial, disease area, sponsor and investigator history, Phase 1 history and physicochemical properties.
- **Preprocessing (fit on training data only):**
  - Categories are one-hot encoded, with missing kept as its own category.
  - Numbers are filled with the median and get a was-missing flag.
  - Numbers are scaled for logistic regression only.
- **Models:**
  - Main: lasso logistic regression, C from {0.01, 0.1, 1, 10}.
  - Check: a shallow random forest (500 trees, min_samples_leaf 20, max_depth from {3, 5}, max_features from {sqrt, 0.5}).
  - Also run: logistic regression with an L2 penalty (same C grid), and two baselines: the overall training yes rate, and the old molecule-type base rate for reference. The molecule-type base rate uses the leaky field.
- **Tuning (training years only):**
  - Expanding windows: train on years before 2013, 2014 or 2015 and validate on that year.
  - The setting with the best mean validation AUPRC wins, is refit on all of 2008-2015, and is scored once on 2016-2019.
- **Chosen settings (main run):** lasso C=1; random forest max_depth 5, max_features 0.5 (the same in every sensitivity run).
- **The test set is now frozen.** The 2016-2019 drugs were looked at during exploration, and several decisions were made after seeing test numbers (the leak checks), so they are not a pristine holdout. Make no more choices based on them. Lasso was fixed as the main model by the panel before these runs, and it stays the main model even though the random forest scored higher.
- **Left out on purpose:** neural networks, SMOTE, large searches, stacking and ensembles. A validation-only check found that gradient boosting, AdaBoost and ensembles tied with or trailed the random forest.

## Results

Test set is 2016-2019. Values are AUROC and AUPRC, with the 95% paired bootstrap interval in brackets (2,000 resamples).

**Main result: clean features, all 443 test drugs (33% yes)**

| Model | AUROC [95% CI] | AUPRC [95% CI] | Brier |
|---|---|---|---|
| Base rate, overall | 0.500 | 0.330 | 0.221 |
| Base rate by molecule type (reference; uses the leaky field) | 0.650 [0.602, 0.696] | 0.436 [0.368, 0.506] | 0.205 |
| Logistic L2 | 0.603 [0.543, 0.659] | 0.426 [0.354, 0.506] | 0.218 |
| **Lasso logistic (main)** | **0.606 [0.546, 0.664]** | **0.432 [0.359, 0.513]** | **0.216** |
| Random forest (check) | 0.652 [0.593, 0.709] | 0.540 [0.456, 0.620] | 0.206 |

Random forest minus lasso: AUROC [-0.007, +0.100] (could be zero); AUPRC [+0.038, +0.173] (the random forest is better at ranking the likely successes).

**Sensitivity and secondary runs (AUROC / AUPRC)**

| Run | Test drugs (yes rate) | Lasso | Random forest |
|---|---|---|---|
| Full features (leaky upper bound) | 443 (33%) | 0.727 / 0.534 | 0.753 / 0.592 |
| Target fields removed, molecule type kept | 443 (33%) | 0.657 / 0.461 | 0.705 / 0.550 |
| **Clean (main)** | 443 (33%) | **0.606 / 0.432** | **0.652 / 0.540** |
| Disclosed-type subgroup, clean features | 395 (36%) | 0.619 / 0.466 | 0.663 / 0.539 |
| 2-year inactivity gap, clean | 497 (29%) | 0.608 / 0.393 | 0.652 / 0.497 |
| 5-year inactivity gap, clean | 336 (44%) | 0.607 / 0.557 | 0.654 / 0.646 |
| Confirmed labels only (inferred "no" left out), clean | 233 (63%) | 0.639 / 0.750 | 0.623 / 0.754 |

Things to know:

- The clean models beat the overall base rate in every run, but not by much. The model with the leak looked about 0.1 AUROC better than it really is.
- The old molecule-type base rate (0.650) scores about as well as the clean random forest (0.652). That is the leak again: it relies on "Unknown" molecule type. It is shown for reference only.
- The disclosed-type subgroup and the gap runs give the same picture.
- The confirmed-only run has a different yes rate (63%), so its AUPRC can't be compared with the others.
- **Calibration** (`output/figures/calibration.png`): both models predict chances only between about 0.15 and 0.6, and they sit roughly on the diagonal. A narrow range like this is expected when the signal is weak.
- **What the lasso relies on** (`output/figures/permutation_importance.png`, measured on 2015 validation drugs):
  - disease area (hematology and metabolic are more likely to succeed; ophthalmology and respiratory less likely);
  - whether the entry trial is a Phase 2/3 or randomized;
  - a few physicochemical properties.
  These are associations, not causes, and the error bars are wide.
- The intervals cover only sampling of the test drugs. They do not include label noise or the earlier looks at the test years.

Output layout:

- `output/evaluation/<run>/` (`main`, `no_targets`, `full`, `known_type`, `gap2`, `gap5`, `confirmed_only`): `metrics.csv`, `metrics.json`, `bootstrap_ci.csv`, `cv_scores.csv`, `logistic_l1_coefficients.csv` and `logistic_l2_coefficients.csv`. Each run also has `permutation_importance.csv`. The sensitivity runs keep their `calibration.png` and `permutation_importance.png` in their own folder.
- `output/figures/`: the slide charts for the main run (`calibration.png`, `permutation_importance.png`) and `leak_cost.png` / `.csv`.

## Kuba's to-do

1. **Compare tuned gradient boosting on the clean features.** Add it to `MODELS` (example below) and rerun the main run plus the sensitivity runs. Keep the grid small. Choose by validation AUPRC, not the test numbers.
2. **Interpretation and error analysis.** Break down test performance and errors by disease area and by sponsor type (industry or other). Questions to answer:
   - Where does the model do better than the base rate, and where does it miss?
   - Which kinds of drugs does it confidently get wrong?
   Use the main run's predictions; for example, add a `--save-predictions` option or rerun the fitted model in a notebook.
3. **Slides:**
   - the leak story, with `leak_cost.png`;
   - the final results table with intervals;
   - what the model relies on (`permutation_importance.png`);
   - calibration;
   - limitations: label noise from inferred "no" labels, today's annotations, a test set that was looked at, and a modest signal.

## Add a model

Add an entry to `MODELS` in `scripts/train_model.py`. Each entry is a pair: a function that takes the lists of categorical and numeric columns and returns an unfitted estimator, and a small hyperparameter grid (names use the pipeline step prefix, such as `clf__`). Every model then gets the same feature sets, time-window tuning, refit, test scoring, bootstrap intervals and confirmed-label checks. For example:

```python
from sklearn.ensemble import HistGradientBoostingClassifier

def hist_gbm(cat, num):
    return Pipeline([("pre", preprocess(cat, num, scale=False)),
                     ("clf", HistGradientBoostingClassifier(max_iter=300, random_state=SEED))])

MODELS["hist_gradient_boosting"] = (hist_gbm, {"clf__learning_rate": [0.05, 0.1], "clf__max_depth": [3, 5]})
```

To run only some models, use `--models logistic_l1 hist_gradient_boosting`. The bootstrap difference compares `CHECK` (random_forest) with `MAIN` (logistic_l1); change those two names at the top of the script to compare other models.
