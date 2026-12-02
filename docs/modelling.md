# Modelling: decisions and results

How the features, models and evaluation were chosen, and why. For the overview see the
[README](../README.md); for data and labels see [pipeline.md](pipeline.md).

## Setup

- **Drugs used:** 1,736 of the 1,842 labelled drugs. The other 106 had only academic trials
  (`activity_basis` = "all trials (no industry trials)"). They are left out because the inactivity rule is based
  on industry trials.
- **Time split, not random:** train on drugs whose first Phase 2 started in 2008-2015 (1,293), test once on
  2016-2019 (443, 33% worked). A random split would let the model learn from the future.
- **Tuning on training years only:** expanding windows (train on years before 2013, 2014, 2015, validate on that
  year). The setting with the best mean validation AUPRC is refit on all of 2008-2015.
- **Preprocessing, fit on training data only:** categories one-hot encoded (missing is its own category),
  numbers median-filled with a was-missing flag, scaling for logistic regression only.
- **Metrics:** AUPRC for choosing (only 33% of drugs worked), AUROC for comparison with published work, Brier
  score and a calibration plot because the task asks for a probability. 95% intervals from a paired bootstrap
  over the test drugs (2,000 resamples).

## Features and leakage

23 features in the default `clean` set: the design of the entry Phase 2 trial (Phase 2/3, randomised, blinded,
placebo, planned enrollment, sites, countries), disease area, sponsor and investigator history, Phase 1 history
and physicochemical properties.

Rules in `build_features.py`:

1. Only trials that started on or before the drug's first Phase 2 count.
2. No trial status, stop reason, results, completion date or actual enrollment (terminated trials report small
   actual counts). Only anticipated enrollment is used.
3. No ChEMBL route flags, `first_in_class`, max phase or approval year: they come from approved products.
4. `train_model.py` never uses `chembl_id`, `first_p2_year` (the time split handles the era), the outcome, or the
   duplicate columns `sponsor_industry` and `had_p1_registered`.

### The annotation leak

- **Cause:** ChEMBL fills in a drug's targets and structure mostly after it is published or approved.
- **Effect:** drugs with a target recorded worked 39% of the time, against 21% without. Drugs whose molecule type
  stayed "Unknown" (structure never disclosed) worked 7% of the time, against 35% for the rest.
- **The check that settled it:** among the 1,115 drugs with a target recorded, the target details predict
  nothing. All their signal is whether the drug was annotated at all.
- **Decision:** `n_targets`, `target_type`, `action_type` and `molecule_type` are left out of the `clean` set. No
  snapshot of ChEMBL as it stood at each drug's Phase 2 exists, so they cannot be corrected.
- **Cost:** with them, scores were about 0.1 AUROC higher (`output/figures/leak_cost.png`).

### Possible remaining leaks

- **Site and country counts** come from each trial's final registered lists, so a trial that went well may look
  bigger than it was at entry. Removing them (`--feature-set clean_no_sites`) costs every model about 0.05
  AUROC, and TabPFN's lead over lasso is unchanged. Whether that signal is real or leaked cannot be told apart
  without historical snapshots, so they stay in the main model and the no-sites run is reported as a lower bound.
- **Disease area** comes from today's medical-term indexing.

## Models

| Model | Why | Tuned on validation |
|---|---|---|
| Base rate overall | The floor every model must beat | - |
| Base rate by molecule type | Reference only: uses the leaky field | - |
| **Lasso logistic regression (MAIN)** | Interpretable; fixed as the main model before any test results | C in {0.01, 0.1, 1, 10} |
| Logistic regression (L2) | Ridge counterpart to the lasso | same C grid |
| Random forest | Bagged trees | depth {3, 5} x max_features {sqrt, 0.5} |
| Gradient boosting (HistGradientBoosting) | Boosted trees | depth {1, 2, 3} x learning rate {0.01, 0.03} |
| **TabPFN v2 (CHECK)** | Transformer pretrained on synthetic tables only, so it knows nothing about real drugs; built for small data | untuned by design |
| Stacking ensemble | Lasso + forest + boosting + TabPFN, logistic regression on out-of-fold predictions | members fixed at their validation winners |
| Averaging ensemble | Same members, probabilities averaged | - |

- Ensemble members are picked by model family (different kinds of mistakes), not by score.
- The first boosting grid's winner sat on its edge, so the grid was extended towards simpler models. Validation
  scores across the grid varied by only about 0.02 AUPRC, so tuning stopped there.
- TabPFN v2 is used instead of newer TabPFN versions because its weights are open: no account or licence step,
  so anyone can rerun it. On CPU it is rated for up to 1,000 training rows; `ignore_pretraining_limits` lets it
  run on the ~1,300 drugs on machines without a GPU.
- Left out on purpose: a plain neural network (TabPFN covers that family and small networks rarely beat trees
  on ~1,300 rows), LLM-based models (trained on text from after 2016, so they may know which drugs succeeded),
  and large searches.
- The original pipeline choice and the leak review were also discussed with a panel of language models; those
  write-ups are not in the repository.

## Choosing the main model

All models were scored on validation (2013-2015) before the test years. Validation could not separate them:

| Model | Validation AUPRC |
|---|---|
| Lasso | 0.493 |
| Stacking | 0.492 |
| Logistic L2 | 0.487 |
| Averaging | 0.484 |
| Gradient boosting | 0.480 |
| Random forest | 0.477 |
| TabPFN | 0.471 |
| Base rate | 0.346 |

All models are within 0.022 of each other, less than one model's swing from one year to the next. **Lasso stays
the main model:** it was fixed in advance, it ties for best on validation, and it is the simplest to interpret.
The test years are used only to report every model once.

The test set is not a pristine holdout: the 2016-2019 drugs were looked at during the leak investigation. Make
no further choices based on them.

## Results

Test set 2016-2019, 443 drugs, 33% worked. AUROC with 95% bootstrap interval.

| Model | AUROC [95% CI] | AUPRC | Brier |
|---|---|---|---|
| Base rate | 0.500 | 0.330 | 0.221 |
| Base rate by molecule type (leaky, reference) | 0.650 [0.60, 0.70] | 0.436 | 0.205 |
| Logistic L2 | 0.603 [0.54, 0.66] | 0.426 | 0.218 |
| **Lasso (main)** | 0.606 [0.55, 0.66] | 0.432 | 0.216 |
| Random forest | 0.652 [0.59, 0.71] | 0.540 | 0.206 |
| Gradient boosting | 0.660 [0.60, 0.71] | 0.515 | 0.207 |
| **TabPFN v2** | 0.672 [0.61, 0.73] | 0.537 | 0.202 |
| Stacking | 0.659 [0.60, 0.71] | 0.502 | 0.205 |
| Averaging | 0.665 [0.61, 0.72] | 0.516 | 0.205 |

TabPFN minus lasso: AUROC +0.025 to +0.109, AUPRC +0.059 to +0.156.

### Sensitivity runs (test AUROC)

| Run | What changes | Test drugs (yes) | Lasso | Forest | Boosting | TabPFN | Averaging |
|---|---|---|---|---|---|---|---|
| `full` | leaky fields put back | 443 (33%) | 0.727 | 0.753 | 0.763 | 0.786 | 0.777 |
| `no_targets` | molecule type put back | 443 (33%) | 0.658 | 0.705 | 0.715 | 0.723 | 0.717 |
| **`main`** | clean features | 443 (33%) | 0.606 | 0.652 | 0.660 | 0.672 | 0.665 |
| `no_sites` | site and country counts removed too | 443 (33%) | 0.557 | 0.618 | 0.583 | 0.622 | 0.613 |
| `known_type` | only drugs with a disclosed molecule type | 395 (36%) | 0.619 | 0.663 | 0.693 | 0.693 | 0.683 |
| `confirmed_only` | inferred "no" labels left out | 233 (63%) | 0.639 | 0.623 | 0.595 | 0.688 | 0.660 |
| `gap2` | failure = 2 years inactive | 497 (29%) | 0.607 | 0.668 | 0.688 | 0.691 | 0.686 |
| `gap5` | failure = 5 years inactive | 333 (43%) | 0.632 | 0.665 | 0.661 | 0.691 | 0.682 |

What holds in every run: all models beat the base rate, TabPFN beats lasso (its AUROC interval is above zero in
all 8), and no model separates clearly from the other non-linear ones. What breaks: with confirmed labels only,
the forest and boosting fall below lasso; only TabPFN stays ahead.

TabPFN is best on test in every run but never first on validation, and the runs share most of their test drugs.
Its lead is reported as a finding, not used to change the main model.

### Interpretation

- **What the models rely on** (permutation importance on 2015 validation drugs): disease area first for both
  lasso and TabPFN. Lasso then uses randomisation and a few chemistry features; TabPFN uses trial size (sites,
  planned enrollment). Error bars are wide below disease area.
- **Calibration:** both models predict only between about 0.15 and 0.6, as expected with a weak signal. Lasso is
  over-confident at the top, TabPFN under-confident.
- **Error analysis** (`output/evaluation/main/error_analysis/`): the models work mainly in oncology (TabPFN
  AUROC 0.84) and are near chance in small disease areas. TabPFN's top 10% of drugs worked 70% of the time,
  against 33% overall. The most confident false alarms are drugs from one academic platform trial registered as
  Phase 2/3. Both models miss recent successes in neurology and psychiatry, fields that mostly failed in the
  training years.

## Reproduce

Main run (10-15 minutes, mostly stacking), then the error analysis:

```bash
F=output/features/drug_features.csv
uv run python scripts/train_model.py --features $F --out output/evaluation/main --figures output/figures --save-predictions --check-importance
uv run python scripts/error_analysis.py --run output/evaluation/main
```

Sensitivity runs. The model list is an array so it also works in zsh; stacking is left out to save time.

```bash
F=output/features/drug_features.csv
M=(base_rate_overall base_rate_by_molecule_type logistic_l2 logistic_l1 random_forest hist_gradient_boosting tabpfn soft_voting)
uv run python scripts/build_labels.py --db data/trials.duckdb --gap-years 2 --out output/labels_gap2
uv run python scripts/build_labels.py --db data/trials.duckdb --gap-years 5 --out output/labels_gap5
uv run python scripts/build_labels.py --db data/trials.duckdb --out output/labels   # restores the main labels in the database
uv run python scripts/train_model.py --features $F --models $M --feature-set full --out output/evaluation/full
uv run python scripts/train_model.py --features $F --models $M --feature-set no_targets --out output/evaluation/no_targets
uv run python scripts/train_model.py --features $F --models $M --feature-set clean_no_sites --out output/evaluation/no_sites
uv run python scripts/train_model.py --features $F --models $M --drop-unknown-type --out output/evaluation/known_type
uv run python scripts/train_model.py --features $F --models $M --confirmed-only --out output/evaluation/confirmed_only
uv run python scripts/train_model.py --features $F --models $M --labels output/labels_gap2/drug_labels.csv --out output/evaluation/gap2
uv run python scripts/train_model.py --features $F --models $M --labels output/labels_gap5/drug_labels.csv --out output/evaluation/gap5
uv run python scripts/leak_cost_chart.py --full output/evaluation/full --no-targets output/evaluation/no_targets --clean output/evaluation/main --no-sites output/evaluation/no_sites --out output/figures/leak_cost.png
```

Building the main labels changes `output/labels/drug_labels.csv` only if the database snapshot changed. If
`git diff` shows changes, keep the committed file: the features and results were built from it.

## Add a model

Add an entry to `MODELS` in `scripts/train_model.py`: a function that takes the lists of categorical and numeric
columns and returns an unfitted estimator, and a small grid (parameter names use the pipeline step prefix,
`clf__`). It then gets the same tuning, test scoring, bootstrap intervals and confirmed-label checks. Add a
display name to `MODEL_LABELS` if it can be `MAIN` or `CHECK`. Run only some models with `--models`.
