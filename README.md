# Predicting clinical trial failures

Can we tell, when a drug **starts Phase 2**, whether its trials will work?

We build every drug that entered Phase 2 between 2008 and 2019 from public data (ClinicalTrials.gov,
ChEMBL, FDA / EMA / Health Canada / PMDA approvals), label whether its trials worked, and predict that label
using **only information available on the day its first Phase 2 started**.

![Removing information from the future lowers the score](output/figures/leak_cost.png)

## Results

Trained on drugs whose first Phase 2 started in 2008-2015, tested once on **2016-2019** (443 drugs, 33% worked).
Models were chosen on validation years only (2013-2015); the test years were never used to pick anything.

| Model | Test AUROC [95% CI] | Test AUPRC | Brier |
|---|---|---|---|
| Base rate (always 33%) | 0.500 | 0.330 | 0.221 |
| **Lasso logistic regression** (main model) | 0.606 [0.55, 0.66] | 0.432 | 0.216 |
| Random forest | 0.652 [0.59, 0.71] | 0.540 | 0.206 |
| Gradient boosting | 0.660 [0.60, 0.71] | 0.515 | 0.207 |
| **TabPFN v2** | **0.672** [0.61, 0.73] | 0.537 | **0.202** |
| Stacking / averaging ensemble | 0.659 / 0.665 | 0.502 / 0.516 | 0.205 |

**What we found**

- **There is a real but modest signal** at Phase 2 entry. Every model beats the base rate.
- **The first version was leaking the answer.** Drug-database fields such as targets and molecule type are
  mostly filled in *after* a drug succeeds. With them, scores looked about 0.1 AUROC better (chart above).
- **Non-linear models beat lasso by about 0.05-0.07 AUROC**, but none separates from the others, and
  ensembles add nothing. The limit is the information available at Phase 2, not the algorithm.
- **TabPFN had the best test AUROC in all 8 evaluation settings** (TabPFN minus lasso: +0.03 to +0.11).
  Lasso stays the main model because it was chosen in advance and tied for best on validation; TabPFN's
  edge was seen on the test set, so we report it as a finding, not as our choice.
- **Where it works:** mainly oncology (TabPFN AUROC 0.84). Near chance in small disease areas. Among
  TabPFN's top 10% of drugs, 70% worked, against 33% overall.
- **Where it fails:** drugs in academic platform trials (registered as Phase 2/3, so they look advanced) and
  recent breakthroughs in fields that historically failed, such as Alzheimer's and schizophrenia.

Full numbers: [`output/evaluation/main/`](output/evaluation/main/) · error analysis:
[`error_analysis/summary.txt`](output/evaluation/main/error_analysis/summary.txt) · sensitivity runs: one
folder per run in [`output/evaluation/`](output/evaluation/).

## How it works

| Stage | What happens | Script |
|---|---|---|
| 1. Data | Trials from the ClinicalTrials.gov API, drugs from ChEMBL, approvals from regulators, posted trial results | `fetch_ctgov.py`, `fetch_chembl_api.py`, `build_approvals.py`, `fetch_results.py` |
| 2. Cohort | Match trial drugs to ChEMBL; keep drugs whose first Phase 2 started in 2008-2019 (2,568 drugs) | `match_drugs.py` |
| 3. Labels | `trials_worked` = yes (approved, or Phase 3 met its endpoint) / no (failed, stopped, or inactive for 3 years) | `build_labels.py` |
| 4. Features | 23 features from the entry Phase 2 trial, disease area, sponsor and investigator history, chemistry; nothing dated after the first Phase 2 | `build_features.py` |
| 5. Models | Time split, tuning on expanding time windows, one test scoring, bootstrap CIs, calibration, permutation importance | `train_model.py` |
| 6. Analysis | Leak-cost chart, error analysis by subgroup, confident errors | `leak_cost_chart.py`, `error_analysis.py` |

1,736 labelled drugs are used for modelling (1,293 train, 443 test). Every rule and its limits are in
[docs/pipeline.md](docs/pipeline.md).

## Quick start

Needs Python 3.10+ and [uv](https://docs.astral.sh/uv/). TabPFN v2 uses open weights: no account or licence
step. It runs on an Apple Silicon or NVIDIA GPU if there is one, otherwise on the CPU.

```bash
uv venv && uv pip install -r requirements.txt
for t in tests/test_*.py; do uv run python $t; done        # each ends with ALL CHECKS PASSED
```

**Reproduce the results** from an existing `data/trials.duckdb` (a few GB; ask a teammate). Building it from
scratch takes about an hour of API downloads; see [docs/pipeline.md](docs/pipeline.md).

```bash
uv run python scripts/build_features.py --db data/trials.duckdb --out output/features --labels-csv output/labels/drug_labels.csv
uv run python scripts/train_model.py --features output/features/drug_features.csv --out output/evaluation/main --figures output/figures --save-predictions --check-importance
uv run python scripts/error_analysis.py --run output/evaluation/main
```

The main run takes 10-15 minutes, mostly the stacking ensemble. The sensitivity runs (leaky features,
no site counts, disclosed molecule type, confirmed labels only, 2- and 5-year gaps) are listed in
[docs/modelling.md](docs/modelling.md#reproduce), along with every modelling decision and the full results.

## Repository layout

```
scripts/        pipeline steps 1-6 (one script each, run in order)
tests/          fast checks on small fake data; never touch data/ or output/
output/
  labels/       drug_labels.csv: the label for every drug
  evaluation/   one folder per run: metrics, CIs, tuning scores, predictions
  figures/      slide charts
docs/           pipeline.md (data and labels reference), modelling.md (modelling decisions and results)
data/           local database and downloads (not committed)
```

## Limitations

- **Labels are partly inferred.** 72% of "no" labels mean development simply stopped, not a stated failure.
  A confirmed-labels-only run gives the same picture.
- **Labels are per drug, not per drug and disease.** One success anywhere makes a drug "yes".
- **Some features may still carry a little future information.** Site and country counts come from the
  final registered lists. Without them every model loses about 0.05 AUROC, and TabPFN's lead holds.
- **The test years were looked at** during the leak investigation, so they are not a perfectly untouched
  holdout.
- **Approvals outside the US, EU, Canada and Japan are only partly covered** (hand-checked list in
  `approvals_manual.csv`).

## Data and licences

ClinicalTrials.gov data is subject to its terms of use. ChEMBL is CC BY-SA 3.0. KEGG (Japanese approval dates)
is free for academic use under its own licence. TabPFN v2: Hollmann et al., *Nature* 2025.
