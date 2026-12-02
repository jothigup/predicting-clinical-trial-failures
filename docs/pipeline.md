# Pipeline reference: data, labels, features and models

The full step-by-step reference for every stage of the pipeline: what each script does, every labelling
rule and its limits, how drug matching works, and the tests. For a short overview and the results, see the
[README](../README.md). Run all commands from the project folder.

Model results below this point describe the first version (lasso and random forest). The current models
and results are in the README and in `output/evaluation/`.

| Stage | Steps | Status | Main output |
|---|---|---|---|
| Data | 1-5 | done | `data/trials.duckdb` |
| Labels | 6-7 | done | `output/labels/drug_labels.csv` |
| Features | 8 | first version (sam) | `output/features/drug_features.csv` |
| Model + evaluation | 9-10 | lasso logistic regression + random forest check on leak-free features (sam); more models to add | `output/evaluation/`, `output/figures/` |

Everything lives in one local DuckDB file - no database server, no large downloads.

## Run it

```bash
pip install -r requirements.txt

# 0. Optional, ~1 minute: check the code works on your machine before touching real data
#    (see "Tests" below). Run again whenever you replace code files.
python tests/test_matching_rules.py
python tests/test_labels.py
python tests/test_approvals.py
python tests/test_results.py
python tests/test_features.py
python tests/test_train_model.py

# 1. Trials from the ClinicalTrials.gov API (resumable - re-run the same command if it stops)
python scripts/fetch_ctgov.py fetch --out data/ctgov_snapshots/2026-11-26
python scripts/fetch_ctgov.py build --pages data/ctgov_snapshots/2026-11-26 --db data/trials.duckdb

# 2. Drug data from the ChEMBL API (resumable). Behind a proxy such as Zscaler that Python rejects
#    (CERTIFICATE_VERIFY_FAILED), run it as: python tools/run_with_os_certs.py scripts/fetch_chembl_api.py ...
python scripts/fetch_chembl_api.py --db data/trials.duckdb

# 3. Match trial drugs to ChEMBL and build the cohort
python scripts/match_drugs.py --db data/trials.duckdb --out output/

# 4. Regulator approvals (FDA, EMA, KEGG/Japan downloaded automatically if the sites allow; Health Canada
#    optional, see below; approvals_manual.csv in the project folder is added automatically)
python scripts/build_approvals.py --db data/trials.duckdb --download

# 5. Trial results: did each finished Phase 2/3 trial meet its primary endpoint? (resumable, ~30-60 min)
python scripts/fetch_results.py --db data/trials.duckdb

# 6. Labels: main label trials_worked yes/no, plus success, Phase 2 and market labels
python scripts/build_labels.py --db data/trials.duckdb --out output/labels

# 7. Score the labels against your reviewed spot check (answer key in spot_check_truth.csv)
python scripts/compare_spot_check.py --labels output/labels/drug_labels.csv --truth spot_check_truth.csv

# ---- Modelling (see "Steps 8-10" below) ----
# 8. Features: one row per drug, using only data from on or before its first Phase 2
python scripts/build_features.py --db data/trials.duckdb --out output/features
#    (add --labels-csv output/labels/drug_labels.csv to take the cohort from the labels file)
# 9-10. Tune on 2008-2015 (expanding time windows), refit, score once on 2016-2019, and write metrics,
#    bootstrap CIs, a calibration plot and lasso importance (~30 s)
python scripts/train_model.py --features output/features/drug_features.csv --labels output/labels/drug_labels.csv --out output/evaluation/main --figures output/figures
#    Sensitivity checks: leaky annotation fields put back, disclosed-type subgroup, confirmed labels only,
#    and 2/5-year inactivity gaps (the full list is in docs/modelling.md)
python scripts/train_model.py --features output/features/drug_features.csv --feature-set full --out output/evaluation/full
python scripts/train_model.py --features output/features/drug_features.csv --feature-set no_targets --out output/evaluation/no_targets
python scripts/leak_cost_chart.py --full output/evaluation/full --no-targets output/evaluation/no_targets --clean output/evaluation/main --out output/figures/leak_cost.png
python scripts/build_labels.py --db data/trials.duckdb --gap-years 2 --out output/labels_gap2   # then the same for 5
python scripts/train_model.py --features output/features/drug_features.csv --labels output/labels_gap2/drug_labels.csv --out output/evaluation/gap2
# The gap runs rewrite the drug_labels table in the database: rerun step 6 before rebuilding features.
```

Disk: a few GB at most. Use today's date in the snapshot folder name.

**Project layout.** Run every command from your project folder:

```
your-project/
├── README.md
├── requirements.txt
├── .gitignore                       # data/, output/, __pycache__/, *.duckdb
├── approvals_manual.csv             # hand-checked approvals for regulators we don't load (step 4)
├── drug_merges_manual.csv           # manual drug merges (step 3)
├── drug_merges_manual.example.csv   # template for the merges file
├── spot_check_truth.csv             # answer key from the spot-check review (step 7)
│
├── scripts/
│   ├── fetch_ctgov.py               # 1. trials from ClinicalTrials.gov
│   ├── fetch_chembl_api.py          # 2. drugs from ChEMBL
│   ├── load_data.py                 #    helper: loads raw data into DuckDB
│   ├── match_drugs.py               # 3. link trial drugs to ChEMBL, build the Phase 2 cohort
│   ├── drug_merges.py               #    helper used by match_drugs.py
│   ├── build_approvals.py           # 4. FDA, EMA, Health Canada, PMDA (KEGG) + approvals_manual.csv
│   ├── fetch_results.py             # 5. posted trial results (primary endpoint met / not met)
│   ├── build_labels.py              # 6. trials_worked + success labels
│   ├── compare_spot_check.py        # 7. score the labels against spot_check_truth.csv
│   ├── build_features.py            # 8. feature table, one row per drug
│   ├── train_model.py               # 9-10. tune, train and evaluate on the time split
│   ├── leak_cost_chart.py           #    slide chart: score with vs without the leaky fields
│   └── error_analysis.py            #    where the models work and fail, from the test predictions
│
├── notebooks/
│   └── trials_data_students.ipynb   # course starter notebook (not used by the pipeline)
│
├── tests/
│   ├── make_fixture.py              # builds the small fake database the tests use
│   ├── test_api_fetch.py
│   ├── test_chembl_api.py
│   ├── test_matching_rules.py
│   ├── test_approvals.py
│   ├── test_results.py
│   ├── test_labels.py
│   ├── test_features.py             # no feature dated after first_p2_start
│   └── test_train_model.py          # time split; tuning never sees the test years
│
├── data/                            # created by the scripts - NOT committed
│   ├── trials.duckdb                # the database: every table, incl. drug_labels
│   ├── approvals/<date>/            # downloaded regulator files (EMA xlsx, KEGG html, ...)
│   └── results_snapshots/<date>/    # raw trial-results pages
│
├── tools/
│   └── run_with_os_certs.py         # run a script behind a proxy Python rejects (e.g. Zscaler)
├── docs/
│   ├── pipeline.md                  # this file
│   └── modelling.md                 # features, leakage, models, how the main model was chosen, results
│
└── output/                          # created by the scripts - only small summaries are committed
    ├── labels/
    │   ├── drug_labels.csv          # MAIN OUTPUT: one row per drug, trials_worked label
    │   ├── label_summary.txt        # counts, rates, sensitivity checks
    │   ├── spot_check.csv           # sample for hand review
    │   ├── spot_check_comparison.csv / .txt
    │   ├── possible_missing_approvals.csv
    │   └── trial_stop_reasons.csv
    ├── approvals/                   # approvals summary, approvals_unmatched.csv
    ├── results/results_summary.txt
    ├── features/                    # drug_features.csv; feature_summary.txt (committed)
    ├── evaluation/<run>/            # metrics, CIs, tuning scores, coefficients (committed); runs: main,
    │                                #   no_targets, full, known_type, gap2, gap5, confirmed_only
    └── figures/                     # slide charts: leak_cost, calibration, permutation_importance
```

**The main output is `output/labels/drug_labels.csv`** (also the `drug_labels` table in the database). Key
columns: `trials_worked` (the label), `trials_worked_evidence` (confirmed / inferred), `trials_worked_reason`,
`exclusion_reason`, `activity_basis`, `first_p2_start`. Because `output/` isn't committed, teammates get it
by rerunning the steps below or from a shared copy.

### Step 1 - trials (`fetch_ctgov.py`)

- Fetches interventional studies, 1,000 per request, paced to stay under the API rate limit.
  Several hundred requests, so plan on 15-30 minutes.
- Each dated folder of raw pages is a snapshot - keep them; they're what leakage-free features
  are built from later.
- If a resumed fetch fails because the page token expired, delete that folder and start again.
- `--since YYYY-MM-DD` fetches only records updated since a date (for daily monitoring later).

### Step 2 - drugs (`fetch_chembl_api.py`)

Uses the official ChEMBL client (`chembl_webresource_client`, installed by `requirements.txt`).

- Pulls clinical-stage molecules (one exact max phase at a time, plus any parent or linked molecules
  they reference) with synonyms, physicochemical properties and SMILES/InChIKey, all drug indications
  with their trial references, and mechanisms + targets. Tens of MB instead of ~5 GB; each molecule's
  full structure file is dropped before saving.
- Fetches 1,000 records per request (the client's default is 20) and retries failed requests itself -
  the client doesn't retry its list queries, so one server hiccup would otherwise end the run.
- Results are cached in chunks per ChEMBL release in `data/chembl_api_cache/`, so an interrupted run
  resumes and each release is kept. Prints the cache size at the end.
- The client's own cache is switched off: it saves every full response (structure files included)
  to `~/.chembl_ws_client__*.sqlite` in your home folder.
- Safety check: before each query it asks for the result count with a 1-record request; if the API
  reports far more results than the filter allows, it **stops** instead of paging through all
  ~2.4M ChEMBL compounds.
- Trade-off: a drug ChEMBL hasn't yet tagged with a clinical phase can't be name-matched; it will
  show up in `unmatched_interventions.csv`.

**Clean up from earlier attempts:** delete `data/chembl_api_cache/`, and any
`~/.chembl_ws_client__*.sqlite` file in your home folder if you've used the ChEMBL client before.

### Step 3 - match (`match_drugs.py`)

Outputs in `output/`:

| File | What it's for |
|---|---|
| `match_summary.txt` | Coverage: % of Phase 2 trials / interventions linked to a ChEMBL molecule, by sponsor class |
| `phase2_molecules.csv` | The cohort: one row per molecule with first P1/P2/P3 dates, trial counts, status counts, ChEMBL max phase, repurposing flag, plus physicochemical properties (MW, logP, PSA, H-bond donors/acceptors, rotatable bonds, Ro5 violations, QED, …) and `canonical_smiles` / `standard_inchi_key` of the parent molecule. Biologics have no properties or SMILES. |
| `unmatched_interventions.csv` | Study-drug names that didn't match, ranked by trial count, with a `likely_reason` (code name not in ChEMBL, cell/plasma product, not a specific drug, radiotracer, combination, drug name to check) |
| `drug_merges.csv` | Drugs that combine several ChEMBL entries, with the entries' IDs and names |
| `drug_merge_review.csv` | Entry pairs sharing a name that were not merged, with why - check the top rows |
| `ambiguous_keys.csv` | Names that match more than one ChEMBL molecule, with how each was resolved or why it wasn't |

### Step 4 - regulator approvals (`build_approvals.py`)

Records every regulator that approved each drug, with dates:

| Regulator | Source | How to get it |
|---|---|---|
| FDA | Drugs@FDA zip (original NDA/BLA/ANDA approvals) | `--download`, or download `drugsatfda.zip` yourself and pass `--drugsatfda` |
| FDA | Purple Book monthly CSV (all licensed biologics incl. vaccines, cell & gene therapies; biosimilars flagged) | `--download` (tries this month and the 5 before), or `--purplebook` |
| EMA | Medicines table xlsx (EU authorisations, plus refusals and withdrawn applications) | `--download`, or `--ema` |
| Health Canada | Notice of Compliance (NOC) data extract zip, approvals since 1994 | Manual: search "Health Canada NOC data extract", download the zip, pass `--health-canada nocfiles.zip` |
| FDA | Accelerated-approval status pages (ongoing / verified / withdrawn / other, cancer + withdrawn non-cancer) | `--download`, or save the pages and pass `--fda-accelerated page1.html page2.html ...` |
| US | 21 CFR 216.24: drugs withdrawn or removed from the market for safety or effectiveness | `--download` (eCFR), or save the page and pass `--withdrawn-list` |
| PMDA (Japan) | KEGG "New Drug Approvals in the USA, Europe and Japan" page (br08328) - only its PMDA dates are used | `--download` tries it; if that fails, open https://www.kegg.jp/kegg/drug/br08328.html, save it as HTML ("Webpage, HTML only") as `data/approvals/<date>/kegg_br08328.html` (or pass `--kegg`) |
| Other (China, Korea, Russia, ...) | `approvals_manual.csv`, entered by hand | see "Manual approvals" below |
| ChEMBL | approval year (already loaded) | used for comparison |

Per approved drug it also records:
- `approval_type` - `full`, `conditional or accelerated only` (every approving regulator's first
  approval was FDA accelerated / EMA conditional / Health Canada NOC/c, not yet converted), or
  `full (conditional or accelerated elsewhere)`; `conditional_by` lists which regulators
- `current_status` - `marketed` (any regulator), `withdrawn or discontinued` (all known), or `unknown`;
  plus `fda_status`, `ema_status` (Drugs@FDA / Purple Book marketing status, EMA authorisation status)
- `withdrawal_reason` - `safety or effectiveness (US withdrawn list)`, `accelerated approval withdrawn
  (confirmatory trial)` (an FDA accelerated indication was withdrawn and the drug is no longer marketed
  in the US), or `reason unknown`
- `durable_approval` - false only if the drug was withdrawn for one of those two clinical reasons and
  is not marketed anywhere; withdrawals for commercial or unknown reasons still count as durable

Japan's dates come from KEGG because PMDA publishes its approvals only as PDFs. KEGG's list starts in the late
1990s, so older Japanese approvals may be missing (add them by hand if they matter). If it prints "rows
skipped - date columns weren't in the expected place", the page layout has changed - check the count.
Approvals are linked to
drugs through their active-ingredient names with the same matching as step 3 (salts → parent drug,
biosimilar suffixes like "-anns" removed). A drug approved only as part of a combination product
counts as approved (`first_single_agent_approval_date` shows whether it was also approved alone).

Downloads are saved under `data/approvals/<date>/` (one folder per run = a snapshot). If a download
fails, download that file in a browser and pass it with its option.

**Manual approvals (`approvals_manual.csv`).** Approvals by regulators we don't load (Japan, China, Korea,
Russia, ...) are invisible, so a drug approved only there looks like a failure. Add each one you find as a
row: `drug_name` (name or ChEMBL ID), `regulator`, `approval_date` (YYYY-MM-DD; YYYY-MM or YYYY accepted
and read as the first day), `source` (link), `note`. Rows starting with `#` are ignored. They are added
as approvals by "<regulator> (manual)", so manual entries are always visible in `regulators`, and the
date decides whether the drug counts as `yes` (approved after its first Phase 2) or is excluded (before).
A name that matches no drug prints a WARNING. The file is read from the folder you run from (`--manual`
for another path). It starts with suratadenoturev (Japan, 2026) and phencynonate (China, approximate
year - see its note). To find candidates, see `possible_missing_approvals.csv` from step 6.

Outputs in `output/approvals/`: `drug_approvals.csv` (per drug: first approval per regulator, all
regulators, refusals, ChEMBL's view), `approvals_unmatched.csv` (approved ingredient names that
matched no drug), `approvals_summary.txt` (including how often regulators and ChEMBL agree).

### Step 5 - trial results (`fetch_results.py`)

Fetches posted results from ClinicalTrials.gov for every finished (completed or terminated) Phase 2 or
Phase 3 trial where a cohort drug is the study drug, by trial ID in batches of 100. Raw pages are kept
in `data/results_snapshots/<date>/`; if it stops, run the same command again and it carries on. Each
trial gets `primary_result`:

| `primary_result` | Meaning |
|---|---|
| `met` | At least one primary outcome has a statistical analysis with p < 0.05 |
| `not_met` | Primary outcome analyses have p-values and none is < 0.05 |
| `no_test` | Results posted, but no p-value for a primary outcome (common for single-arm Phase 2) |
| `no_results` | No results posted |

Tables `trial_results` (per trial) and `trial_primary_analyses` (per analysis, with the raw p-value text);
report in `output/results/results_summary.txt`. Optional: without it, `build_labels.py` still runs, it
just has less "confirmed" evidence.

### Step 6 - labels (`build_labels.py`)

**The main label to predict is `trials_worked`** - did the trials work? "Yes" means the evidence was
strong enough to justify approval or further development.

| `trials_worked` | When |
|---|---|
| `yes` | Approved after its first Phase 2 and the approval held; or a Phase 3 met its primary endpoint (posted results), even if never filed |
| `no` | Approval withdrawn for safety / failed confirmation; a primary endpoint not met; trials stopped for efficacy or safety; refused by a regulator; or development stopped (inferred), **including a positive-but-modest Phase 2 followed by discontinuation** |
| blank | In progress, approved somewhere with no date we can check, or excluded - **leave out of training** |

`trials_worked_evidence` is `confirmed` (approval, posted results, a stated efficacy/safety stop, a
refusal) or `inferred` (development simply stopped); `trials_worked_reason` gives the case. You can
train on confirmed labels only, or weight them, to see how much the inferred ones matter.

**`success`** (secondary: did it reach market and stay there) is also kept:

| `success` | Meaning |
|---|---|
| `yes` | Approved by any regulator after its first Phase 2, and the approval held (`durable_approval`) |
| `no` | Never approved (failed in Phase 2, or got past Phase 2 but was never approved), or approved then withdrawn for safety / a failed confirmatory trial |
| blank | Still in progress, or excluded - **leave these out of training** |

`success_reason` says which case applies. Drugs approved straight from Phase 2 (common in oncology and
rare disease) count as `yes` if the approval held - a Phase 3 is not required. It is built from two
intermediate labels, at the drug level (all of a drug's trials count, whatever the disease):

| `phase2_label` | Rule |
|---|---|
| `advanced` | A Phase 3 (or Phase 2/3) trial started on/after its first Phase 2, or it was approved (`advanced_via` says which) |
| `failed` | Not advanced, nothing still running, and no trial activity for `--gap-years` (default 3) since its last trial ended |
| `in_progress` | Anything else - not counted as failure |

| `market_label` | Rule |
|---|---|
| `approved` | Approved by any regulator on/after its first Phase 2 (`regulators` lists which) |
| `not_approved` | Not approved, nothing still running, no activity for `--gap-years` |
| `in_progress` | Anything else |

Cohort: first Phase 2 in 2008-2019 (`--from-year`, `--to-year`), not already approved before it
(repurposed drugs), no Phase 3 before it. Others stay in the file as `excluded` with the reason.
Each stopped Phase 2 trial's reason is classified (efficacy, safety, enrollment, business, other) and
each drug gets a `primary_stop_reason`. Labels with a 2- and 5-year gap are included for comparison.

**What keeps a drug "in progress":** only industry-sponsored trials, by default. Academic and government
trials of a drug the company has shelved don't. Drugs that never had an industry trial use all their
trials (`activity_basis` says which). `--activity all` restores the old rule, and
`phase2_label_all_sponsors` always shows what the old rule gave.

Outputs in `output/labels/`: `drug_labels.csv`, `label_summary.txt` (counts, `trials_worked` by
evidence and reason, Phase 2→3 and market rates vs published figures, the activity-rule change, by
year and molecule type, gap sensitivity, stop reasons), `possible_missing_approvals.csv` ("no" drugs
where most trials ran only outside the US, EU/EEA and Canada - check these for approvals in Japan,
China, Korea etc. and add any to `approvals_manual.csv`. "Covered" countries are ones where a drug that
reached market would show up in our approval data: the US, Canada, the EU/EEA, Japan when PMDA dates are
loaded, and the UK, Switzerland, Australia, New Zealand and Israel, where approvals nearly always follow an
FDA or EMA one), `spot_check.csv` (sample to verify by hand -
fill in `your_check`), `trial_stop_reasons.csv`.

### Step 7 - compare with your review (`compare_spot_check.py`)

`spot_check_truth.csv` is the answer key made from your spot-check review: `truth` is `yes`, `no`,
`in_progress`, `yes_or_excluded` (approved outside our regulators - yes, excluded, or "date unknown" all
agree) or `unknown` (not scored). The script prints agreement, a key-vs-pipeline table, every
disagreement with the pipeline's reason, and the overall `trials_worked` rates; it also writes
`output/labels/spot_check_comparison.csv` and `.txt`. Rough bar to move on to features and modelling:
about 90% agreement on scored drugs, no `yes`/`no` swaps you can't explain, and a plausible yes rate.

## Steps 8-10 - features and modelling

Step 8 builds the feature table (`build_features.py`, checked by `tests/test_features.py`). Steps 9 and 10 are
one script, `train_model.py` (checked by `tests/test_train_model.py`). Results, the chosen settings and how to
add models are in [modelling.md](modelling.md).

Leakage rules the feature code follows: only trials that started by `first_p2_start` (`--window-days` widens
this, default 0); ACTUAL enrollment is dropped because terminated trials report small actual counts; ChEMBL
route flags and `first_in_class` are left out because they come from approved products.

### Step 8 - features (`build_features.py`)

- **One row per drug**, keyed by `chembl_id`, for drugs in the cohort.
- **Only information available on or before `first_p2_start`.** Leakage check for `test_features.py`: no
  feature may come from a trial that started after the drug's first Phase 2.
- **Never use as features:** anything about Phase 3, approvals, posted results, stop reasons, last activity,
  `market_label`, `success`, `chembl_max_phase`, `chembl_first_approval_year`.
- **Candidates:** molecule type and target class (ChEMBL); disease area of the first Phase 2 (MeSH terms);
  sponsor class and size; number of Phase 2 trials started in the first year; trial design (randomised,
  placebo-controlled, enrolment, number of sites and countries); whether Phase 1 trials were registered.

### Step 9 - model (`train_model.py`)

- **Training rows:** `trials_worked` = yes or no. Drop blanks (unknown, not failures) and drugs whose
  `activity_basis` = "all trials (no industry trials)" (mostly academic studies of substances).
- **Time split, not random:** train on first Phase 2 in 2008-2015, test on 2016-2019.
- **Leak-free features by default** (`--feature-set clean`): the drug database's target fields
  (`n_targets`, `target_type`, `action_type`) and `molecule_type` are left out. The database fills these in
  mostly after a drug is published or approved, so they partly encode the outcome (drugs with a target
  recorded: 39% yes vs 21% without; "Unknown" molecule type: 7% yes vs 35%). `--feature-set no_targets` and
  `full` put them back for sensitivity runs. The duplicate columns `sponsor_industry` and `had_p1_registered`
  are never used.
- **Models** (`MODELS`): overall and molecule-type base rates, logistic regression (L2), the main model,
  lasso (L1) logistic regression, and a shallow random forest as a check. Preprocessing is fit on training
  data only: one-hot categories, median-filled numbers with a was-missing flag, and scaling for logistic
  regression only.
- **Tuning** uses only the training years, with expanding windows: train on years before 2013, 2014 and
  2015 and validate on that year. The setting with the best mean validation AUPRC is refit on all of
  2008-2015 and scored once on the test years. The test years were looked at during early exploration,
  so do not tune on them further.

### Step 10 - evaluation (inside `train_model.py`)

- `metrics.csv` / `metrics.json`: test AUROC, AUPRC and Brier score for every model, with paired bootstrap
  95% CIs (`bootstrap_ci.csv`, including random forest minus lasso).
- **Confirmed labels only** (`trials_worked_evidence` = confirmed): scored on confirmed test drugs, and
  retrained on confirmed labels (in `metrics.json`).
- `calibration.png` and `permutation_importance.png` (lasso, validation year 2015) go to `--figures`
  (`output/figures/` for the main run); `permutation_importance.csv`, logistic coefficients and
  `cv_scores.csv` (every tuning setting) stay in `--out`. `leak_cost_chart.py` draws `leak_cost.png`.
- **Sensitivity checks:** `--feature-set no_targets` / `full` (cost of the leak), `--drop-unknown-type`
  (disclosed-type subgroup), `--confirmed-only` (inferred "no" labels left out), and the 2- and 5-year
  inactivity gaps (rebuild the labels with `build_labels.py --gap-years 2 --out output/labels_gap2`, and 5, then pass them as `--labels`).
- Later: drug x disease labels would fix multi-program drugs like dactolisib.

## Intentional choices in the labels (and their limits)

These are judgment calls, not facts in the data. Each can be changed; most have a column or option
that lets you check or redo it.

**What counts as one drug**
- **Salts, esters and duplicate ChEMBL entries are merged into one drug** (FDA "active moiety" idea;
  `drug_merges.py`). Enantiomers, antibody-drug conjugates vs the bare antibody, and radiolabelled vs
  unlabelled versions are kept apart. Override with `drug_merges_manual.csv`.
- **Labels are per drug, not per drug x disease.** All of a drug's trials count, whatever the disease, so a
  drug that failed in one disease but advanced in another is "advanced".

**Which drugs are labelled**
- **Cohort: first Phase 2 in 2008-2019** (`--from-year`, `--to-year`). Earlier registry coverage is thin;
  later drugs haven't had time to reach an outcome.
- **Excluded:** drugs already approved before their first Phase 2 (repurposed), and drugs with a Phase 3
  before their first Phase 2.

**Phase 2 outcome (`phase2_label`)**
- **Failure is inferred from absence** - no later-phase trial, no approval, nothing running, and
  **3 years** (`--gap-years`) since the last trial ended. No source records "this drug failed".
  Labels for 2- and 5-year gaps are included to show how much this choice matters.
- **A Phase 2/3 trial counts as reaching Phase 3** (`advanced_via` = "phase 2/3 trial only" lets you
  treat these differently).
- **Stop reasons describe, they don't decide.** A drug can fail with all its trials "completed".
- Known ways a drug is wrongly labelled "failed": its Phase 3 isn't on ClinicalTrials.gov (e.g. EU- or
  Asia-only registries) or used a name we couldn't match; the drug is split across two ChEMBL entries;
  it was licensed to another company under a new code.

**Approval (`market_label`, `regulators`)**
- **Approval by any regulator counts** (FDA, EMA, Health Canada and Japan's PMDA loaded; China, Korea, Russia
  and others only through `approvals_manual.csv`).
- **Approvals elsewhere are added by hand** in `approvals_manual.csv`, only for drugs someone looked up.
  This is a correction list, not coverage of those regulators: other drugs approved only in Japan or China
  are still labelled `no`. `possible_missing_approvals.csv` shows where that is most likely.
- **Approval without a Phase 3 counts** - common for accelerated / conditional approvals in oncology and
  rare disease.
- **Approval as part of a combination product counts** (`first_single_agent_approval_date` shows
  whether it was also approved alone).
- **Generic and biosimilar approvals are included** when finding a drug's first approval date; they
  normally come after the original, so they rarely change it.
- **If no regulator data is loaded for a drug, ChEMBL's approval year is used** (`approval_source` =
  "ChEMBL only").

**Durability and withdrawals (`durable_approval`, `withdrawal_reason`)**
- **Only two withdrawal reasons are identified, both clinical, from sources that state them:**
  (1) the drug is on the US list of drugs withdrawn for safety or effectiveness (21 CFR 216.24);
  (2) an FDA accelerated approval was withdrawn (confirmatory trial did not verify benefit) and the drug
  is no longer marketed in the US.
- **Every other withdrawal or discontinuation is "reason unknown" and still counts as a durable approval.**
  This group includes commercial withdrawals (low sales, portfolio decisions), but it can also contain
  clinical withdrawals the two sources miss: the US list is short (~85 entries, mostly older drugs) and
  EMA's data gives no withdrawal reason. This choice can **overstate success** slightly. To be strict,
  treat drugs with `withdrawal_reason` = "reason unknown" as `no`.
- **A withdrawal only counts against the drug if it is no longer marketed anywhere** we have data for
  (a drug withdrawn in the US but still authorised in the EU stays durable).
- **Conditional / accelerated approvals still awaiting confirmation count as approved**
  (`approval_type` = "conditional or accelerated only" flags them).
- **FDA's accelerated-approval pages mostly cover oncology**, so accelerated approvals in other
  diseases are not all flagged.
- **When durability is unknown** (e.g. a ChEMBL-only approval), the approval counts as durable.

**Activity: industry trials only**
- **Only industry-sponsored trials keep a drug "in progress"** (and set its last activity date). Academic
  groups often keep testing a drug years after the company dropped it; those trials say little about
  whether the drug's own trials worked. Drugs with no industry trials at all (academic compounds, NIH
  antibodies) fall back to all trials. `--activity all` and `phase2_label_all_sponsors` show the old rule.

**Approvals we can't date**
- **ChEMBL max phase 4 with no approval year and no regulator record** (typically Japan, China, Russia /
  Ukraine) becomes `market_label` = "approved (date unknown)" and `trials_worked` / `success` blank. We
  can't tell whether it was approved before or after its Phase 2, so it's left out rather than guessed.
- **A regulator approval dated before the first Phase 2 excludes the drug**, like ChEMBL's year already did.

**Did the trials work (`trials_worked`)**
- **"Worked" means good enough to justify approval or further development**, not just p < 0.05 somewhere.
  So a Phase 2 with modest efficacy that the company then discontinued is `no` (inferred), and a Phase 3
  that met its endpoint but was never filed (e.g. PAC-14028) is `yes`.
- **A primary endpoint is "met" if any primary analysis has p < 0.05.** Limits: significant can still be too
  small to matter; with several primary endpoints one is enough; the analysis may compare arms that
  don't isolate the drug. Phase 2 "met" alone never makes `yes` - the drug also has to move on.
- **Silent stops are `no` (inferred)**, the same inference as `phase2_label` = failed. Business-reason stops
  are also `no` (inferred): we can't tell a strategic stop from a quiet efficacy failure.
- **Priority when evidence conflicts:** approval > Phase 3 met > Phase 3 failed > Phase 2 failed > inferred.
  A drug approved after failing one trial is `yes`.
- **Still drug level, not drug x disease** (e.g. dactolisib): one success anywhere makes it `yes`.

**Final label (`success`)**
- `yes` = approved after the first Phase 2 and the approval is durable (as defined above); `no` = never
  approved, or approval withdrawn for one of the two identified clinical reasons; blank = in progress or
  excluded, which should be **left out of training**, not treated as `no`.

## How matching works

1. **Study drug vs. not.** Only Drug/Biological interventions in interventional trials. Each gets an
   `arm_role` from the trial's arm links:
   `experimental`, `background` (in both experimental and comparator arms, e.g. standard chemo in an
   add-on design), `comparator`, `placebo` (name contains placebo/vehicle/sham - this also catches
   "placebo to match X"), `unlinked` (old records with no arm links), `other`.
   `is_study_drug` = experimental, unlinked or other. Change this in `build_drug_interventions` if
   you want a different rule.
2. **ChEMBL trial references.** ChEMBL's drug indications cite NCT IDs directly; these links are
   used as-is (`via_chembl_ref`).
3. **Name matching.** Each intervention name and "other name" is expanded into candidate keys
   (synonyms in (parentheses) or [brackets], dose and formulation stripped, formulation prefixes such
   as nab-/liposomal removed, combinations split on + / , and ...), lowercased with punctuation
   removed (`ABC-123`, `abc 123`, `ABC123` all → `abc123`), and matched against ChEMBL synonyms,
   preferred names and ChEMBL IDs.
   - **Aliases:** the `ALIASES` dictionary at the top of `match_drugs.py` expands abbreviations
     (5-FU, S-1, G-CSF), chemotherapy regimens (FOLFOX, XELOX, R-CHOP → their component drugs) and a
     few well-known code names (LCZ696, CPX-351). Add entries as you review the unmatched report.
   - **Ambiguous names:** when a name points to several ChEMBL molecules, it is used only if there
     is a clear winner, checked in this order:
     1. the molecule whose preferred name *is* that name ("ketamine" → KETAMINE, not ESKETAMINE);
     2. the base drug, when the others are only its salt/ester forms (brand "Decadron" →
        DEXAMETHASONE, not DEXAMETHASONE PHOSPHORIC ACID). Conjugates and prodrugs with a different
        name are not salt forms, so Kadcyla (trastuzumab emtansine) and Emend stay ambiguous;
     3. the molecule with the highest max phase.

     True ties are dropped. `ambiguous_keys.csv` lists every case with its status
     (`resolved_by_name`, `resolved_by_salt_form`, `resolved_by_phase`, `still_ambiguous`).
     `n_interventions_depending_on_it` is how many trial drugs match *only* because of that name;
     `n_interventions_hit` also counts ones that match anyway through another name
     (e.g. "Decadron (dexamethasone)"), so it overstates the impact.
4. **Salts → parents.** All matches are rolled up to the ChEMBL parent molecule
   (imatinib mesylate → imatinib).
5. **Duplicate entries → one drug** (`drug_merges.py`). ChEMBL sometimes keeps two parent entries for
   one drug. Left apart, a drug whose Phase 2 was registered under its code and Phase 3 under its
   name would look like a Phase 2 failure. Merged automatically:
   - salt/ester forms kept as separate parents (ABIRATERONE ACETATE → ABIRATERONE), following the
     FDA "active moiety" definition;
   - the same name formatted differently (LY-2940094 / LY2940094);
   - a company-code entry whose code is listed as a synonym of a named drug (IMC-GP100 → TEBENTAFUSP).

   Never merged automatically: antibody-drug conjugates vs the bare antibody, radiolabelled vs
   unlabelled, enantiomers (esketamine vs ketamine). A merged drug keeps the highest phase and
   earliest approval year of its entries. Outputs: `drug_merges.csv` (every merged drug and its
   entries) and `drug_merge_review.csv` (pairs that share a name but were *not* merged, most-used
   first, with the reason). To override, put `merge` or `separate` rows in `drug_merges_manual.csv`
   in the folder you run `match_drugs.py` from. A starter file with reviewed pairs is included
   (N-803, mecobalamin/methylcobalamin, Apomab/drozitumab, …) - check its notes. Format:
   `drug_merges_manual.example.csv`. `--no-merges` switches merging off.

## Known limitations (read before modelling)

- **This is molecule-level, not molecule × indication.** A drug with a Phase 2 in one disease and a
  Phase 3 in another shows `has_any_p3 = true`. Indication-level programs are the next step
  (MeSH terms from `aact_browse_conditions` + ChEMBL drug indications).
- **Repurposed drugs are in the cohort.** `approved_before_p2_entry` flags drugs already approved
  before their first registered Phase 2 (e.g. metformin trials in cancer). You'll usually want to
  exclude these or model them separately.
- **Code-name compounds from small biotechs** are often missing from ChEMBL. Expect lower match rates
  for non-industry and recent trials; `unmatched_interventions.csv` shows where.
- **`chembl_max_phase = 4` is not a label.** It means approved somewhere, for something, per ChEMBL; use
  `trials_worked` / `success` from step 6.
- **Dates are registry start dates**, which are sometimes anticipated dates later revised.

## Tests

The tests check that the code works on your machine **before** it touches your real data. Each one
builds a tiny made-up dataset in a temporary folder (deleted afterwards), runs the real code on it, and
checks the answers. They never read or change `data/` or `output/`, and need no internet.

**Why run them first:** a missing package, a file in the wrong folder or a library version difference
fails here in seconds instead of partway through a long run. And if the tests pass but a real run fails,
the code is fine and something about the real files is different (e.g. a changed column name) - which
narrows the problem down. Run them after installing, and again whenever you replace code files.
They're optional: the pipeline runs without them.

| Test | What it checks | Run time |
|---|---|---|
| `tests/test_matching_rules.py` | Drug-name cleaning (doses, brackets, formulation prefixes, abbreviations, regimens), ambiguous-name resolution (exact name > base drug over salt > highest phase), duplicate-drug merges and what must never merge (enantiomers, conjugates, radiolabels), manual overrides | seconds |
| `tests/test_labels.py` | Each labelling rule on 16 made-up drugs: advanced via Phase 3 / Phase 2/3 / approval, failed (incl. stop reasons: futility → efficacy, toxicity → safety), in progress (running or too recent), each exclusion (incl. a regulator approval before Phase 2), gap sensitivity, refusals not counted as approvals, withdrawn approvals turning `success` to `no`, the industry-only activity rule, approvals with no date, every `trials_worked` case, the possible-missing-approvals list, and the spot-check comparison | seconds |
| `tests/test_approvals.py` | Matching → approvals → labels end to end, with a small file in each regulator's format: Drugs@FDA (incl. marketing status), Purple Book (two-section layout, biosimilar suffixes), EMA (title rows, veterinary rows skipped, refusals, conditional flag), Health Canada (no header, supplements skipped), FDA accelerated-approval pages, the US withdrawn list, the KEGG page (Japan dates only, JAN salt / hydrate names, typo dates skipped), manual approvals (by name or ChEMBL ID, year- or month-only dates, a warning for unknown names) | ~30 s |
| `tests/test_results.py` | Trial results: p-value parsing (`<0.001`, `0,02`, `≤`), met / not met / no test / no results (secondary outcomes ignored), fetching by trial ID from a fake server with field-selection fallback, resume without refetching | seconds |
| `tests/test_api_fetch.py` | Fetching from ClinicalTrials.gov against a fake local server: paging, retry after rate limiting, fallback when field selection is rejected | ~30 s |
| `tests/test_chembl_api.py` | Fetching from ChEMBL with the official client against a fake server: chunked paging, retries, resume from cache, and stopping safely if a filter is ignored | ~1 min |
| `tests/test_features.py` | Feature table on a tiny database: trials after the first Phase 2 never count, actual enrollment is dropped | seconds |
| `tests/test_train_model.py` | Time split, tuning windows that never see the 2016-2019 test years, duplicate columns left out, one tune-and-score pass, paired bootstrap | seconds |

Each ends with `ALL CHECKS PASSED`. If one fails, it stops with the check that didn't match - send
that message. The tests find the scripts automatically, whether `scripts/` sits next to `tests/` (the
layout above) or the tests sit inside the scripts folder.

---

## Alternative: AACT zip instead of step 1 (not needed for the steps above)

Only if the ClinicalTrials.gov API doesn't work for you. Download the *Flat Text Files* zip
(pipe-delimited, e.g. `20250903_export_ctgov.zip`, not the PostgreSQL dump) from
https://aact.ctti-clinicaltrials.org/downloads, then:

```bash
python scripts/load_data.py --aact-zip data/20250903_export_ctgov.zip --db data/trials.duckdb
```

It produces the same `aact_*` tables, so steps 2-3 are unchanged. It prints row counts per table;
rows the reader couldn't parse are kept in `rej_<table>`.

There is no ChEMBL download step any more - always use `fetch_chembl_api.py` (step 2).
(`load_data.py --chembl-db` can still read a ChEMBL SQLite file if you already have one, and the
tests use it with a tiny synthetic file, but you don't need it.)

## Licences

ChEMBL is CC BY-SA 3.0 - cite the release. KEGG is free for academic use under its own licence
(https://www.kegg.jp/kegg/legal.html) - cite KEGG if you use the PMDA dates. ClinicalTrials.gov / AACT data are subject to
ClinicalTrials.gov terms and conditions.
