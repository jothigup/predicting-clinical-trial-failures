#!/usr/bin/env python3
"""Steps 9-10: tune, train and evaluate models for trials_worked with a time split.

    python scripts/train_model.py --features output/features/drug_features.csv \
        --out output/evaluation/main --figures output/figures --save-predictions

Without --features only the base rates run (they need nothing but the labels file).

Training set:
  * trials_worked is yes or no (blanks are unknown, not failures)
  * activity_basis is "industry trials" (drops drugs studied only in academic trials, on purpose)
  * train = first Phase 2 in 2008-2015, test = 2016-2019 (a random split overstates performance)

Leakage: the drug database's target fields (number of targets, target type, action type) and molecule type
are today's annotations, filled in mostly after a drug is published or approved, so they partly encode the
outcome. The default feature set "clean" leaves them out; --feature-set no_targets / full put them back for
the "cost of the leak" sensitivity runs, and clean_no_sites also drops the site and country counts.

Pipeline (decisions in docs/modelling.md):
  * Preprocessing is fit on training data only: one-hot categoricals (missing kept as its own category),
    median-imputed numbers plus a was-missing flag, scaling for logistic regression only.
  * Tuning uses only 2008-2015, with expanding time windows: train on years before Y, validate on Y, for Y
    in VAL_YEARS. The setting with the best mean validation AUPRC is refit on all of 2008-2015 and scored
    once on 2016-2019.
  * MAIN model: lasso (L1) logistic regression, fixed before any test results. CHECK model, compared with
    it in the bootstrap and on the charts: TabPFN v2. Also run: base rates, L2 logistic regression, random
    forest, gradient boosting, and stacking / averaging ensembles of four of them.
  * Reports test AUROC / AUPRC / Brier with paired bootstrap 95% CIs, a calibration plot, permutation
    importance of the main model on the last validation year, and logistic coefficients.

Models live in MODELS: name -> (factory(cat, num), hyperparameter grid). A model added there gets the same
tuning, split, metrics and checks.
"""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TRAIN_YEARS = (2008, 2015)
TEST_YEARS = (2016, 2019)
VAL_YEARS = (2013, 2014, 2015)   # expanding windows: train on years < Y, validate on Y
N_BOOT = 2000
SEED = 0
MAIN, CHECK = "logistic_l1", "tabpfn"
# never features: ids, the outcome, the calendar (handled by the time split), and exact duplicates
# (sponsor_industry == sponsor_class INDUSTRY; had_p1_registered == n_p1_before_p2 > 0)
DROP = {"chembl_id", "first_p2_year", "y", "trials_worked_evidence", "sponsor_industry", "had_p1_registered"}
TARGET_FIELDS = {"n_targets", "target_type", "action_type"}
FEATURE_SETS = {   # extra columns left out of the model, on top of DROP
    "clean": TARGET_FIELDS | {"molecule_type"},   # default: no annotations filled in after the fact
    "no_targets": TARGET_FIELDS,                  # sensitivity: molecule type kept
    "full": set(),                                # optimistic upper bound: everything (leaky)
    # sensitivity: site and country counts come from the trial's FINAL registered lists, so a trial that went
    # well and kept adding sites may look bigger than it was at Phase 2 entry (possible leak)
    "clean_no_sites": TARGET_FIELDS | {"molecule_type", "n_sites_max", "n_countries_max"},
}

LABELS = {   # plain-language names for the importance chart
    "molecule_type": "Molecule type", "action_type": "How the drug acts on its target",
    "target_type": "Target type", "n_targets": "Number of targets", "disease_area": "Disease area",
    "n_disease_areas": "Number of disease areas", "sponsor_class": "Sponsor type",
    "sponsor_prior_trials": "Sponsor's prior trials", "n_p1_before_p2": "Phase 1 trials before Phase 2",
    "n_p2_trials_early": "Phase 2 trials at entry", "early_p2_is_p2_3": "Entry trial is Phase 2/3",
    "any_randomized": "Randomized entry trial", "any_blinded": "Blinded entry trial",
    "any_placebo_arm": "Placebo arm", "enrollment_planned_max": "Planned enrollment",
    "n_sites_max": "Number of trial sites", "n_countries_max": "Number of countries",
    "pi_named": "Investigator named", "pi_prior_trials_max": "Investigator's prior trials",
    "pi_first_timer": "First-time investigator", "mw_freebase": "Molecular weight",
    "alogp": "Fat solubility (logP)", "psa": "Polar surface area", "hba": "H-bond acceptors",
    "hbd": "H-bond donors", "num_ro5_violations": "Rule-of-5 violations", "qed_weighted": "Drug-likeness (QED)",
}
MODEL_LABELS = {"logistic_l1": "Lasso logistic regression", "random_forest": "Random forest",
                "logistic_l2": "Logistic regression (L2)", "hist_gradient_boosting": "Gradient boosting",
                "tabpfn": "TabPFN v2", "stacking": "Stacking ensemble",
                "soft_voting": "Averaging ensemble"}


def load(labels: Path, features: Path | None, drop_unknown_type: bool = False,
         confirmed_only: bool = False) -> pd.DataFrame:
    lab = pd.read_csv(labels)
    if drop_unknown_type:   # subgroup: drugs whose molecule type was disclosed
        lab = lab[lab["molecule_type"].fillna("Unknown").ne("Unknown")]
    if confirmed_only:      # label-noise check: leave out "no" labels inferred from inactivity
        lab = lab[lab["trials_worked_evidence"].eq("confirmed")]
    lab = lab[lab["exclusion_reason"].isna()
              & lab["trials_worked"].isin(["yes", "no"])
              & lab["activity_basis"].eq("industry trials")].copy()
    lab["y"] = lab["trials_worked"].eq("yes").astype(int)
    keep = ["chembl_id", "first_p2_year", "y", "trials_worked_evidence", "molecule_type"]
    if features is None:
        return lab[keep]
    feat = pd.read_csv(features).drop(columns=["first_p2_year", "molecule_type"], errors="ignore")
    return lab[keep].merge(feat, on="chembl_id", how="left")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Text and true/false columns become plain strings ("missing" for blanks) so one-hot encoding works."""
    for c in df.columns:
        if c in DROP:
            continue
        if df[c].dtype == bool or not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object).where(df[c].notna(), "missing").astype(str)
    return df


def split(df: pd.DataFrame):
    yr = df["first_p2_year"]
    return df[yr.between(*TRAIN_YEARS)], df[yr.between(*TEST_YEARS)]


def time_folds(years: pd.Series):
    """Expanding windows inside the training years: (train positions, validation positions) per VAL_YEAR."""
    y = years.to_numpy()
    assert y.max() <= TRAIN_YEARS[1], "tuning must only see training years"
    return [(np.where(y < v)[0], np.where(y == v)[0]) for v in VAL_YEARS]


def feature_cols(df: pd.DataFrame, feature_set: str = "clean"):
    """Model columns: everything except DROP and the feature set's left-out columns."""
    cols = [c for c in df.columns if c not in DROP | FEATURE_SETS[feature_set]]
    cat = [c for c in cols if df[c].dtype == bool or not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in cols if c not in cat]
    return cat, num


def preprocess(cat, num, scale: bool):
    steps = [("imp", SimpleImputer(strategy="median", add_indicator=True))]
    if scale:
        steps.append(("sc", StandardScaler()))
    return ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), cat),
        ("num", Pipeline(steps), num),
    ])   # columns not listed (e.g. molecule_type in the clean set) are dropped here


def logistic(cat, num, l1_ratio):
    clf = (LogisticRegression(l1_ratio=1, solver="liblinear", max_iter=5000) if l1_ratio
           else LogisticRegression(max_iter=5000))
    return Pipeline([("pre", preprocess(cat, num, scale=True)), ("clf", clf)])


def random_forest(cat, num):
    """Shallow forest: depth and leaf size limited against overfitting ~1,300 drugs."""
    return Pipeline([("pre", preprocess(cat, num, scale=False)),
                     ("clf", RandomForestClassifier(n_estimators=500, min_samples_leaf=20, random_state=SEED,
                                                    n_jobs=-1))])


def hist_gradient_boosting(cat, num):
    """Gradient boosting (scikit-learn's LightGBM-style version). Leaf size fixed at 20 like the forest;
    depth and learning rate are tuned. Trees don't need scaling."""
    return Pipeline([("pre", preprocess(cat, num, scale=False)),
                     ("clf", HistGradientBoostingClassifier(max_iter=300, min_samples_leaf=20,
                                                            random_state=SEED))])


def tabpfn(cat, num):
    """TabPFN v2: a transformer pretrained on synthetic tables only (so it knows nothing about real drugs),
    built for small data and used without tuning. v2 has open weights, so no licence or account is needed.
    device="auto" uses the Apple Silicon or CUDA GPU where there is one. On CPU, v2 is rated for up to
    1,000 training rows and the final refit has ~1,300, so ignore_pretraining_limits lets CPU-only
    machines run it (GPU machines are not affected). Imported here so the other models still run
    without tabpfn installed."""
    from tabpfn import TabPFNClassifier
    from tabpfn.constants import ModelVersion
    clf = TabPFNClassifier.create_default_for_version(ModelVersion.V2, device="auto", random_state=SEED,
                                                      ignore_pretraining_limits=True)
    return Pipeline([("pre", preprocess(cat, num, scale=False)), ("clf", clf)])


def ensemble_members(cat, num):
    """The members shared by both ensembles: one per model family, each with its own preprocessing.

    Members are picked by family, not by test score: linear (lasso), bagged trees (random forest),
    boosted trees (gradient boosting) and a pretrained model (TabPFN) make different kinds of mistakes,
    which is what an ensemble needs. Logistic L2 is left out (near-copy of lasso), and so are the base rates.
    Each member is fixed at the setting it won in its own validation tuning (cv_scores.csv); update these
    if those grids change."""
    return [
        ("lasso", logistic(cat, num, 1).set_params(clf__C=1)),
        ("random_forest", random_forest(cat, num).set_params(clf__max_depth=5, clf__max_features=0.5)),
        ("gradient_boosting", hist_gradient_boosting(cat, num).set_params(clf__max_depth=2,
                                                                          clf__learning_rate=0.01)),
        ("tabpfn", tabpfn(cat, num)),
    ]


def stacking(cat, num):
    """Stacking ensemble: a logistic regression on top learns how much to trust each member's probability.

    The top model is trained on out-of-fold predictions (5 shuffled folds inside the training data) so it
    never sees a member's prediction on rows that member was trained on. These inner folds only ever split
    the data the outer loop passes in, so the time split and the test years are untouched."""
    return StackingClassifier(ensemble_members(cat, num), final_estimator=LogisticRegression(max_iter=5000),
                              cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                              stack_method="predict_proba")


def soft_voting(cat, num):
    """Averaging ensemble: the plain mean of the members' probabilities, with equal weights.
    Nothing is learned on top, so unlike stacking there is nothing extra to overfit on ~1,300 drugs."""
    return VotingClassifier(ensemble_members(cat, num), voting="soft")


class BaseRate:
    """Training-set yes rate, overall or per molecule type. The bar every model must beat."""

    def __init__(self, by_type: bool):
        self.by_type = by_type

    def get_params(self, deep=False):
        return {"by_type": self.by_type}

    def set_params(self, **_):
        return self

    def _key(self, X):
        return X["molecule_type"].fillna("missing").values if self.by_type else np.zeros(len(X))

    def fit(self, X, y):
        d = pd.DataFrame({"t": self._key(X), "y": np.asarray(y)})
        self.rate_, self.overall_ = d.groupby("t")["y"].mean().to_dict(), d["y"].mean()
        return self

    def predict_proba(self, X):
        p = pd.Series(self._key(X)).map(self.rate_).fillna(self.overall_).to_numpy(dtype=float)
        return np.column_stack([1 - p, p])


C_GRID = [0.01, 0.1, 1, 10]
MODELS = {
    "base_rate_overall": (lambda cat, num: BaseRate(by_type=False), {}),
    "base_rate_by_molecule_type": (lambda cat, num: BaseRate(by_type=True), {}),   # reference (uses molecule type)
    "logistic_l2": (lambda cat, num: logistic(cat, num, 0), {"clf__C": C_GRID}),
    "logistic_l1": (lambda cat, num: logistic(cat, num, 1), {"clf__C": C_GRID}),   # main model
    "random_forest": (random_forest, {"clf__max_depth": [3, 5], "clf__max_features": ["sqrt", 0.5]}),
    "hist_gradient_boosting": (hist_gradient_boosting,
                              {"clf__max_depth": [1, 2, 3], "clf__learning_rate": [0.01, 0.03]}),
    "tabpfn": (tabpfn, {}),   # no grid: TabPFN is meant to be used untuned
    "stacking": (stacking, {}),   # members fixed at their validation winners; see ensemble_members()
    "soft_voting": (soft_voting, {}),   # same members, probabilities simply averaged
}


def grid(params: dict):
    keys = list(params)
    return [dict(zip(keys, v)) for v in product(*params.values())] or [{}]


def tune(name, tr, X_in, cat, num):
    """Mean validation AUPRC of every grid setting over the expanding windows; returns best setting + table."""
    factory, params = MODELS[name]
    folds = time_folds(tr["first_p2_year"])
    rows = []
    for setting in grid(params):
        scores = []
        for i_tr, i_va in folds:
            m = clone(factory(cat, num)).set_params(**setting) if setting else factory(cat, num)
            m.fit(tr[X_in].iloc[i_tr], tr["y"].iloc[i_tr])
            p = m.predict_proba(tr[X_in].iloc[i_va])[:, 1]
            scores.append(average_precision_score(tr["y"].iloc[i_va], p))
        rows.append({"model": name, "setting": json.dumps(setting),
                     **{f"auprc_{v}": round(s, 3) for v, s in zip(VAL_YEARS, scores)},
                     "mean_auprc": round(float(np.mean(scores)), 4)})
    table = pd.DataFrame(rows)
    return json.loads(table.loc[table["mean_auprc"].idxmax(), "setting"]), table


def fit(name, setting, X, y, cat, num):
    m = MODELS[name][0](cat, num)
    return (m.set_params(**setting) if setting else m).fit(X, y)


def metrics(y, p) -> dict:
    out = {"n": int(len(y)), "yes_rate": round(float(np.mean(y)), 3)}
    if len(set(y)) > 1:
        out |= {"auroc": round(roc_auc_score(y, p), 3), "auprc": round(average_precision_score(y, p), 3)}
    out["brier"] = round(brier_score_loss(y, p), 3)
    return out


def bootstrap(y, preds: dict, ref=MAIN, other=CHECK):
    """Paired bootstrap over test drugs: 95% CI per model and for other minus ref."""
    rng = np.random.default_rng(SEED)
    draws = {k: [] for k in list(preds) + ["diff"]}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        s = {k: (roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i])) for k, p in preds.items()}
        for k in preds:
            draws[k].append(s[k])
        if other in s and ref in s:
            draws["diff"].append(np.subtract(s[other], s[ref]))
    rows = []
    for k, d in draws.items():
        if not d:
            continue
        lo, hi = np.percentile(np.array(d), [2.5, 97.5], axis=0)
        rows.append({"model": f"{other} - {ref}" if k == "diff" else k,
                     "auroc_lo": round(lo[0], 3), "auroc_hi": round(hi[0], 3),
                     "auprc_lo": round(lo[1], 3), "auprc_hi": round(hi[1], 3)})
    return pd.DataFrame(rows)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_calibration(y, preds: dict, path: Path):
    from sklearn.calibration import calibration_curve
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--", label="Perfectly calibrated")
    for name in (MAIN, CHECK):
        if name in preds:
            obs, pred = calibration_curve(y, preds[name], n_bins=8, strategy="quantile")
            ax.plot(pred, obs, marker="o", lw=2, label=MODEL_LABELS[name])
    ax.set(xlabel="Predicted chance the trials worked", ylabel="Share that actually worked",
           title="Calibration on 2016-2019 test drugs", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def importance(name, tr, X_in, X_cols, cat, num, setting, out: Path, fig_dir: Path):
    """Permutation importance (drop in AUPRC) on the last validation year, model trained on earlier years.
    The raw input columns are shuffled (before preprocessing), so the result is comparable across models.
    The main model writes permutation_importance.csv/.png; any other model adds its name to the file names.
    TabPFN predicts by reading its training rows on every call, so it gets fewer repeats and runs on one
    process (several processes would fight over the GPU)."""
    slow = name in ("tabpfn", "stacking", "soft_voting")
    i_tr, i_va = time_folds(tr["first_p2_year"])[-1]
    m = fit(name, setting, tr[X_in].iloc[i_tr], tr["y"].iloc[i_tr], cat, num)
    r = permutation_importance(m, tr[X_in].iloc[i_va], tr["y"].iloc[i_va], scoring="average_precision",
                               n_repeats=10 if slow else 30, random_state=SEED, n_jobs=1 if slow else -1)
    imp = pd.DataFrame({"feature": X_in, "label": [LABELS.get(c, c) for c in X_in],
                        "auprc_drop": r.importances_mean.round(4), "sd": r.importances_std.round(4)})
    imp = imp[imp["feature"].isin(X_cols)].sort_values("auprc_drop", ascending=False).head(15)
    stem = "permutation_importance" if name == MAIN else f"permutation_importance_{name}"
    imp.to_csv(out / f"{stem}.csv", index=False)
    plt = _plt()
    d = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(d["label"], d["auprc_drop"], xerr=d["sd"], color="#3b6ea8", ecolor="grey", capsize=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Drop in AUPRC when the feature is shuffled",
           title=f"What the {MODEL_LABELS[name].lower()} relies on\n"
                 f"(features shuffled on {VAL_YEARS[-1]} validation drugs)")
    fig.tight_layout()
    fig.savefig(fig_dir / f"{stem}.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="output/labels/drug_labels.csv", type=Path)
    ap.add_argument("--features", default=None, type=Path)
    ap.add_argument("--out", default="output/evaluation/main", type=Path, help="folder for metrics and tables")
    ap.add_argument("--figures", default=None, type=Path, help="folder for the PNG charts (default: --out)")
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--feature-set", choices=list(FEATURE_SETS), default="clean",
                    help="clean (default): no after-the-fact annotations; no_targets: keep molecule type; "
                         "full: everything (leaky upper bound)")
    ap.add_argument("--drop-unknown-type", action="store_true",
                    help="subgroup: only drugs whose molecule type was disclosed")
    ap.add_argument("--confirmed-only", action="store_true",
                    help="label-noise check: train and test only on confirmed labels")
    ap.add_argument("--save-predictions", action="store_true",
                    help="write predictions.csv: one row per test drug with its label, disease area, sponsor "
                         "type and every model's predicted probability (for error analysis)")
    ap.add_argument("--check-importance", action="store_true",
                    help=f"also compute permutation importance for the CHECK model ({CHECK}), to compare with "
                         f"the main model; slow for TabPFN (several minutes)")
    a = ap.parse_args()

    df = clean(load(a.labels, a.features, a.drop_unknown_type, a.confirmed_only))
    if a.features is None:   # no feature table: only the base rates can run
        a.models = [m for m in a.models if m.startswith("base_rate")]
    a.out.mkdir(parents=True, exist_ok=True)
    fig_dir = a.figures or a.out
    fig_dir.mkdir(parents=True, exist_ok=True)
    tr, te = split(df)
    cat, num = feature_cols(df, a.feature_set)
    X_cols = cat + num
    X_in = X_cols + ([] if "molecule_type" in X_cols else ["molecule_type"])   # base rate by type needs it
    y_te = te["y"].to_numpy()
    conf = te["trials_worked_evidence"].eq("confirmed").to_numpy()
    trc = tr[tr["trials_worked_evidence"].eq("confirmed")]

    rows, all_res, cv_tables, preds = [], [], [], {}
    for name in a.models:
        setting, table = tune(name, tr, X_in, cat, num)
        cv_tables.append(table)
        model = fit(name, setting, tr[X_in], tr["y"], cat, num)   # frozen: refit on all of 2008-2015
        p = model.predict_proba(te[X_in])[:, 1]
        preds[name] = p
        res = {"model": name, "setting": setting, "train_n": len(tr), "feature_set": a.feature_set,
               "test": metrics(y_te, p), "test_confirmed_only": metrics(y_te[conf], p[conf])}
        if trc["y"].nunique() > 1 and not a.confirmed_only:   # retrain on confirmed labels only
            mc = fit(name, setting, trc[X_in], trc["y"], cat, num)
            res["trained_confirmed_only"] = metrics(y_te[conf], mc.predict_proba(te[X_in])[conf, 1])
        all_res.append(res)
        rows.append({"model": name, "setting": json.dumps(setting),
                     **{f"test_{k}": v for k, v in res["test"].items()},
                     **{f"confirmed_{k}": v for k, v in res["test_confirmed_only"].items()}})
        if name.startswith("logistic"):
            names = model.named_steps["pre"].get_feature_names_out()
            pd.Series(model.named_steps["clf"].coef_[0], index=names).sort_values().rename("coef") \
              .to_csv(a.out / f"{name}_coefficients.csv")
        if a.features is not None and (name == MAIN or (name == CHECK and a.check_importance)):
            importance(name, tr, X_in, X_cols, cat, num, setting, a.out, fig_dir)

    table = pd.DataFrame(rows)
    boot = bootstrap(y_te, preds)
    table = table.merge(boot, on="model", how="left")
    table.to_csv(a.out / "metrics.csv", index=False)
    boot.to_csv(a.out / "bootstrap_ci.csv", index=False)
    pd.concat(cv_tables).to_csv(a.out / "cv_scores.csv", index=False)
    (a.out / "metrics.json").write_text(json.dumps(all_res, indent=2))
    if a.save_predictions:   # the exact test predictions behind metrics.csv, for error analysis
        info = [c for c in ("chembl_id", "first_p2_year", "disease_area", "sponsor_class",
                            "trials_worked_evidence", "y") if c in te.columns]
        out = te[info].reset_index(drop=True).assign(**{f"p_{k}": np.round(v, 4) for k, v in preds.items()})
        out.to_csv(a.out / "predictions.csv", index=False)
    plot_calibration(y_te, preds, fig_dir / "calibration.png")
    print(f"feature set {a.feature_set}: train {len(tr)} drugs ({TRAIN_YEARS[0]}-{TRAIN_YEARS[1]}, validation years "
          f"{VAL_YEARS}), test {len(te)} ({TEST_YEARS[0]}-{TEST_YEARS[1]}); {len(X_cols)} features")
    print(table.drop(columns=["setting"]).to_string(index=False))
    print(boot.to_string(index=False))


if __name__ == "__main__":
    main()
