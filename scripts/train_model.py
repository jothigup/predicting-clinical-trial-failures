#!/usr/bin/env python3
"""Steps 9-10: tune, train and evaluate models for trials_worked with a time split.

    python scripts/train_model.py --features output/features/drug_features.csv --out output/models

Without --features it runs on molecule type alone (from the labels file).

Training set (from the labelling handoff):
  * trials_worked is yes or no (blanks are unknown, not failures)
  * activity_basis is "industry trials" (drops drugs studied only in academic trials, on purpose)
  * train = first Phase 2 in 2008-2015, test = 2016-2019 (a random split overstates performance)

Pipeline (chosen with the model-choice panel, see docs/handoff_kuba.md):
  * Preprocessing is fit on training data only: one-hot categoricals (Unknown / missing kept as their
    own category), median-imputed numbers plus a was-missing flag, scaling for logistic regression only.
  * Tuning uses only 2008-2015, with expanding time windows: train on years before Y, validate on Y,
    for Y in VAL_YEARS. The setting with the best mean validation AUPRC is refit on all of 2008-2015
    and scored once on 2016-2019.
  * Reports test AUROC / AUPRC / Brier with paired bootstrap 95% CIs, a calibration plot, random forest
    permutation importance on the last validation year, and logistic coefficients.

Models live in MODELS: name -> (factory(cat, num), hyperparameter grid). A new model (e.g. gradient
boosting) added there gets the same tuning, split, metrics and checks.
"""
import argparse
import json
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TRAIN_YEARS = (2008, 2015)
TEST_YEARS = (2016, 2019)
VAL_YEARS = (2013, 2014, 2015)   # expanding windows: train on years < Y, validate on Y
N_BOOT = 2000
SEED = 0
# never features: ids, the outcome, the calendar (handled by the time split), and exact duplicates
# (sponsor_industry == sponsor_class INDUSTRY; had_p1_registered == n_p1_before_p2 > 0)
DROP = {"chembl_id", "first_p2_year", "y", "trials_worked_evidence", "sponsor_industry", "had_p1_registered"}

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


def load(labels: Path, features: Path | None, drop_unknown_type: bool = False) -> pd.DataFrame:
    lab = pd.read_csv(labels)
    if drop_unknown_type:   # sensitivity check: "Unknown" may reflect ChEMBL curation, not the drug
        lab = lab[lab["molecule_type"].fillna("Unknown").ne("Unknown")]
    lab = lab[lab["exclusion_reason"].isna()
              & lab["trials_worked"].isin(["yes", "no"])
              & lab["activity_basis"].eq("industry trials")].copy()
    lab["y"] = lab["trials_worked"].eq("yes").astype(int)
    keep = ["chembl_id", "first_p2_year", "y", "trials_worked_evidence"]
    if features is None:
        return lab[keep + ["molecule_type"]]
    feat = pd.read_csv(features).drop(columns=["first_p2_year"], errors="ignore")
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


def feature_cols(df: pd.DataFrame):
    cols = [c for c in df.columns if c not in DROP]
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
    ])


def logistic(cat, num, l1_ratio):
    clf = (LogisticRegression(l1_ratio=1, solver="liblinear", max_iter=5000) if l1_ratio
           else LogisticRegression(max_iter=5000))
    return Pipeline([("pre", preprocess(cat, num, scale=True)), ("clf", clf)])


def random_forest(cat, num):
    return Pipeline([("pre", preprocess(cat, num, scale=False)),
                     ("clf", RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1))])


class BaseRateByType:
    """Predicts the training-set yes rate of the drug's molecule type. The bar every model must beat."""

    def get_params(self, deep=False):
        return {}

    def set_params(self, **_):
        return self

    def fit(self, X, y):
        d = pd.DataFrame({"t": X["molecule_type"].fillna("missing").values, "y": np.asarray(y)})
        self.rate_, self.overall_ = d.groupby("t")["y"].mean().to_dict(), d["y"].mean()
        return self

    def predict_proba(self, X):
        p = X["molecule_type"].fillna("missing").map(self.rate_).fillna(self.overall_).to_numpy()
        return np.column_stack([1 - p, p])


C_GRID = [0.01, 0.1, 1, 10]
MODELS = {
    "base_rate_by_molecule_type": (lambda cat, num: BaseRateByType(), {}),
    "logistic_l2": (lambda cat, num: logistic(cat, num, 0), {"clf__C": C_GRID}),
    "logistic_l1": (lambda cat, num: logistic(cat, num, 1), {"clf__C": C_GRID}),
    "random_forest": (random_forest, {"clf__min_samples_leaf": [5, 10, 20], "clf__max_features": ["sqrt", 0.7]}),
    # Kuba: add models here with a small grid, e.g.
    # "hist_gradient_boosting": (lambda cat, num: Pipeline([...]), {"clf__learning_rate": [0.05, 0.1]}),
}


def grid(params: dict):
    keys = list(params)
    return [dict(zip(keys, v)) for v in product(*params.values())] or [{}]


def tune(name, tr, X_cols, cat, num):
    """Mean validation AUPRC of every grid setting over the expanding windows; returns best setting + table."""
    factory, params = MODELS[name]
    folds = time_folds(tr["first_p2_year"])
    rows = []
    for setting in grid(params):
        scores = []
        for i_tr, i_va in folds:
            m = clone(factory(cat, num)).set_params(**setting) if setting else factory(cat, num)
            m.fit(tr[X_cols].iloc[i_tr], tr["y"].iloc[i_tr])
            p = m.predict_proba(tr[X_cols].iloc[i_va])[:, 1]
            scores.append(average_precision_score(tr["y"].iloc[i_va], p))
        rows.append({"model": name, "setting": json.dumps(setting), **{f"auprc_{v}": round(s, 3) for v, s in zip(VAL_YEARS, scores)},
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


def bootstrap(y, preds: dict, ref="logistic_l2", main="random_forest"):
    """Paired bootstrap over test drugs: 95% CI per model and for main minus ref."""
    rng = np.random.default_rng(SEED)
    draws = {k: [] for k in list(preds) + ["diff"]}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() == y[i].max():
            continue
        s = {k: (roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i])) for k, p in preds.items()}
        for k in preds:
            draws[k].append(s[k])
        if main in s and ref in s:
            draws["diff"].append(np.subtract(s[main], s[ref]))
    rows = []
    for k, d in draws.items():
        if not d:
            continue
        lo, hi = np.percentile(np.array(d), [2.5, 97.5], axis=0)
        rows.append({"model": f"{main} - {ref}" if k == "diff" else k,
                     "auroc_lo": round(lo[0], 3), "auroc_hi": round(hi[0], 3),
                     "auprc_lo": round(lo[1], 3), "auprc_hi": round(hi[1], 3)})
    return pd.DataFrame(rows)


def plot_calibration(y, preds: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--", label="Perfectly calibrated")
    for name, label in [("random_forest", "Random forest"), ("logistic_l2", "Logistic regression")]:
        if name in preds:
            obs, pred = calibration_curve(y, preds[name], n_bins=8, strategy="quantile")
            ax.plot(pred, obs, marker="o", lw=2, label=label)
    ax.set(xlabel="Predicted chance the trials worked", ylabel="Share that actually worked",
           title="Calibration on 2016-2019 test drugs", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left", frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


def importance(tr, X_cols, cat, num, setting, out: Path):
    """RF permutation importance (drop in AUPRC) on the last validation year, model trained on earlier years."""
    i_tr, i_va = time_folds(tr["first_p2_year"])[-1]
    m = fit("random_forest", setting, tr[X_cols].iloc[i_tr], tr["y"].iloc[i_tr], cat, num)
    r = permutation_importance(m, tr[X_cols].iloc[i_va], tr["y"].iloc[i_va], scoring="average_precision",
                               n_repeats=30, random_state=SEED, n_jobs=-1)
    imp = (pd.DataFrame({"feature": X_cols, "label": [LABELS.get(c, c) for c in X_cols],
                         "auprc_drop": r.importances_mean.round(4), "sd": r.importances_std.round(4)})
           .sort_values("auprc_drop", ascending=False).head(15))
    imp.to_csv(out / "permutation_importance.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    ax.barh(d["label"], d["auprc_drop"], xerr=d["sd"], color="#3b6ea8", ecolor="grey", capsize=2)
    ax.axvline(0, color="black", lw=0.8)
    ax.set(xlabel="Drop in AUPRC when the feature is shuffled",
           title=f"What the random forest relies on\n(features shuffled on {VAL_YEARS[-1]} validation drugs)")
    fig.tight_layout()
    fig.savefig(out / "permutation_importance.png", dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="output/labels/drug_labels.csv", type=Path)
    ap.add_argument("--features", default=None, type=Path)
    ap.add_argument("--out", default="output/models", type=Path)
    ap.add_argument("--models", nargs="*", default=list(MODELS))
    ap.add_argument("--drop-unknown-type", action="store_true",
                    help="leave out drugs whose ChEMBL molecule_type is Unknown (sensitivity check)")
    a = ap.parse_args()

    df = clean(load(a.labels, a.features, a.drop_unknown_type))
    a.out.mkdir(parents=True, exist_ok=True)
    tr, te = split(df)
    cat, num = feature_cols(df)
    X_cols = cat + num
    y_te = te["y"].to_numpy()
    conf = te["trials_worked_evidence"].eq("confirmed").to_numpy()
    trc = tr[tr["trials_worked_evidence"].eq("confirmed")]

    rows, all_res, cv_tables, preds = [], [], [], {}
    for name in a.models:
        setting, table = tune(name, tr, X_cols, cat, num)
        cv_tables.append(table)
        model = fit(name, setting, tr[X_cols], tr["y"], cat, num)   # frozen: refit on all of 2008-2015
        p = model.predict_proba(te[X_cols])[:, 1]
        preds[name] = p
        res = {"model": name, "setting": setting, "train_n": len(tr),
               "test": metrics(y_te, p), "test_confirmed_only": metrics(y_te[conf], p[conf])}
        if trc["y"].nunique() > 1:   # check 1 from the handoff: retrain on confirmed labels only
            mc = fit(name, setting, trc[X_cols], trc["y"], cat, num)
            res["trained_confirmed_only"] = metrics(y_te[conf], mc.predict_proba(te[X_cols])[conf, 1])
        all_res.append(res)
        rows.append({"model": name, "setting": json.dumps(setting),
                     **{f"test_{k}": v for k, v in res["test"].items()},
                     **{f"confirmed_{k}": v for k, v in res["test_confirmed_only"].items()}})
        if name.startswith("logistic"):
            names = model.named_steps["pre"].get_feature_names_out()
            pd.Series(model.named_steps["clf"].coef_[0], index=names).sort_values().rename("coef") \
              .to_csv(a.out / f"{name}_coefficients.csv")
        if name == "random_forest" and a.features is not None:
            importance(tr, X_cols, cat, num, setting, a.out)

    table = pd.DataFrame(rows)
    boot = bootstrap(y_te, preds)
    table = table.merge(boot, on="model", how="left")
    table.to_csv(a.out / "metrics.csv", index=False)
    boot.to_csv(a.out / "bootstrap_ci.csv", index=False)
    pd.concat(cv_tables).to_csv(a.out / "cv_scores.csv", index=False)
    (a.out / "metrics.json").write_text(json.dumps(all_res, indent=2))
    plot_calibration(y_te, preds, a.out / "calibration.png")
    print(f"train {len(tr)} drugs ({TRAIN_YEARS[0]}-{TRAIN_YEARS[1]}, validation years {VAL_YEARS}), "
          f"test {len(te)} ({TEST_YEARS[0]}-{TEST_YEARS[1]}); {len(X_cols)} features")
    print(table.drop(columns=["setting"]).to_string(index=False))
    print(boot.to_string(index=False))


if __name__ == "__main__":
    main()
