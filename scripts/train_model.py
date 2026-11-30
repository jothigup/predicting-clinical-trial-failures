#!/usr/bin/env python3
"""Steps 9-10: train and evaluate models for trials_worked with a time split.

    python scripts/train_model.py --labels output/labels/drug_labels.csv \
        --features output/features/drug_features.csv --out output/models

Without --features it runs on molecule type alone (from the labels file), which works before the
DuckDB file exists and gives the simple baseline the handoff asks for.

Training set (from the labelling handoff):
  * trials_worked is yes or no (blanks are unknown, not failures)
  * activity_basis is "industry trials" (drops ~200 academic-only substances)
  * train = first Phase 2 in 2008-2015, test = 2016-2019 (a random split overstates performance)

Models live in MODELS below. Add new ones there (random forest, boosting, a small net) and every
model gets the same split, metrics and checks.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

TRAIN_YEARS = (2008, 2015)
TEST_YEARS = (2016, 2019)
# never features: describe the outcome or the calendar (era is handled by the time split)
DROP = {"chembl_id", "first_p2_year", "y"}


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
        if c in DROP or c == "trials_worked_evidence":
            continue
        if df[c].dtype == bool or not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object).where(df[c].notna(), "missing").astype(str)
    return df


def split(df: pd.DataFrame):
    yr = df["first_p2_year"]
    return (df[yr.between(*TRAIN_YEARS)], df[yr.between(*TEST_YEARS)])


def feature_cols(df: pd.DataFrame):
    cols = [c for c in df.columns if c not in DROP | {"trials_worked_evidence"}]
    cat = [c for c in cols if df[c].dtype == bool or not pd.api.types.is_numeric_dtype(df[c])]
    num = [c for c in cols if c not in cat]
    return cat, num


def logistic(cat, num, C=1.0):
    pre = ColumnTransformer([
        ("cat", Pipeline([("imp", SimpleImputer(strategy="constant", fill_value="missing")),
                          ("oh", OneHotEncoder(handle_unknown="ignore", min_frequency=10))]), cat),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(C=C, max_iter=2000))])


class BaseRateByType:
    """Predicts the training-set yes rate of the drug's molecule type. The bar every model must beat."""

    def fit(self, X, y):
        d = pd.DataFrame({"t": X["molecule_type"].fillna("missing").values, "y": np.asarray(y)})
        self.rate_, self.overall_ = d.groupby("t")["y"].mean().to_dict(), d["y"].mean()
        return self

    def predict_proba(self, X):
        p = X["molecule_type"].fillna("missing").map(self.rate_).fillna(self.overall_).to_numpy()
        return np.column_stack([1 - p, p])


MODELS = {
    "base_rate_by_molecule_type": lambda cat, num: BaseRateByType(),
    "logistic_regression": lambda cat, num: logistic(cat, num),
    # Kuba: add models here, e.g.
    # "random_forest": lambda cat, num: Pipeline([("pre", ...), ("clf", RandomForestClassifier(...))]),
}


def metrics(y, p) -> dict:
    out = {"n": int(len(y)), "yes_rate": round(float(np.mean(y)), 3)}
    if len(set(y)) > 1:
        out |= {"auroc": round(roc_auc_score(y, p), 3), "auprc": round(average_precision_score(y, p), 3)}
    out["brier"] = round(brier_score_loss(y, p), 3)
    return out


def run(df: pd.DataFrame, name: str) -> dict:
    tr, te = split(df)
    cat, num = feature_cols(df)
    X_cols = cat + num
    m = MODELS[name](cat, num).fit(tr[X_cols], tr["y"])
    p = m.predict_proba(te[X_cols])[:, 1]
    res = {"model": name, "train_n": len(tr), "test": metrics(te["y"].to_numpy(), p)}
    conf = te["trials_worked_evidence"].eq("confirmed").to_numpy()
    res["test_confirmed_only"] = metrics(te["y"].to_numpy()[conf], p[conf])
    # Check 1 from the handoff: retrain on confirmed labels only
    trc = tr[tr["trials_worked_evidence"].eq("confirmed")]
    if trc["y"].nunique() > 1:
        mc = MODELS[name](cat, num).fit(trc[X_cols], trc["y"])
        res["trained_confirmed_only"] = metrics(te["y"].to_numpy()[conf], mc.predict_proba(te[X_cols])[conf, 1])
    return res, m, X_cols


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
    rows, all_res = [], []
    for name in a.models:
        res, model, X_cols = run(df, name)
        all_res.append(res)
        rows.append({"model": name, **{f"test_{k}": v for k, v in res["test"].items()},
                     **{f"confirmed_{k}": v for k, v in res["test_confirmed_only"].items()}})
        if name == "logistic_regression":
            names = model.named_steps["pre"].get_feature_names_out()
            coef = pd.Series(model.named_steps["clf"].coef_[0], index=names).sort_values()
            coef.rename("coef").to_csv(a.out / "logistic_coefficients.csv")
    table = pd.DataFrame(rows)
    table.to_csv(a.out / "metrics.csv", index=False)
    (a.out / "metrics.json").write_text(json.dumps(all_res, indent=2))
    tr, te = split(df)
    print(f"train {len(tr)} drugs ({TRAIN_YEARS[0]}-{TRAIN_YEARS[1]}), test {len(te)} ({TEST_YEARS[0]}-{TEST_YEARS[1]}); "
          f"features: {', '.join(feature_cols(df)[0] + feature_cols(df)[1])}")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
