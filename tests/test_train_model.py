#!/usr/bin/env python3
"""Tests for train_model.py on made-up data: the time split, the tuning windows (which must never see
the 2016-2019 test years) and one full tune-and-fit pass.

    python tests/test_train_model.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next((d for d in (HERE.parent / "scripts", HERE.parent) if (d / "train_model.py").exists()), HERE.parent)
sys.path.insert(0, str(ROOT))
import train_model as tm  # noqa: E402


def fake_df(n=600, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    df = pd.DataFrame({
        "chembl_id": [f"C{i}" for i in range(n)],
        "first_p2_year": rng.integers(2008, 2020, n),
        "trials_worked_evidence": rng.choice(["confirmed", "inferred"], n),
        "molecule_type": rng.choice(["Small molecule", "Antibody", "Unknown"], n),
        "sponsor_industry": rng.choice([True, False], n),          # duplicate column: must be dropped
        "n_targets": rng.integers(0, 3, n).astype(float),          # leaky annotation: only in the 'full' set
        "score": np.where(rng.random(n) < 0.2, np.nan, x),          # numeric with missing values
    })
    df["y"] = (x + rng.normal(scale=0.5, size=n) > 0.5).astype(int)
    return tm.clean(df)


def main():
    df = fake_df()
    tr, te = tm.split(df)
    assert tr["first_p2_year"].between(2008, 2015).all() and te["first_p2_year"].between(2016, 2019).all()
    print("ok  split: train 2008-2015, test 2016-2019")

    folds = tm.time_folds(tr["first_p2_year"])
    years = tr["first_p2_year"].to_numpy()
    for (i_tr, i_va), v in zip(folds, tm.VAL_YEARS):
        assert (years[i_va] == v).all() and (years[i_tr] < v).all() and len(i_tr) and len(i_va)
    print(f"ok  expanding windows validate on {tm.VAL_YEARS}, always training on earlier years only")

    try:
        tm.time_folds(df["first_p2_year"])
        raise SystemExit("FAIL: tuning accepted test years")
    except AssertionError:
        print("ok  tuning refuses data from the test years")

    cat, num = tm.feature_cols(df)
    assert "sponsor_industry" not in cat + num and "y" not in num and "first_p2_year" not in num
    print("ok  duplicate, outcome and calendar columns are not features")
    assert "n_targets" not in cat + num and "molecule_type" not in cat + num
    assert "molecule_type" in tm.feature_cols(df, "no_targets")[0] and "n_targets" not in sum(tm.feature_cols(df, "no_targets"), [])
    assert {"molecule_type", "n_targets"} <= set(sum(tm.feature_cols(df, "full"), []))
    print("ok  default 'clean' set leaves out target fields and molecule type; no_targets / full put them back")

    p0 = tm.BaseRate(by_type=False).fit(tr, tr["y"]).predict_proba(te)[:, 1]
    assert np.allclose(p0, tr["y"].mean())
    print("ok  overall base rate predicts the training yes rate for everyone")

    X = cat + num + ["molecule_type"]
    setting, table = tm.tune("logistic_l2", tr, X, cat, num)
    assert setting["clf__C"] in tm.C_GRID and len(table) == len(tm.C_GRID)
    m = tm.fit("logistic_l2", setting, tr[X], tr["y"], cat, num)
    p = m.predict_proba(te[X])[:, 1]
    auc = tm.metrics(te["y"].to_numpy(), p)["auroc"]
    assert auc > 0.7, auc
    print(f"ok  tune + refit + score works (picked C={setting['clf__C']}, test AUROC {auc})")

    ci = tm.bootstrap(te["y"].to_numpy(), {tm.MAIN: p, tm.CHECK: p})
    diff = ci[ci["model"].str.contains(" - ")].iloc[0]
    assert diff["auroc_lo"] == 0 and diff["auroc_hi"] == 0
    print("ok  paired bootstrap gives a zero difference for identical predictions")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
