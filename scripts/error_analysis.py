#!/usr/bin/env python3
"""Error analysis of the test predictions: where the models work, where they fail, and why.

    python scripts/train_model.py --features output/features/drug_features.csv --out output/evaluation/main \
        --figures output/figures --save-predictions          # writes predictions.csv
    python scripts/error_analysis.py --run output/evaluation/main

Reads <run>/predictions.csv (one row per 2016-2019 test drug), the labels file and the feature table, and
writes to <run>/error_analysis/:
  subgroups.csv         AUROC / AUPRC with bootstrap 95% CIs by disease area, sponsor type, label evidence and
                        year; plus each group's yes rate and mean prediction (is the group over/under-predicted?)
  top_k.csv             share that actually worked among each model's top 10/20/30% (vs the overall yes rate)
  confident_errors.csv  each model's most confident false alarms (failed, ranked high) and missed successes
                        (worked, ranked low), with the label's evidence and reason, to spot label errors
  disagreements.csv     drugs where the two models disagree most, and which one was right
  summary.txt           everything above in one readable file (also printed)

This is descriptive: it explains the frozen models. Do not change features or models because of it - that
would be tuning on the test years.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

SEED, N_BOOT = 0, 1000
MIN_N, MIN_EACH = 30, 5          # smaller groups are pooled: an AUROC on 20 drugs is mostly noise
TOP_K = (0.10, 0.20, 0.30)
N_SHOW = 10                      # confident errors listed per model and kind
CONTEXT = ["early_p2_is_p2_3", "any_randomized", "any_placebo_arm", "n_sites_max", "n_countries_max",
           "enrollment_planned_max", "sponsor_prior_trials"]
LABEL_INFO = ["pref_name", "trials_worked_reason", "years_since_last_activity", "phase2_label"]


def boot_ci(y, p, rng):
    """95% bootstrap interval for AUROC and AUPRC within one group."""
    s = []
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            s.append((roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i])))
    lo, hi = np.percentile(np.array(s), [2.5, 97.5], axis=0)
    return lo, hi


def pooled(col: pd.Series, y: pd.Series) -> pd.Series:
    """Groups too small (or with too few yes / no drugs) for a stable AUROC are pooled into one group."""
    stats = pd.DataFrame({"g": col, "y": y}).groupby("g")["y"].agg(["size", "sum"])
    ok = stats.index[(stats["size"] >= MIN_N) & (stats["sum"] >= MIN_EACH) & (stats["size"] - stats["sum"] >= MIN_EACH)]
    return col.where(col.isin(ok), "smaller groups (pooled)")


def subgroups(d: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    groupings = {
        "disease_area": pooled(d["disease_area"], d["y"]),
        "sponsor_type": d["sponsor_class"].where(d["sponsor_class"].eq("INDUSTRY"), "non-industry"),
        "label_evidence": d["trials_worked_evidence"],
        "first_p2_year": d["first_p2_year"].astype(int).astype(str),
    }
    rows = []
    for by, col in groupings.items():
        for g, idx in d.groupby(col).groups.items():
            s = d.loc[idx]
            y = s["y"].to_numpy()
            row = {"grouping": by, "group": g, "n": len(s), "yes_rate": round(y.mean(), 3)}
            for m in models:
                p = s[f"p_{m}"].to_numpy()
                row[f"{m}_mean_pred"] = round(p.mean(), 3)
                if 0 < y.sum() < len(y):
                    (alo, plo), (ahi, phi) = boot_ci(y, p, rng)
                    row |= {f"{m}_auroc": round(roc_auc_score(y, p), 3),
                            f"{m}_auroc_ci": f"[{alo:.2f}, {ahi:.2f}]",
                            f"{m}_auprc": round(average_precision_score(y, p), 3),
                            f"{m}_auprc_ci": f"[{plo:.2f}, {phi:.2f}]"}
            rows.append(row)
    return pd.DataFrame(rows)


def top_k(d: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    rows = []
    for m in models:
        order = d.sort_values(f"p_{m}", ascending=False)
        for k in TOP_K:
            top = order.head(int(round(k * len(d))))
            rows.append({"model": m, "top_share": f"{k:.0%}", "n": len(top),
                         "share_that_worked": round(top["y"].mean(), 3),
                         "overall_yes_rate": round(d["y"].mean(), 3),
                         "lift": round(top["y"].mean() / d["y"].mean(), 2)})
    return pd.DataFrame(rows)


def confident_errors(d: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    keep = ["chembl_id", "pref_name", "disease_area", "sponsor_class", "first_p2_year", "y",
            "trials_worked_evidence", "trials_worked_reason", "phase2_label", "years_since_last_activity"]
    keep += [c for c in CONTEXT if c in d.columns] + [f"p_{m}" for m in models]
    out = []
    for m in models:
        rank = d[f"p_{m}"].rank(ascending=False, method="first").astype(int)   # 1 = most likely to work
        d = d.assign(rank=rank)
        fa = d[d["y"].eq(0)].nsmallest(N_SHOW, "rank").assign(kind="false alarm (failed, ranked high)")
        ms = d[d["y"].eq(1)].nlargest(N_SHOW, "rank").assign(kind="missed success (worked, ranked low)")
        out.append(pd.concat([fa, ms]).assign(model=m)[["model", "kind", "rank"] + [c for c in keep if c in d]])
    return pd.concat(out, ignore_index=True)


def disagreements(d: pd.DataFrame, a: str, b: str) -> tuple[pd.DataFrame, dict]:
    """Rank-based, so the two models' different probability ranges don't matter."""
    ra, rb = d[f"p_{a}"].rank(pct=True), d[f"p_{b}"].rank(pct=True)
    gap = (rb - ra).rename("rank_gap")    # > 0: b ranks the drug higher than a does
    big = d.assign(rank_gap=gap.round(3), **{f"pct_{a}": ra.round(3), f"pct_{b}": rb.round(3)})
    big = big[gap.abs() >= 0.4]           # one model in its top ~30%, the other in its bottom ~30%, or similar
    # the model that ranked the drug higher was right if it worked, wrong if it failed
    right = np.where(big["rank_gap"] > 0, big["y"].eq(1), big["y"].eq(0))
    summary = {"n_big_disagreements": len(big), f"{b}_right": int(right.sum()), f"{a}_right": int((~right).sum())}
    cols = ["chembl_id", "pref_name", "disease_area", "y", "trials_worked_evidence", f"pct_{a}", f"pct_{b}",
            "rank_gap"] + [c for c in CONTEXT if c in d.columns]
    return big.reindex(big["rank_gap"].abs().sort_values(ascending=False).index)[cols], summary


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default="output/evaluation/main", type=Path, help="train_model.py output folder")
    ap.add_argument("--labels", default="output/labels/drug_labels.csv", type=Path)
    ap.add_argument("--features", default="output/features/drug_features.csv", type=Path)
    ap.add_argument("--models", nargs=2, default=["logistic_l1", "tabpfn"], metavar=("MAIN", "OTHER"),
                    help="the two models to analyse and compare (columns p_<model> in predictions.csv)")
    a = ap.parse_args()

    pred = pd.read_csv(a.run / "predictions.csv")
    missing = [m for m in a.models if f"p_{m}" not in pred]
    if missing:
        raise SystemExit(f"predictions.csv has no column for {missing}; rerun train_model.py with those models")
    lab = pd.read_csv(a.labels, low_memory=False)[["chembl_id"] + LABEL_INFO]
    feat = pd.read_csv(a.features)[["chembl_id"] + CONTEXT]
    d = pred.merge(lab, on="chembl_id", how="left").merge(feat, on="chembl_id", how="left")
    out = a.run / "error_analysis"
    out.mkdir(parents=True, exist_ok=True)

    sg, tk, ce = subgroups(d, a.models), top_k(d, a.models), confident_errors(d, a.models)
    dis, dsum = disagreements(d, *a.models)
    sg.to_csv(out / "subgroups.csv", index=False)
    tk.to_csv(out / "top_k.csv", index=False)
    ce.to_csv(out / "confident_errors.csv", index=False)
    dis.to_csv(out / "disagreements.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    pd.set_option("display.max_colwidth", 60)
    main_m, other = a.models
    short = ["grouping", "group", "n", "yes_rate"] + [f"{m}_{k}" for m in a.models
                                                     for k in ("mean_pred", "auroc", "auroc_ci")]
    ce_cols = ["kind", "rank", "pref_name", "disease_area", "trials_worked_evidence", "trials_worked_reason"]
    text = "\n".join([
        f"Error analysis of {a.run}  ({len(d)} test drugs, yes rate {d['y'].mean():.1%}; models {main_m}, {other})",
        "", "1. Performance by subgroup (groups under "
        f"{MIN_N} drugs or {MIN_EACH} yes/no pooled; CIs: {N_BOOT} bootstrap draws)",
        sg[[c for c in short if c in sg]].to_string(index=False),
        "", "2. Share that actually worked among each model's top-ranked drugs", tk.to_string(index=False),
        "", f"3. Most confident errors ({N_SHOW} per model and kind; full columns in confident_errors.csv)",
        *[f"\n{m}:\n" + ce.loc[ce["model"].eq(m), ce_cols].to_string(index=False) for m in a.models],
        "", f"4. Big disagreements (percentile ranks differ by 0.4 or more): {dsum}",
        dis.head(15).to_string(index=False),
    ])
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    print(f"\nwritten to {out}/")


if __name__ == "__main__":
    main()
