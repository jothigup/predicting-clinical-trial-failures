#!/usr/bin/env python3
"""Slide chart: how much test AUROC comes from the leaky annotation fields ("cost of the leak").

    python scripts/leak_cost_chart.py --full output/evaluation/full --no-targets output/evaluation/no_targets \
        --clean output/evaluation/main --no-sites output/evaluation/no_sites --out output/figures/leak_cost.png

Reads metrics.csv from the train_model.py runs; writes the PNG and a CSV with the same numbers.
--no-sites is optional: it adds a fourth group for the possible site-count leak (clean_no_sites feature set).
A model missing from a run's metrics.csv is left out of the chart.
"""
import argparse
from pathlib import Path

import pandas as pd

SETS = [("full", "All features\n(includes leaky fields)"),
        ("no_targets", "Target info removed"),
        ("clean", "Target info and molecule\ntype removed (final)"),
        ("no_sites", "Site and country\ncounts removed too")]
OPTIONAL = {"no_sites"}
MODELS = [("logistic_l1", "Lasso logistic regression", "#3b6ea8"), ("random_forest", "Random forest", "#e08a2c"),
          ("tabpfn", "TabPFN v2", "#4c9a5f")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, _ in SETS:
        ap.add_argument(f"--{k.replace('_', '-')}", type=Path, required=k not in OPTIONAL,
                        help="train_model.py output folder")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sets = [(k, lab) for k, lab in SETS if getattr(a, k) is not None]

    rows = []
    for k, label in sets:
        m = pd.read_csv(getattr(a, k) / "metrics.csv").set_index("model")
        for model, _, _ in MODELS:
            if model not in m.index:
                continue
            rows.append({"feature_set": k, "model": model, "test_auroc": m.loc[model, "test_auroc"],
                         "auroc_lo": m.loc[model, "auroc_lo"], "auroc_hi": m.loc[model, "auroc_hi"]})
    d = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out.with_suffix(".csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    keys = [k for k, _ in sets]
    models = [mo for mo in MODELS if set(keys) <= set(d.loc[d["model"] == mo[0], "feature_set"])]
    x = np.arange(len(sets))
    w = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(2.6 * len(sets) + 1.5, 4.8))
    for i, (model, label, color) in enumerate(models):
        s = d[d["model"] == model].set_index("feature_set").loc[keys]
        bars = ax.bar(x + (i - (len(models) - 1) / 2) * w, s["test_auroc"], w, label=label, color=color,
                      yerr=[s["test_auroc"] - s["auroc_lo"], s["auroc_hi"] - s["test_auroc"]], capsize=3,
                      ecolor="grey")
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in s["test_auroc"]], padding=8, fontsize=9)
    ax.axhline(0.5, color="black", lw=0.8, ls=":")
    ax.text(len(sets) - 0.45, 0.505, "coin flip", fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x, [lab for _, lab in sets])
    ax.set(ylim=(0.45, 0.85), ylabel="Test AUROC (2016-2019 drugs)",
           title="Removing information from the future lowers the score")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
