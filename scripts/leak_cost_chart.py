#!/usr/bin/env python3
"""Slide chart: how much test AUROC comes from the leaky annotation fields ("cost of the leak").

    python scripts/leak_cost_chart.py --full output/evaluation/full --no-targets output/evaluation/no_targets \
        --clean output/evaluation/main --out output/figures/leak_cost.png

Reads metrics.csv from three train_model.py runs; writes the PNG and a CSV with the same numbers.
"""
import argparse
from pathlib import Path

import pandas as pd

SETS = [("full", "All features\n(includes leaky fields)"),
        ("no_targets", "Target info removed"),
        ("clean", "Target info and molecule\ntype removed (final)")]
MODELS = [("logistic_l1", "Lasso logistic regression", "#3b6ea8"), ("random_forest", "Random forest", "#e08a2c")]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k, _ in SETS:
        ap.add_argument(f"--{k.replace('_', '-')}", type=Path, required=True, help="train_model.py output folder")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    rows = []
    for k, label in SETS:
        m = pd.read_csv(getattr(a, k) / "metrics.csv").set_index("model")
        for model, _, _ in MODELS:
            rows.append({"feature_set": k, "model": model, "test_auroc": m.loc[model, "test_auroc"],
                         "auroc_lo": m.loc[model, "auroc_lo"], "auroc_hi": m.loc[model, "auroc_hi"]})
    d = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    d.to_csv(a.out.with_suffix(".csv"), index=False)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    x = np.arange(len(SETS))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for i, (model, label, color) in enumerate(MODELS):
        s = d[d["model"] == model].set_index("feature_set").loc[[k for k, _ in SETS]]
        bars = ax.bar(x + (i - 0.5) * 0.36, s["test_auroc"], 0.36, label=label, color=color,
                      yerr=[s["test_auroc"] - s["auroc_lo"], s["auroc_hi"] - s["test_auroc"]], capsize=3,
                      ecolor="grey")
        ax.bar_label(bars, labels=[f"{v:.2f}" for v in s["test_auroc"]], padding=8, fontsize=9)
    ax.axhline(0.5, color="black", lw=0.8, ls=":")
    ax.text(len(SETS) - 0.45, 0.505, "coin flip", fontsize=8, ha="right", va="bottom")
    ax.set_xticks(x, [lab for _, lab in SETS])
    ax.set(ylim=(0.45, 0.85), ylabel="Test AUROC (2016-2019 drugs)",
           title="Removing information from the future lowers the score")
    ax.legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(a.out, dpi=200)
    print(d.to_string(index=False))


if __name__ == "__main__":
    main()
