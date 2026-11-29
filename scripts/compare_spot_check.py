#!/usr/bin/env python3
"""Score the new trials_worked labels against your reviewed spot check (the answer key).

Run after build_labels.py:
    python scripts/compare_spot_check.py --labels output/labels/drug_labels.csv --truth spot_check_truth.csv

Answer key column `truth`:
  yes / no          trials worked / didn't
  in_progress       should be blank because development is still going
  yes_or_excluded   approved somewhere: yes, or blank if excluded / approval date unknown, both count as agreeing
  unknown           not scored (you weren't sure)

Prints agreement, every disagreement with the pipeline's reason, and the overall label rates, and writes
output/labels/spot_check_comparison.csv. Rough bar to move on: >= 90% agreement on scored drugs, no
'yes' <-> 'no' swaps you can't explain, and a trials_worked = yes rate that looks plausible.
"""
import argparse
from pathlib import Path

import pandas as pd

COMPARE_VERSION = "v1"


def predicted(row) -> str:
    """Collapse the pipeline's labels into the answer key's vocabulary."""
    tw = row.get("trials_worked")
    if isinstance(tw, str) and tw in ("yes", "no"):
        return tw
    reason = str(row.get("trials_worked_reason") or "")
    if reason.startswith("excluded"):
        return "excluded"
    if "date unknown" in reason:
        return "approved, date unknown"
    return "in_progress"


def agrees(truth: str, pred: str):
    if truth == "unknown":
        return None
    if truth == "yes_or_excluded":
        return pred in ("yes", "excluded", "approved, date unknown")
    return truth == pred


def compare(labels: pd.DataFrame, truth: pd.DataFrame) -> pd.DataFrame:
    if "trials_worked" not in labels.columns:
        raise SystemExit("drug_labels.csv has no trials_worked column - rerun build_labels.py (v4 or later).")
    lab = labels.set_index("chembl_id")
    rows = []
    for _, t in truth.iterrows():
        if t.chembl_id not in lab.index:
            rows.append({**t.to_dict(), "predicted": "(not in drug_labels)", "agrees": False})
            continue
        r = lab.loc[t.chembl_id]
        p = predicted(r)
        rows.append({**t.to_dict(), "predicted": p, "agrees": agrees(t.truth, p),
                     "evidence": r.get("trials_worked_evidence"), "pipeline_reason": r.get("trials_worked_reason"),
                     "phase2_label": r.get("phase2_label"),
                     "phase2_label_all_sponsors": r.get("phase2_label_all_sponsors"),
                     "activity_basis": r.get("activity_basis"), "regulators": r.get("regulators")})
    return pd.DataFrame(rows)


def report(cmp: pd.DataFrame, labels: pd.DataFrame) -> str:
    scored = cmp[cmp.agrees.notna()]
    n_ok = int(scored.agrees.astype(bool).sum())
    lines = [f"Spot-check comparison  (compare_spot_check.py {COMPARE_VERSION})", "=" * 50,
             f"Scored drugs: {len(scored)} (not scored: {int(cmp.agrees.isna().sum())} 'unknown')",
             f"Agreement: {n_ok}/{len(scored)} = {n_ok / max(len(scored), 1):.0%}",
             "", "Answer key (rows) vs pipeline (columns):",
             pd.crosstab(cmp.truth, cmp.predicted).to_string()]
    bad = scored[~scored.agrees.astype(bool)]
    swaps = bad[bad.truth.isin(["yes", "no"]) & bad.predicted.isin(["yes", "no"])]
    lines += ["", f"Disagreements: {len(bad)}  (yes <-> no swaps: {len(swaps)})"]
    for _, r in bad.iterrows():
        lines.append(f"  {r.pref_name:<24} key={r.truth:<16} pipeline={r.predicted:<12} "
                     f"[{r.get('evidence') if isinstance(r.get('evidence'), str) else '-'}] "
                     f"{r.get('pipeline_reason') or ''}")
        if isinstance(r.answer_key_note, str) and r.answer_key_note:
            lines.append(f"  {'':<24} your note: {r.answer_key_note}")
    unk = cmp[cmp.agrees.isna()]
    if len(unk):
        lines += ["", "Not scored (unknown in the key) - what the pipeline says:"]
        lines += [f"  {r.pref_name:<24} pipeline={r.predicted:<12} {r.get('pipeline_reason') or ''}"
                  for _, r in unk.iterrows()]

    cohort = labels[labels.exclusion_reason.isna()] if "exclusion_reason" in labels else labels
    tw = cohort.trials_worked
    lab = tw.isin(["yes", "no"])
    lines += ["", f"Overall ({len(cohort):,} cohort drugs):",
              f"  labelled {int(lab.sum()):,}  (yes {int((tw == 'yes').sum()):,}, no {int((tw == 'no').sum()):,}); "
              f"blank {int((~lab).sum()):,}",
              f"  trials_worked = yes rate: {(tw == 'yes').sum() / max(lab.sum(), 1):.1%}  "
              "(compare: published Phase 2 -> approval ~15%, Phase 2 -> Phase 3 ~30-40%)",
              f"  'no' labels that are inferred (development stopped, no stated failure): "
              f"{((tw == 'no') & (cohort.trials_worked_evidence == 'inferred')).sum() / max((tw == 'no').sum(), 1):.0%}"]
    if "phase2_label_all_sponsors" in cohort:
        moved = cohort[(cohort.phase2_label_all_sponsors == "in_progress") & (cohort.phase2_label == "failed")]
        lines.append(f"  drugs moved from in_progress to failed by the industry-only activity rule: {len(moved):,}")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="output/labels/drug_labels.csv", type=Path)
    ap.add_argument("--truth", default="spot_check_truth.csv", type=Path)
    ap.add_argument("--out", default="output/labels/spot_check_comparison.csv", type=Path)
    args = ap.parse_args()
    labels = pd.read_csv(args.labels)
    truth = pd.read_csv(args.truth)
    cmp = compare(labels, truth)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cmp.to_csv(args.out, index=False)
    text = report(cmp, labels)
    args.out.with_name("spot_check_comparison.txt").write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
