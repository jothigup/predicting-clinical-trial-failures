#!/usr/bin/env python3
"""Fetch posted trial results from ClinicalTrials.gov and classify each trial's primary endpoint.

Run after match_drugs.py, before build_labels.py:
    python scripts/fetch_results.py --db data/trials.duckdb

Which trials: Phase 2 and Phase 3 trials (incl. 1/2, 2/3) where a Phase 2 cohort drug is the study drug,
that have finished (completed or terminated). Only these can have results. Fetched by trial ID in batches
(no name matching), resumable; raw pages kept under data/results_snapshots/<date>/.

Each trial gets primary_result:
  met         at least one PRIMARY outcome has a statistical analysis with p < 0.05
              (superiority, or non-inferiority / equivalence shown)
  not_met     PRIMARY outcome analyses have p-values and none is < 0.05
  no_test     results posted, but no p-value for any primary outcome (common in single-arm Phase 2)
  no_results  no results posted

Limits (read before relying on it): p < 0.05 on a primary endpoint is strong evidence, not proof, that the
trial "worked" - an effect can be significant yet too small to matter; with several primary endpoints any
one being met counts; the analysis compared may not involve the drug of interest (e.g. comparator arms).

Writes tables trial_results (one row per trial) and trial_primary_analyses (one row per primary analysis),
and output/results/results_summary.txt.
"""
import argparse
import gzip
import json
import re
import sys
import urllib.error
import urllib.parse
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fetch_ctgov import http_get_json  # noqa: E402

RESULTS_VERSION = "v1"
BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
# Field selections to try, smallest first; full records as the last resort.
FIELD_OPTIONS = [
    "protocolSection.identificationModule,hasResults,resultsSection.outcomeMeasuresModule",
    "NCTId,HasResults,resultsSection.outcomeMeasuresModule",
    "protocolSection.identificationModule,resultsSection",
    None,
]
P_RX = re.compile(r"^\s*([<>≤≥=]{0,2})\s*([0-9]*\.?[0-9]+(?:[eE][-+]?\d+)?)")


def parse_p(raw):
    """'<0.001' -> ('<', 0.001); '0.034' -> ('=', 0.034); unparseable -> (None, None)."""
    if raw is None:
        return None, None
    m = P_RX.match(str(raw).replace(",", "."))
    if not m:
        return None, None
    comp = (m.group(1) or "=").replace("≤", "<=").replace("≥", ">=")
    try:
        return comp, float(m.group(2))
    except ValueError:
        return None, None


def significant(comp, p, alpha=0.05):
    if p is None:
        return None
    if comp.startswith("<"):
        return p <= alpha            # "<0.05" -> significant
    if comp.startswith(">"):
        return False                 # ">0.05" -> not significant
    return p < alpha


def trial_rows(study: dict):
    nct = (study.get("protocolSection", {}).get("identificationModule", {}) or {}).get("nctId")
    has_results = bool(study.get("hasResults")) or "resultsSection" in study
    outcomes = (((study.get("resultsSection") or {}).get("outcomeMeasuresModule") or {})
                .get("outcomeMeasures") or [])
    analyses = []
    for o in outcomes:
        if str(o.get("type", "")).upper() != "PRIMARY":
            continue
        for a in o.get("analyses") or []:
            comp, p = parse_p(a.get("pValue"))
            analyses.append((nct, o.get("title"), a.get("pValue"), comp, p, significant(comp, p),
                             a.get("nonInferiorityType"), a.get("statisticalMethod"), a.get("paramType"),
                             a.get("paramValue")))
    n_primary = sum(1 for o in outcomes if str(o.get("type", "")).upper() == "PRIMARY")
    sig = [x[5] for x in analyses if x[5] is not None]
    if not has_results:
        result = "no_results"
    elif any(sig):
        result = "met"
    elif sig:
        result = "not_met"
    else:
        result = "no_test"
    ps = [x[4] for x in analyses if x[4] is not None]
    trial = (nct, has_results, n_primary, len(analyses), result, min(ps) if ps else None)
    return trial, analyses


def target_trials(con, all_cohort: bool) -> list[str]:
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    for t in ("phase2_molecules", "trial_molecule", "trials"):
        if t not in tables:
            sys.exit(f"Table {t} not found - run match_drugs.py first.")
    window = "" if all_cohort else "AND year(p.first_p2_start) BETWEEN 2006 AND 2022"
    return [r[0] for r in con.execute(f"""
        SELECT DISTINCT t.nct_id
        FROM phase2_molecules p
        JOIN trial_molecule tm USING (parent_molregno)
        JOIN trials t USING (nct_id)
        WHERE tm.is_study_drug AND (t.has_p2 OR t.has_p3)
          AND t.overall_status IN ('COMPLETED', 'TERMINATED') {window}
        ORDER BY 1
    """).fetchall()]


def fetch(ids: list[str], out: Path, base_url: str, batch: int, pause: float):
    import time
    out.mkdir(parents=True, exist_ok=True)
    state_file = out / "state.json"
    state = json.loads(state_file.read_text()) if state_file.exists() else {"field_option": 0}
    for i in range(0, len(ids), batch):
        page_file = out / f"batch_{i // batch:05d}.json.gz"
        if page_file.exists():
            continue
        chunk = ids[i:i + batch]
        while True:
            fields = FIELD_OPTIONS[state["field_option"]]
            params = {"format": "json", "pageSize": batch, "filter.ids": ",".join(chunk)}
            if fields:
                params["fields"] = fields
            try:
                data = http_get_json(f"{base_url}?{urllib.parse.urlencode(params)}")
                break
            except urllib.error.HTTPError as e:
                if e.code == 400 and state["field_option"] < len(FIELD_OPTIONS) - 1:
                    state["field_option"] += 1
                    state_file.write_text(json.dumps(state))
                    print(f"\n  field selection rejected; trying: {FIELD_OPTIONS[state['field_option']] or 'full records'}")
                    continue
                raise
        studies = data.get("studies", [])
        with gzip.open(page_file, "wt", encoding="utf-8") as f:
            json.dump(studies, f)
        print(f"\r  fetched {min(i + batch, len(ids)):,} / {len(ids):,} trials", end="", flush=True)
        time.sleep(pause)
    print()
    state["done"] = True
    state_file.write_text(json.dumps(state))


def build(con, out: Path, ids: list[str]):
    trials, analyses = [], []
    for f in sorted(out.glob("batch_*.json.gz")):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for s in json.load(fh):
                t, a = trial_rows(s)
                if t[0]:
                    trials.append(t)
                    analyses.extend(a)
    tdf = pd.DataFrame(trials, columns=["nct_id", "has_results", "n_primary_outcomes", "n_primary_analyses",
                                        "primary_result", "min_primary_p"]).drop_duplicates("nct_id")
    missing = sorted(set(ids) - set(tdf.nct_id))       # requested but not returned by the API
    if missing:
        tdf = pd.concat([tdf, pd.DataFrame({"nct_id": missing, "has_results": False, "n_primary_outcomes": 0,
                                            "n_primary_analyses": 0, "primary_result": "no_results",
                                            "min_primary_p": None})], ignore_index=True)
    adf = pd.DataFrame(analyses, columns=["nct_id", "outcome_title", "p_value_raw", "p_comparator", "p_value",
                                          "significant", "non_inferiority_type", "statistical_method",
                                          "param_type", "param_value"])
    adf["significant"] = adf["significant"].astype("boolean")
    tdf["has_results"] = tdf["has_results"].astype(bool)
    tdf["min_primary_p"] = pd.to_numeric(tdf["min_primary_p"], errors="coerce")
    for name, df in (("trial_results", tdf), ("trial_primary_analyses", adf)):
        con.register("df", df)
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM df")
        con.unregister("df")
    return tdf, adf


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/trials.duckdb", type=Path)
    ap.add_argument("--out", default=Path("data/results_snapshots") / date.today().isoformat(), type=Path,
                    help="where raw API pages are kept (resumable)")
    ap.add_argument("--report", default="output/results", type=Path)
    ap.add_argument("--all-years", action="store_true",
                    help="fetch for every cohort drug, not only first Phase 2 in 2006-2022")
    ap.add_argument("--batch", type=int, default=100, help="trial IDs per request")
    ap.add_argument("--pause", type=float, default=1.5, help="seconds between requests")
    ap.add_argument("--base-url", default=BASE_URL, help=argparse.SUPPRESS)
    args = ap.parse_args()

    print(f"fetch_results.py {RESULTS_VERSION}")
    con = duckdb.connect(str(args.db))
    ids = target_trials(con, args.all_years)
    print(f"{len(ids):,} finished Phase 2/3 trials of cohort drugs; fetching results into {args.out}")
    fetch(ids, args.out, args.base_url, args.batch, args.pause)
    tdf, adf = build(con, args.out, ids)

    args.report.mkdir(parents=True, exist_ok=True)
    by_phase = con.execute("""
        SELECT CASE WHEN t.has_p3 AND t.has_p2 THEN 'Phase 2/3' WHEN t.has_p3 THEN 'Phase 3' ELSE 'Phase 2' END AS phase,
               r.primary_result, count(*) AS trials
        FROM trial_results r JOIN trials t USING (nct_id) GROUP BY 1, 2 ORDER BY 1, 2
    """).df().pivot(index="phase", columns="primary_result", values="trials").fillna(0).astype(int)
    lines = [f"Trial results summary  (fetch_results.py {RESULTS_VERSION})", "=" * 50,
             f"Trials checked: {len(tdf):,}; with posted results: {int(tdf.has_results.sum()):,}",
             "", "Primary endpoint by phase (met = a primary analysis with p < 0.05):", by_phase.to_string(),
             "", f"Primary-outcome analyses parsed: {len(adf):,} "
                 f"(p-values that couldn't be read: {int(adf.p_value.isna().sum()):,})",
             "", "Next: run build_labels.py - it uses these results as trial evidence."]
    text = "\n".join(lines)
    (args.report / "results_summary.txt").write_text(text + "\n")
    print(text)
    con.close()


if __name__ == "__main__":
    main()
