#!/usr/bin/env python3
"""Tests for build_labels.py on synthetic drugs that each hit one labelling rule.

    python tests/test_labels.py
"""
import sys
import tempfile
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
# Scripts live either in the folder above tests/ or in a sibling scripts/ folder - use whichever has them.
ROOT = next((d for d in (HERE.parent, HERE.parent / "scripts") if (d / "match_drugs.py").exists()), HERE.parent)
sys.path.insert(0, str(ROOT))
from build_labels import build, classify_stop, write_outputs  # noqa: E402
from compare_spot_check import compare, report  # noqa: E402

AS_OF = pd.Timestamp("2026-11-01").date()

# drug id, name, type, first approval year (ChEMBL), trials: (nct, phases, status, start, completion, why_stopped)
DRUGS = {
    1: ("ADVANCER", "Small molecule", None, [("N1a", "PHASE2", "COMPLETED", "2010-01-01", "2011-06-01", None),
                                             ("N1b", "PHASE3", "COMPLETED", "2012-03-01", "2014-01-01", None)]),
    2: ("FAILER", "Antibody", None, [("N2a", "PHASE2", "TERMINATED", "2011-01-01", "2012-01-01", "Futility at interim analysis"),
                                     ("N2b", "PHASE2", "TERMINATED", "2011-05-01", "2012-02-01", "Sponsor decision")]),
    3: ("STILLGOING", "Small molecule", None, [("N3a", "PHASE2", "COMPLETED", "2015-01-01", "2016-01-01", None),
                                               ("N3b", "PHASE2", "RECRUITING", "2024-01-01", None, None)]),
    4: ("RECENTSTOP", "Small molecule", None, [("N4a", "PHASE2", "COMPLETED", "2019-01-01", "2024-06-01", None)]),
    5: ("ORPHANFAST", "Protein", 2018, [("N5a", "PHASE2", "COMPLETED", "2013-01-01", "2016-01-01", None)]),
    6: ("OLDDRUG", "Small molecule", 1995, [("N6a", "PHASE2", "COMPLETED", "2012-01-01", "2013-01-01", None)]),
    7: ("TOOEARLY", "Small molecule", None, [("N7a", "PHASE2", "COMPLETED", "2004-01-01", "2005-01-01", None)]),
    8: ("P3FIRST", "Small molecule", None, [("N8a", "PHASE3", "COMPLETED", "2009-01-01", "2010-01-01", None),
                                            ("N8b", "PHASE2", "COMPLETED", "2012-01-01", "2013-01-01", None)]),
    9: ("SEAMLESS", "Small molecule", None, [("N9a", "PHASE2/PHASE3", "COMPLETED", "2014-01-01", "2016-01-01", None)]),
    10: ("TOXIC", "Small molecule", None, [("N10a", "PHASE2", "TERMINATED", "2016-01-01", "2022-01-01",
                                            "Unacceptable hepatotoxicity")]),
    # shelved by industry in 2013; an academic group still runs a trial -> industry rule says failed
    11: ("SHELVED", "Small molecule", None, [("N11a", "PHASE2", "COMPLETED", "2012-01-01", "2013-01-01", None),
                                             ("N11b", "PHASE2", "RECRUITING", "2024-01-01", None, None, "OTHER")]),
    # ChEMBL max phase 4 but no year and no regulator record (e.g. approved in Japan) -> blank
    12: ("JAPANONLY", "Small molecule", None, [("N12a", "PHASE2", "COMPLETED", "2012-01-01", "2013-01-01", None)]),
    # Phase 3 met its primary endpoint, never filed -> trials worked
    13: ("P3WIN", "Small molecule", None, [("N13a", "PHASE2", "COMPLETED", "2012-01-01", "2013-01-01", None),
                                           ("N13b", "PHASE3", "COMPLETED", "2014-01-01", "2016-01-01", None)]),
    14: ("P3LOSE", "Small molecule", None, [("N14a", "PHASE2", "COMPLETED", "2012-01-01", "2013-01-01", None),
                                            ("N14b", "PHASE3", "COMPLETED", "2014-01-01", "2016-01-01", None)]),
    # Phase 2 met a primary endpoint, then development stopped -> no (inferred)
    15: ("MODEST", "Small molecule", None, [("N15a", "PHASE2", "COMPLETED", "2012-01-01", "2013-01-01", None)]),
    # approved by a regulator in 2005 (ChEMBL has no year) before its first Phase 2 -> excluded
    16: ("REGOLD", "Small molecule", None, [("N16a", "PHASE2", "COMPLETED", "2012-01-01", "2013-01-01", None)]),
}
MAX_PHASE_4 = {"JAPANONLY", "REGOLD"}
RESULTS = [("N13b", True, "met"), ("N14b", True, "not_met"), ("N15a", True, "met"), ("N1a", False, "no_results")]


def make_db():
    con = duckdb.connect()
    trials, tm, cohort = [], [], []
    for mid, (name, mtype, appr, rows) in DRUGS.items():
        p2 = [r for r in rows if "PHASE2" in r[1]]
        first_p2 = min(r[3] for r in p2)
        for nct, ph, st, start, comp, why, *sponsor in rows:
            trials.append((nct, ph, "INTERVENTIONAL", st, pd.Timestamp(start), pd.Timestamp(comp) if comp else None,
                           why, "PHASE1" in ph, "PHASE2" in ph, "PHASE3" in ph, (sponsor or ["INDUSTRY"])[0]))
            tm.append((nct, mid, True))
        cohort.append((mid, f"CHEMBL{mid}", name, mtype, 4.0 if appr or name in MAX_PHASE_4 else 2.0, appr,
                       pd.Timestamp(first_p2),
                       bool(appr and appr < pd.Timestamp(first_p2).year), len(p2),
                       sum(r[2] == "TERMINATED" for r in p2), sum(r[2] == "WITHDRAWN" for r in p2),
                       sum(r[2] == "COMPLETED" for r in p2), sum(r[2] == "RECRUITING" for r in p2), len(p2)))
    frames = {
        "trials": pd.DataFrame(trials, columns=["nct_id", "phase_norm", "study_type", "overall_status", "start_date",
                                                "completion_date", "why_stopped", "has_p1", "has_p2", "has_p3",
                                                "sponsor_class"]),
        "trial_molecule": pd.DataFrame(tm, columns=["nct_id", "parent_molregno", "is_study_drug"]),
        "trial_results": pd.DataFrame([(n, h, r) for n, h, r in RESULTS],
                                      columns=["nct_id", "has_results", "primary_result"]),
        "phase2_molecules": pd.DataFrame(cohort, columns=[
            "parent_molregno", "chembl_id", "pref_name", "molecule_type", "chembl_max_phase",
            "chembl_first_approval_year", "first_p2_start", "approved_before_p2_entry", "n_p2_trials",
            "n_p2_terminated", "n_p2_withdrawn", "n_p2_completed", "n_p2_ongoing", "n_p2_industry"]),
    }
    # match the real pipeline: nullable integer year (regression - <NA> once blocked 'failed')
    frames["phase2_molecules"]["chembl_first_approval_year"] = \
        frames["phase2_molecules"]["chembl_first_approval_year"].astype("Int64")
    for name, df in frames.items():
        con.register("df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM df")
        con.unregister("df")
    con.execute("ALTER TABLE trials ALTER start_date TYPE DATE; ALTER TABLE trials ALTER completion_date TYPE DATE;"
                "ALTER TABLE phase2_molecules ALTER first_p2_start TYPE DATE")
    return con


def main():
    assert classify_stop("Futility at interim analysis") == "efficacy"
    assert classify_stop("Unacceptable hepatotoxicity") == "safety"
    assert classify_stop("Slow accrual") == "enrollment"
    assert classify_stop("Sponsor decision") == "business"
    assert classify_stop("Sponsor decision after interim efficacy analysis") == "efficacy"
    assert classify_stop(None) == "no reason given"
    assert classify_stop("PI left the institution") == "other"

    con = make_db()
    df = build(con, 3.0, 2008, 2019, AS_OF).set_index("pref_name")
    lab = df["phase2_label"].to_dict()
    expect = {"ADVANCER": "advanced", "FAILER": "failed", "STILLGOING": "in_progress", "RECENTSTOP": "in_progress",
              "ORPHANFAST": "advanced", "OLDDRUG": "excluded", "TOOEARLY": "excluded", "P3FIRST": "excluded",
              "SEAMLESS": "advanced", "TOXIC": "failed", "SHELVED": "failed", "JAPANONLY": "failed",
              "P3WIN": "advanced", "P3LOSE": "advanced", "MODEST": "failed", "REGOLD": "failed"}
    assert lab == expect, {k: (lab[k], v) for k, v in expect.items() if lab[k] != v}
    # industry-only activity rule; the old all-sponsor rule kept SHELVED alive
    assert df.loc["SHELVED", "activity_basis"] == "industry trials"
    assert df.loc["SHELVED", "phase2_label_all_sponsors"] == "in_progress"
    assert build(con, 3.0, 2008, 2019, AS_OF, activity="all").set_index("pref_name").loc[
        "SHELVED", "phase2_label"] == "in_progress"
    # trials_worked: the main label
    tw = df["trials_worked"].to_dict()
    ev = df["trials_worked_evidence"].to_dict()
    want = {"ADVANCER": ("no", "inferred"), "FAILER": ("no", "confirmed"), "TOXIC": ("no", "confirmed"),
            "ORPHANFAST": ("yes", "confirmed"), "P3WIN": ("yes", "confirmed"), "P3LOSE": ("no", "confirmed"),
            "MODEST": ("no", "inferred"), "SHELVED": ("no", "inferred"), "SEAMLESS": ("no", "inferred")}
    got = {k: (tw[k], ev[k]) for k in want}
    assert got == want, {k: (got[k], v) for k, v in want.items() if got[k] != v}
    for blank in ("STILLGOING", "RECENTSTOP", "OLDDRUG", "TOOEARLY", "P3FIRST", "JAPANONLY"):
        assert pd.isna(tw[blank]), (blank, tw[blank])
    assert df.loc["JAPANONLY", "trials_worked_reason"] == "approved somewhere, date unknown"
    assert df.loc["JAPANONLY", "market_label"] == "approved (date unknown)" and pd.isna(df.loc["JAPANONLY", "success"])
    assert df.loc["MODEST", "trials_worked_reason"].startswith("Phase 2 positive")
    assert df.loc["P3LOSE", "trials_worked_reason"] == "Phase 3 failed: primary endpoint not met"
    assert df.loc["ORPHANFAST", "advanced_via"] == "approved without phase 3"
    assert df.loc["SEAMLESS", "advanced_via"] == "phase 2/3 trial only"
    assert df.loc["ADVANCER", "advanced_via"] == "phase 3"
    assert df.loc["OLDDRUG", "exclusion_reason"] == "approved before first Phase 2"
    assert df.loc["P3FIRST", "exclusion_reason"] == "Phase 3 before first Phase 2"
    assert df.loc["FAILER", "primary_stop_reason"] == "efficacy"           # efficacy outranks business
    assert df.loc["TOXIC", "primary_stop_reason"] == "safety"
    assert df.loc["ORPHANFAST", "market_label"] == "approved"
    assert df.loc["ADVANCER", "market_label"] == "not_approved"           # reached P3, never approved, dormant
    assert df.loc["TOXIC", "phase2_label_gap5"] == "in_progress"          # stopped 2022: < 5 years before as-of
    assert df.loc["ORPHANFAST", "approval_source"] == "ChEMBL only"
    succ = df["success"].to_dict()
    assert succ["ORPHANFAST"] == "yes"
    assert succ["FAILER"] == "no" and df.loc["FAILER", "success_reason"] == "failed in Phase 2"
    assert succ["ADVANCER"] == "no" and df.loc["ADVANCER", "success_reason"] == "advanced past Phase 2, never approved"
    assert pd.isna(succ["STILLGOING"]) and pd.isna(succ["OLDDRUG"])              # in progress / excluded -> blank

    # With regulator approvals loaded: regulators listed, and they override missing ChEMBL data
    con.execute("""CREATE TABLE drug_approval_events AS SELECT * FROM (VALUES
        (1::BIGINT, 'FDA', DATE '2016-05-01', 'approved'), (1, 'EMA', DATE '2017-02-01', 'approved'),
        (2, 'EMA', NULL::DATE, 'refused'), (16, 'FDA', DATE '2005-01-01', 'approved'))
        t(drug_molregno, regulator, approval_date, event)""")
    df2 = build(con, 3.0, 2008, 2019, AS_OF).set_index("pref_name")
    assert df2.loc["REGOLD", "exclusion_reason"] == "approved before first Phase 2"     # regulator date counts
    assert pd.isna(df2.loc["REGOLD", "trials_worked"])
    assert df2.loc["ADVANCER", "trials_worked"] == "yes"
    assert df2.loc["FAILER", "refused_by_regulator"]
    assert df2.loc["ADVANCER", "market_label"] == "approved"
    assert df2.loc["ADVANCER", "regulators"] == "EMA; FDA"
    assert str(df2.loc["ADVANCER", "first_approval_after_p2"].date()) == "2016-05-01"
    assert df2.loc["FAILER", "market_label"] == "not_approved"            # a refusal is not an approval
    assert df2.loc["ADVANCER", "success"] == "yes"

    # Durability: approval later withdrawn after a failed confirmatory trial -> success = no
    con.execute("""CREATE TABLE drug_approvals AS SELECT * FROM (VALUES
        (1::BIGINT, 'conditional or accelerated only', 'withdrawn or discontinued',
         'accelerated approval withdrawn (confirmatory trial)', FALSE)
        ) t(drug_molregno, approval_type, current_status, withdrawal_reason, durable_approval)""")
    df3 = build(con, 3.0, 2008, 2019, AS_OF).set_index("pref_name")
    assert df3.loc["ADVANCER", "market_label"] == "approved" and df3.loc["ADVANCER", "success"] == "no"
    assert df3.loc["ADVANCER", "success_reason"].startswith("approved, then withdrawn: accelerated approval")
    assert df3.loc["ORPHANFAST", "success"] == "yes"                      # no durability info -> counted durable

    # trial sites: MODEST ran only in China/Japan, FAILER in the US -> only MODEST is a possible missing approval
    con.execute("""CREATE TABLE aact_facilities AS SELECT * FROM (VALUES
        ('N15a', 'China'), ('N15a', 'Japan'), ('N2a', 'United States'), ('N2b', 'China'),
        ('N11a', 'United Kingdom'), ('N11b', 'Australia')) t(nct_id, country)""")   # SHELVED: covered countries
    with tempfile.TemporaryDirectory() as tmp:
        write_outputs(con, build(con, 3.0, 2008, 2019, AS_OF), Path(tmp), 3.0, (2008, 2019), AS_OF, True)
        for f in ("drug_labels.csv", "label_summary.txt", "spot_check.csv", "trial_stop_reasons.csv"):
            assert (Path(tmp) / f).exists(), f
        miss = pd.read_csv(Path(tmp) / "possible_missing_approvals.csv")
        assert list(miss.pref_name) == ["MODEST"] and miss.countries[0] == "China; Japan", miss
        # answer-key comparison on the written file
        labels = pd.read_csv(Path(tmp) / "drug_labels.csv")
        key = pd.DataFrame([("CHEMBL13", "P3WIN", "yes", ""), ("CHEMBL15", "MODEST", "no", ""),
                            ("CHEMBL3", "STILLGOING", "in_progress", ""), ("CHEMBL12", "JAPANONLY", "yes_or_excluded", ""),
                            ("CHEMBL14", "P3LOSE", "yes", "wrong on purpose"), ("CHEMBL11", "SHELVED", "unknown", "")],
                           columns=["chembl_id", "pref_name", "truth", "answer_key_note"])
        cmp = compare(labels, key).set_index("pref_name")
        assert cmp.agrees.to_dict() == {"P3WIN": True, "MODEST": True, "STILLGOING": True, "JAPANONLY": True,
                                        "P3LOSE": False, "SHELVED": None}, cmp.agrees.to_dict()
        text = report(cmp.reset_index(), labels)
        assert "Agreement: 4/5" in text and "yes <-> no swaps: 1" in text, text
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
