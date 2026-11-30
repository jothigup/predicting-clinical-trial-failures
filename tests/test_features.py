#!/usr/bin/env python3
"""Tests for build_features.py on a tiny synthetic database. Mainly checks that nothing after the
first Phase 2 leaks into the features.

    python tests/test_features.py
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = next((d for d in (HERE.parent / "scripts", HERE.parent) if (d / "build_features.py").exists()), HERE.parent)
sys.path.insert(0, str(ROOT))
from build_features import build  # noqa: E402

# nct, drug, phases, start, sponsor, sponsor_class, enrollment, enrollment_type
TRIALS = [
    ("P1A", 1, "PHASE1", "2009-01-01", "BigPharma", "INDUSTRY", 20, "ACTUAL"),
    ("P2A", 1, "PHASE2", "2010-01-01", "BigPharma", "INDUSTRY", 120, "ANTICIPATED"),
    ("P2B", 1, "PHASE2", "2010-06-01", "BigPharma", "INDUSTRY", 999, "ANTICIPATED"),   # after entry
    ("P3A", 1, "PHASE3", "2012-01-01", "BigPharma", "INDUSTRY", 800, "ACTUAL"),        # after entry
    ("P2C", 2, "PHASE2", "2013-01-01", "TinyBio", "INDUSTRY", 15, "ACTUAL"),           # actual -> dropped
    ("OLD", 3, "PHASE2", "2005-01-01", "BigPharma", "INDUSTRY", 50, "ACTUAL"),         # sponsor history
]
OFFICIALS = [("P2A", "Dr Ann Lee"), ("OLD", "Dr Ann Lee"), ("P2C", "Medical Director")]
MESH = [("P2A", "Breast Neoplasms"), ("P2C", "Diabetes Mellitus, Type 2")]


def make_db():
    con = duckdb.connect()
    t = pd.DataFrame(TRIALS, columns=["nct_id", "drug", "phase", "start", "sponsor", "cls", "enr", "etype"])
    t["start_date"] = pd.to_datetime(t["start"]).dt.date
    trials = pd.DataFrame({
        "nct_id": t.nct_id, "start_date": t.start_date, "lead_sponsor": t.sponsor, "sponsor_class": t.cls,
        "has_p1": t.phase.str.contains("1"), "has_p2": t.phase.str.contains("2"),
        "has_p3": t.phase.str.contains("3")})
    studies = pd.DataFrame({"nct_id": t.nct_id, "enrollment": t.enr.astype(str), "enrollment_type": t.etype})
    tm = pd.DataFrame({"nct_id": t.nct_id, "parent_molregno": t.drug, "is_study_drug": True})
    p2m = pd.DataFrame({"chembl_id": ["C1", "C2"], "parent_molregno": [1, 2],
                        "molecule_type": ["Antibody", "Small molecule"], "first_p1_start": [None, None]})
    labels = pd.DataFrame({"chembl_id": ["C1", "C2"], "first_p2_start": ["2010-01-01", "2013-01-01"],
                           "exclusion_reason": [None, None]})
    designs = pd.DataFrame({"nct_id": ["P2A", "P2B", "P2C"], "allocation": ["RANDOMIZED", "RANDOMIZED", "NA"],
                            "masking": ["DOUBLE", "NONE", "NONE"]})
    groups = pd.DataFrame({"nct_id": ["P2A", "P2B"], "group_type": ["PLACEBO_COMPARATOR", "EXPERIMENTAL"]})
    fac = pd.DataFrame({"nct_id": ["P2A", "P2A", "P2B", "P2B", "P2B"],
                        "country": ["US", "France", "US", "US", "US"]})
    off = pd.DataFrame(OFFICIALS, columns=["nct_id", "name"])
    mesh = pd.DataFrame(MESH, columns=["nct_id", "mesh_term"])
    for name, df in [("trials", trials), ("aact_studies", studies), ("trial_molecule", tm),
                     ("phase2_molecules", p2m), ("drug_labels", labels), ("aact_designs", designs),
                     ("aact_design_groups", groups), ("aact_facilities", fac),
                     ("aact_overall_officials", off), ("aact_browse_conditions", mesh)]:
        con.register("tmp", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp")
        con.unregister("tmp")
    return con


def main():
    f = build(make_db(), window_days=0).set_index("chembl_id")
    a, b = f.loc["C1"], f.loc["C2"]
    checks = [
        ("only the entry Phase 2 counts with window 0", a.n_p2_trials_early == 1),
        ("later Phase 2 enrollment (999) not used", a.enrollment_planned_max == 120),
        ("Phase 3 after entry not seen", not a.early_p2_is_p2_3),
        ("Phase 1 before entry counted", a.n_p1_before_p2 == 1 and a.had_p1_registered),
        ("randomized / blinded / placebo from entry trial", a.any_randomized and a.any_blinded and a.any_placebo_arm),
        ("sites: 2 sites, 2 countries", a.n_sites_max == 2 and a.n_countries_max == 2),
        ("sponsor history counts earlier trials only", a.sponsor_prior_trials == 2),
        ("disease area from MeSH", a.disease_area == "oncology" and b.disease_area == "metabolic"),
        ("PI prior trials before entry", a.pi_named and a.pi_prior_trials_max == 1 and not a.pi_first_timer),
        ("generic 'Medical Director' is not a PI", not b.pi_named),
        ("ACTUAL enrollment dropped", pd.isna(b.enrollment_planned_max)),
        ("industry flag", a.sponsor_industry and b.sponsor_industry),
    ]
    again = build(make_db(), window_days=0).set_index("chembl_id")
    checks.append(("same input gives the same features (ties broken deterministically)",
                   f.astype(str).equals(again.astype(str))))
    con = make_db()   # tie: C2's entry trial gets one oncology term next to its diabetes term
    con.execute("INSERT INTO aact_browse_conditions VALUES ('P2C', 'Lung Neoplasms')")
    tie = build(con, window_days=0).set_index("chembl_id").loc["C2"]
    checks.append(("area tie goes to the earlier area in DISEASE_AREAS (oncology before metabolic)",
                   tie.disease_area == "oncology" and tie.n_disease_areas == 2))
    f365 = build(make_db(), window_days=365).set_index("chembl_id").loc["C1"]
    checks.append(("window 365 picks up the second Phase 2", f365.n_p2_trials_early == 2
                   and f365.enrollment_planned_max == 999))
    bad = [n for n, ok in checks if not ok]
    for n, ok in checks:
        print(("ok   " if ok else "FAIL ") + n)
    if bad:
        sys.exit(1)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
