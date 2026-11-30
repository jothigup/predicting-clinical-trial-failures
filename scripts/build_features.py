#!/usr/bin/env python3
"""Step 8: one row of features per cohort drug, using only what was known at its first Phase 2.

    python scripts/build_features.py --db data/trials.duckdb --out output/features

Reads the tables match_drugs.py and build_labels.py leave in the DuckDB file (trials, trial_molecule,
phase2_molecules, drug_labels, aact_*, chembl_*). Writes output/features/drug_features.csv and a
drug_features table.

Leakage rules (see the labelling handoff):
  * Only trials that START on or before first_p2_start + --window-days count. Default 0 = only trials
    that started on or before the first Phase 2 date. --window-days 365 matches the handoff's
    "Phase 2 trials started in the first year" idea, but peeks up to a year past entry.
  * Never use a trial's status, stop reason, results, completion date or ACTUAL enrollment: they are
    written after the trial ends. Terminated trials have small actual enrollment, so actual counts leak
    the outcome. Only ANTICIPATED enrollment is used; trials with ACTUAL enrollment get NaN.
  * ChEMBL route flags (oral, topical...), first_in_class, max_phase and approval year are filled in
    from approved products, so they are left out. Physicochemical properties are fine.
  * Site and country counts are the final registered lists, which can grow or shrink after entry.
    Kept, but flagged in FEATURE_NOTES.
"""
import argparse
from pathlib import Path

import duckdb
import pandas as pd

# Disease areas from MeSH condition terms. First match wins; order matters (oncology first).
DISEASE_AREAS = [
    ("oncology", r"neoplasm|cancer|carcinoma|tumou?r|lymphoma|leukemia|leukaemia|myeloma|melanoma|sarcoma|glioma|blastoma"),
    ("infectious", r"infection|hiv|hepatitis|influenza|tuberculosis|malaria|bacterial|viral|virus|sepsis|covid|fungal|mycoses"),
    ("cardiovascular", r"heart|cardiac|cardio|hypertension|vascular|coronary|myocardial|arrhythmi|atrial|thrombo|stroke|embolism"),
    ("metabolic", r"diabetes|obesity|metabolic|dyslipid|hyperlipid|cholesterol|insulin|fatty liver|nash|gout"),
    ("neuro_psych", r"alzheimer|parkinson|epilep|seizure|multiple sclerosis|neuropath|pain|migraine|depress|schizophren|bipolar|anxiety|autism|nervous system|mental|dementia|sclerosis"),
    ("immunology", r"arthritis|lupus|psoria|crohn|colitis|inflammatory bowel|asthma|dermatitis|autoimmune|allerg|spondyl"),
    ("respiratory", r"pulmonary|lung|copd|respiratory|cystic fibrosis|bronch"),
    ("renal_gi", r"kidney|renal|liver|hepatic|gastro|bowel|intestin|pancrea"),
    ("ophthalmology", r"macular|retin|eye|glaucoma|ocular|uveitis"),
    ("hematology", r"anemia|anaemia|hemophilia|haemophilia|sickle|thalassemia|neutropenia|blood"),
]

FEATURE_NOTES = {
    "n_sites_max": "final registered site list; may change after entry",
    "n_countries_max": "final registered country list; may change after entry",
    "enrollment_planned_max": "ANTICIPATED enrollment only; ACTUAL counts are dropped (leak termination)",
}


def table_exists(con, name: str) -> bool:
    return con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [name]).fetchone()[0] > 0


def area_priority_sql(col: str) -> str:
    """Position of an area in DISEASE_AREAS ('other' last), for deterministic tie-breaks."""
    cases = " ".join(f"WHEN '{name}' THEN {i}" for i, (name, _) in enumerate(DISEASE_AREAS))
    return f"CASE {col} {cases} ELSE {len(DISEASE_AREAS)} END"


def disease_area_sql(col: str) -> str:
    cases = " ".join(f"WHEN regexp_matches({col}, '{pat}') THEN '{name}'" for name, pat in DISEASE_AREAS)
    return f"CASE {cases} ELSE 'other' END"


def build(con, window_days: int = 0) -> pd.DataFrame:
    # Cohort: every drug with a label row that is not excluded. Map chembl_id -> parent_molregno.
    con.execute("""
    CREATE OR REPLACE TEMP TABLE cohort AS
    SELECT l.chembl_id, p.parent_molregno, CAST(l.first_p2_start AS DATE) AS first_p2_start,
           p.molecule_type, p.first_p1_start
    FROM drug_labels l JOIN phase2_molecules p USING (chembl_id)
    WHERE l.exclusion_reason IS NULL OR l.exclusion_reason = '' OR l.exclusion_reason = 'in cohort'
    """)

    # Trials of each drug that started by the cutoff (first Phase 2 + window)
    con.execute(f"""
    CREATE OR REPLACE TEMP TABLE early_trials AS
    SELECT c.parent_molregno, c.first_p2_start, t.*
    FROM cohort c
    JOIN trial_molecule tm ON tm.parent_molregno = c.parent_molregno AND tm.is_study_drug
    JOIN trials t ON t.nct_id = tm.nct_id
    WHERE t.start_date IS NOT NULL
      AND t.start_date <= c.first_p2_start + INTERVAL {int(window_days)} DAY
    """)

    has = {t: table_exists(con, t) for t in
           ("aact_designs", "aact_design_groups", "aact_facilities", "aact_browse_conditions",
            "aact_overall_officials", "aact_eligibilities", "chembl_drug_mechanism",
            "chembl_target_dictionary", "chembl_compound_properties")}
    has_enroll_type = has_col(con, "aact_studies", "enrollment_type")

    # --- trial design of the Phase 2 trials in the window
    design_join = "LEFT JOIN aact_designs d ON d.nct_id = e.nct_id" if has["aact_designs"] else ""
    rand = "bool_or(upper(d.allocation) = 'RANDOMIZED')" if has["aact_designs"] else "NULL"
    masked = "bool_or(upper(coalesce(d.masking,'NONE')) NOT IN ('NONE','NONE_OPEN_LABEL',''))" if has["aact_designs"] else "NULL"
    placebo = ("bool_or(e.nct_id IN (SELECT nct_id FROM aact_design_groups WHERE upper(group_type) LIKE 'PLACEBO%'))"
               if has["aact_design_groups"] else "NULL")
    enroll = ("max(CASE WHEN upper(coalesce(s.enrollment_type,'')) = 'ACTUAL' THEN NULL "
              "ELSE try_cast(s.enrollment AS INTEGER) END)") if has_enroll_type else "NULL"
    p2 = con.execute(f"""
    SELECT e.parent_molregno,
           count(DISTINCT e.nct_id)                           AS n_p2_trials_early,
           bool_or(e.has_p3)                                  AS early_p2_is_p2_3,
           {rand}                                             AS any_randomized,
           {masked}                                           AS any_blinded,
           {placebo}                                          AS any_placebo_arm,
           {enroll}                                           AS enrollment_planned_max
    FROM early_trials e
    {design_join}
    LEFT JOIN aact_studies s ON s.nct_id = e.nct_id
    WHERE e.has_p2
    GROUP BY 1
    """).df()

    # --- sponsor of the first Phase 2 trial, and how many trials that sponsor started before it
    sp = con.execute("""
    WITH first AS (
        SELECT parent_molregno, first_p2_start,
               first(lead_sponsor ORDER BY start_date, nct_id) AS lead_sponsor,   -- ties: lowest NCT id
               first(sponsor_class ORDER BY start_date, nct_id) AS sponsor_class
        FROM early_trials WHERE has_p2 GROUP BY 1, 2
    )
    SELECT f.parent_molregno, f.sponsor_class,
           (SELECT count(*) FROM trials t
             WHERE t.lead_sponsor = f.lead_sponsor AND t.start_date < f.first_p2_start) AS sponsor_prior_trials
    FROM first f
    """).df()

    # --- Phase 1 history before entry
    p1 = con.execute("""
    SELECT c.parent_molregno,
           count(DISTINCT e.nct_id) FILTER (WHERE e.has_p1 AND NOT e.has_p2
                                            AND e.start_date < c.first_p2_start) AS n_p1_before_p2
    FROM cohort c LEFT JOIN early_trials e USING (parent_molregno)
    GROUP BY 1
    """).df()

    parts = [p2, sp, p1]

    # --- sites and countries
    if has["aact_facilities"]:
        parts.append(con.execute("""
        SELECT e.parent_molregno,
               max(n_sites) AS n_sites_max, max(n_countries) AS n_countries_max
        FROM early_trials e
        JOIN (SELECT nct_id, count(*) AS n_sites, count(DISTINCT country) AS n_countries
              FROM aact_facilities GROUP BY 1) f USING (nct_id)
        WHERE e.has_p2 GROUP BY 1
        """).df())

    # --- disease area of the first Phase 2 trial(s): most common area across their MeSH terms
    if has["aact_browse_conditions"]:
        parts.append(con.execute(f"""
        WITH firsts AS (SELECT parent_molregno, nct_id FROM early_trials
                        WHERE has_p2 AND start_date = first_p2_start),
        areas AS (SELECT f.parent_molregno, {disease_area_sql("lower(b.mesh_term)")} AS area
                  FROM firsts f JOIN aact_browse_conditions b USING (nct_id)),
        counts AS (SELECT parent_molregno, area, count(*) AS n FROM areas GROUP BY 1, 2)
        -- most common area; ties go to the earlier area in DISEASE_AREAS (deterministic, unlike mode())
        SELECT parent_molregno, first(area ORDER BY n DESC, {area_priority_sql("area")}) AS disease_area,
               count(*) AS n_disease_areas
        FROM counts GROUP BY 1
        """).df())

    # --- investigator: PI listed, and how many trials that person led before entry (name match)
    if has["aact_overall_officials"]:
        parts.append(con.execute("""
        WITH pis AS (
            SELECT e.parent_molregno, e.first_p2_start, lower(trim(o.name)) AS pi
            FROM early_trials e JOIN aact_overall_officials o USING (nct_id)
            WHERE e.has_p2 AND e.start_date = e.first_p2_start
              AND o.name IS NOT NULL AND NOT regexp_matches(lower(o.name), 'medical director|clinical trials?|study director|call ')
        ),
        prior AS (
            SELECT p.parent_molregno, p.pi,
                   (SELECT count(DISTINCT t.nct_id) FROM aact_overall_officials o2
                     JOIN trials t ON t.nct_id = o2.nct_id
                     WHERE lower(trim(o2.name)) = p.pi AND t.start_date < p.first_p2_start) AS n_prior
            FROM pis p
        )
        SELECT parent_molregno, TRUE AS pi_named, max(n_prior) AS pi_prior_trials_max,
               bool_and(n_prior = 0) AS pi_first_timer
        FROM prior GROUP BY 1
        """).df())

    # --- target / mechanism (ChEMBL)
    if has["chembl_drug_mechanism"]:
        tgt_join = ("LEFT JOIN chembl_target_dictionary td ON td.tid = m.tid"
                    if has["chembl_target_dictionary"] else "")
        tgt_col = "td.target_type" if has["chembl_target_dictionary"] else "NULL"
        # most common action / target type per drug; ties broken alphabetically (deterministic)
        parts.append(con.execute(f"""
        WITH mech AS (
            SELECT c.parent_molregno, m.tid, upper(m.action_type) AS action_type, {tgt_col} AS target_type
            FROM cohort c JOIN chembl_drug_mechanism m ON m.molregno = c.parent_molregno
            {tgt_join}
        ),
        act AS (SELECT parent_molregno, action_type, count(*) AS n FROM mech GROUP BY 1, 2),
        tgt AS (SELECT parent_molregno, target_type, count(*) AS n FROM mech GROUP BY 1, 2)
        SELECT parent_molregno, count(DISTINCT mech.tid) AS n_targets,
               (SELECT first(a.action_type ORDER BY a.n DESC, a.action_type) FROM act a
                 WHERE a.parent_molregno = mech.parent_molregno AND a.action_type IS NOT NULL) AS action_type,
               (SELECT first(t.target_type ORDER BY t.n DESC, t.target_type) FROM tgt t
                 WHERE t.parent_molregno = mech.parent_molregno AND t.target_type IS NOT NULL) AS target_type
        FROM mech GROUP BY 1
        """).df())

    if has["chembl_compound_properties"]:
        want = [c for c in ("mw_freebase", "alogp", "psa", "hba", "hbd", "num_ro5_violations", "qed_weighted")
                if has_col(con, "chembl_compound_properties", c)]
        if want:
            cols = ", ".join(f"try_cast(x.{c} AS DOUBLE) AS {c}" for c in want)
            parts.append(con.execute(f"""
            SELECT c.parent_molregno, {cols}
            FROM cohort c JOIN chembl_compound_properties x ON x.molregno = c.parent_molregno
            """).df())

    base = con.execute("""
    SELECT chembl_id, parent_molregno, molecule_type, year(first_p2_start) AS first_p2_year
    FROM cohort
    """).df()
    for p in parts:
        base = base.merge(p.drop_duplicates("parent_molregno"), on="parent_molregno", how="left")

    # Fill counts/flags that are absent because nothing matched
    for c in ("n_p1_before_p2", "n_p2_trials_early", "pi_prior_trials_max"):
        if c in base:
            base[c] = base[c].fillna(0).astype(int)
    if "pi_named" in base:
        base["pi_named"] = base["pi_named"].fillna(False).astype(bool)
    base["had_p1_registered"] = base["n_p1_before_p2"] > 0
    base["sponsor_industry"] = base.get("sponsor_class").eq("INDUSTRY") if "sponsor_class" in base else False
    return base.drop(columns=["parent_molregno"])


def has_col(con, table: str, col: str) -> bool:
    return con.execute("SELECT count(*) FROM information_schema.columns WHERE table_name = ? AND column_name = ?",
                       [table, col]).fetchone()[0] > 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/trials.duckdb", type=Path)
    ap.add_argument("--out", default="output/features", type=Path)
    ap.add_argument("--window-days", default=0, type=int,
                    help="count trials starting up to this many days after the first Phase 2 (default 0)")
    ap.add_argument("--labels-csv", default=None, type=Path,
                    help="use this labels file (e.g. Jothi's committed drug_labels.csv) as the cohort instead of "
                         "the drug_labels table, so features match the labels exactly")
    a = ap.parse_args()
    con = duckdb.connect(str(a.db))
    if a.labels_csv:
        con.execute("CREATE OR REPLACE TEMP TABLE drug_labels AS SELECT * FROM read_csv_auto(?, all_varchar=true)",
                    [str(a.labels_csv)])
    df = build(con, a.window_days)
    con.execute("CREATE OR REPLACE TABLE drug_features AS SELECT * FROM df")
    a.out.mkdir(parents=True, exist_ok=True)
    df.to_csv(a.out / "drug_features.csv", index=False)
    with open(a.out / "feature_summary.txt", "w") as f:
        f.write(f"window_days={a.window_days}; {len(df)} drugs; {df.shape[1] - 1} features\n\n")
        f.write(df.describe(include="all").T.to_string())
        f.write("\n\nNotes:\n" + "\n".join(f"  {k}: {v}" for k, v in FEATURE_NOTES.items()) + "\n")
    print(f"{len(df)} drugs x {df.shape[1] - 1} features -> {a.out / 'drug_features.csv'}")


if __name__ == "__main__":
    main()
