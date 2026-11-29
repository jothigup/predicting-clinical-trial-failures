#!/usr/bin/env python3
"""Label each Phase 2 drug: did it advance, fail, or is it still in progress? And did it reach market?

Run after match_drugs.py (and, optionally, build_approvals.py and fetch_results.py):
    python build_labels.py --db data/trials.duckdb --out output/labels

Two labels per drug (drug level; all of a drug's trials count, whatever the disease):

  phase2_label   (from the trial registry)
    advanced     a Phase 3 (or Phase 2/3) trial started on/after its first Phase 2, or it was approved
    failed       not advanced, no trial still running, and no trial activity for --gap-years
                 (default 3) since its last trial ended
    in_progress  anything else (recent activity, trials still running) - not counted as failure

  market_label   (from regulator approvals: build_approvals.py tables if present, plus ChEMBL)
    approved     approved by any regulator on/after its first Phase 2 (regulators listed per drug)
    not_approved no approval, no trial still running, no activity for --gap-years
    in_progress  anything else

Cohort (others are kept in the file with label 'excluded' and the reason):
  - first Phase 2 start between --from-year and --to-year (default 2008-2019)
  - not already approved before its first Phase 2 (repurposed drugs; ChEMBL year or a regulator date)
  - no Phase 3 before its first Phase 2

  success        FINAL yes/no: yes = approved after its first Phase 2 and the approval held (not withdrawn
                 everywhere for safety or a failed confirmatory trial); no = never approved, or approval
                 withdrawn for those reasons; blank = in progress / excluded (leave out of training)

  trials_worked  MAIN yes/no: did the trials work? yes = the evidence was strong enough to justify approval
                 or further development (approved and durable; or a Phase 3 met its primary endpoint per
                 posted results, even if never filed); no = it wasn't (failed endpoints, efficacy/safety
                 stops, refusals, approval withdrawn; and - inferred - development simply stopped, including
                 a positive-but-modest Phase 2 followed by discontinuation); blank = in progress, approved
                 somewhere with no date, or excluded.
                 trials_worked_evidence: confirmed (approval, posted results, stated stop reason, refusal)
                 or inferred (development stopped without a stated reason). trials_worked_reason says which.
                 Uses trial_results from fetch_results.py if present.

Activity (what keeps a drug "in progress"): industry-sponsored trials only by default; academic / government
trials of a shelved drug don't. Drugs with no industry trials fall back to all trials. --activity all
restores the old rule; phase2_label_all_sponsors always holds the old rule's label for comparison.

Also classifies why each stopped Phase 2 trial stopped (efficacy, safety, enrollment, business, other)
and gives each drug a primary stop reason.

Outputs in --out: drug_labels.csv, label_summary.txt, spot_check.csv, trial_stop_reasons.csv,
possible_missing_approvals.csv ('no' drugs whose trials ran mostly outside the markets we load)
"""
import argparse
import re
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

LABELS_VERSION = "v4"

ONGOING = ("RECRUITING", "NOT_YET_RECRUITING", "ACTIVE_NOT_RECRUITING", "ENROLLING_BY_INVITATION",
           "SUSPENDED", "AVAILABLE")
STOPPED = ("TERMINATED", "WITHDRAWN", "SUSPENDED")

# Stop-reason rules: first matching category wins, in this order.
STOP_RULES = [
    ("safety", re.compile(r"safety|adverse|toxicit|side[- ]effect|\bdeaths?\b|\bdied\b|tolerab|\bsaes?\b|"
                          r"hepatotox|cardiotox|risk[- ]benefit|benefit[- ]risk|clinical hold", re.I)),
    ("efficacy", re.compile(r"futil|efficac|lack of (benefit|response|activity|effect)|ineffective|"
                            r"no (clinical )?(benefit|response|activity|effect)|did not (meet|show|reach)|"
                            r"(primary )?end ?point|interim analysis|insufficient (response|activity|efficacy)|"
                            r"not effective|negative results?|disease progression", re.I)),
    ("enrollment", re.compile(r"accru|enrol|recruit|slow|low (number|participation)|"
                              r"(lack|shortage|insufficient|inadequate) of (eligible )?(participants|patients|subjects)|"
                              r"\bfeasib", re.I)),
    ("business", re.compile(r"sponsor|business|strateg|fund|financ|company|portfolio|priorit|commercial|"
                            r"acqui|merger|budget|licens|development (program|programme)? ?(discontinued|stopped)|"
                            r"drug supply|supply of (study )?drug|terminated by", re.I)),
    ("other", re.compile(r".+", re.S)),
]


def classify_stop(text) -> str:
    if text is None or (isinstance(text, float) and pd.isna(text)) or not str(text).strip():
        return "no reason given"
    for label, rx in STOP_RULES:
        if rx.search(str(text)):
            return label
    return "other"


def as_of_date(con, given):
    if given:
        return pd.Timestamp(given).date()
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    for t, col in (("ctgov_snapshot_info", "built_at"), ("load_info", "loaded_at")):
        if t in tables:
            v = con.execute(f"SELECT max({col}) FROM {t}").fetchall()[0][0]
            if v is not None:
                return pd.Timestamp(v).date()
    return date.today()


def build(con, gap_years: float, from_year: int, to_year: int, as_of: date, activity: str = "industry") -> pd.DataFrame:
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    for needed in ("phase2_molecules", "trial_molecule", "trials"):
        if needed not in tables:
            raise SystemExit(f"Table {needed} not found - run match_drugs.py first.")
    has_approvals = "drug_approval_events" in tables
    has_durability = "drug_approvals" in tables and "durable_approval" in {
        r[0] for r in con.execute("SELECT column_name FROM information_schema.columns "
                                  "WHERE table_name = 'drug_approvals'").fetchall()}
    has_results = "trial_results" in tables

    # Trial-level stop reasons
    stops = con.execute(f"""
        SELECT t.nct_id, t.overall_status, t.why_stopped, t.has_p2, t.has_p3, t.start_date, t.sponsor_class
        FROM trials t WHERE t.overall_status IN {STOPPED}
    """).df()
    stops["stop_reason"] = stops["why_stopped"].map(classify_stop)
    con.register("stops_df", stops[["nct_id", "stop_reason"]])
    con.execute("CREATE OR REPLACE TABLE trial_stop_reasons AS SELECT * FROM stops_df")
    con.unregister("stops_df")

    approvals_sql = """
        SELECT drug_molregno AS parent_molregno, min(approval_date) AS first_approval_date,
               string_agg(DISTINCT regulator, '; ' ORDER BY regulator) AS regulators
        FROM drug_approval_events WHERE event = 'approved' AND approval_date IS NOT NULL GROUP BY 1
    """ if has_approvals else """
        SELECT NULL::BIGINT AS parent_molregno, NULL::DATE AS first_approval_date, NULL::VARCHAR AS regulators
        WHERE FALSE
    """

    # built outside the f-string below: Python < 3.12 does not allow nested triple quotes in f-strings
    res_sql = ("""
            SELECT c.parent_molregno,
                   bool_or(tm.has_p3 AND r.primary_result = 'met' AND tm.start_date >= c.first_p2_start) AS p3_met,
                   bool_or(tm.has_p3 AND r.primary_result = 'not_met' AND tm.start_date >= c.first_p2_start)
                       AS p3_not_met,
                   bool_or(tm.has_p2 AND NOT tm.has_p3 AND r.primary_result = 'met') AS p2_met,
                   bool_or(tm.has_p2 AND NOT tm.has_p3 AND r.primary_result = 'not_met') AS p2_not_met,
                   count(DISTINCT tm.nct_id) FILTER (WHERE r.has_results) AS n_trials_with_results
            FROM cohort c JOIN tm USING (parent_molregno) JOIN trial_results r USING (nct_id)
            GROUP BY 1""" if has_results else """
            SELECT NULL::BIGINT AS parent_molregno, NULL::BOOLEAN AS p3_met, NULL::BOOLEAN AS p3_not_met,
                   NULL::BOOLEAN AS p2_met, NULL::BOOLEAN AS p2_not_met, NULL::BIGINT AS n_trials_with_results
            WHERE FALSE""")
    refusal_sql = ("SELECT DISTINCT drug_molregno AS parent_molregno, TRUE AS refused FROM drug_approval_events "
                     "WHERE event = 'refused'" if has_approvals else
                     "SELECT NULL::BIGINT AS parent_molregno, NULL::BOOLEAN AS refused WHERE FALSE")
    df = con.execute(f"""
        WITH tm AS (
            SELECT tm.parent_molregno, t.*
            FROM trial_molecule tm JOIN trials t USING (nct_id)
            WHERE tm.is_study_drug AND t.study_type = 'INTERVENTIONAL'
        ),
        cohort AS (
            SELECT parent_molregno, chembl_id, pref_name, molecule_type, chembl_max_phase,
                   chembl_first_approval_year, first_p2_start, approved_before_p2_entry,
                   n_p2_trials, n_p2_terminated, n_p2_withdrawn, n_p2_completed, n_p2_ongoing, n_p2_industry
            FROM phase2_molecules
        ),
        p3 AS (
            SELECT c.parent_molregno,
                   min(tm.start_date) FILTER (WHERE tm.start_date >= c.first_p2_start) AS first_p3_after_p2,
                   min(tm.start_date) FILTER (WHERE tm.start_date < c.first_p2_start) AS first_p3_before_p2,
                   bool_or(tm.has_p2 AND tm.start_date >= c.first_p2_start) AS any_p2_3_after_p2,
                   bool_or(NOT tm.has_p2 AND tm.start_date >= c.first_p2_start) AS any_pure_p3_after_p2
            FROM cohort c JOIN tm USING (parent_molregno)
            WHERE tm.has_p3
            GROUP BY 1
        ),
        activity AS (
            SELECT parent_molregno,
                   bool_or(overall_status IN {ONGOING}) AS any_ongoing_all,
                   max(CASE WHEN overall_status IN {ONGOING} THEN NULL
                            ELSE coalesce(completion_date, start_date) END) AS last_activity_all,
                   -- industry-sponsored trials only: academic / government trials of a shelved drug
                   -- shouldn't keep it "in progress"
                   coalesce(bool_or(overall_status IN {ONGOING}) FILTER (WHERE sponsor_class = 'INDUSTRY'), FALSE)
                       AS any_ongoing_industry,
                   max(CASE WHEN overall_status IN {ONGOING} THEN NULL
                            ELSE coalesce(completion_date, start_date) END) FILTER (WHERE sponsor_class = 'INDUSTRY')
                       AS last_activity_industry,
                   count(DISTINCT nct_id) FILTER (WHERE sponsor_class = 'INDUSTRY') AS n_industry_trials,
                   count(DISTINCT nct_id) AS n_trials_all_phases
            FROM tm GROUP BY 1
        ),
        res AS ({res_sql}),
        p3stop AS (
            SELECT c.parent_molregno,
                   bool_or(s.stop_reason IN ('efficacy', 'safety')) AS p3_stopped_efficacy_or_safety
            FROM cohort c JOIN tm USING (parent_molregno) JOIN trial_stop_reasons s USING (nct_id)
            WHERE tm.has_p3 AND tm.start_date >= c.first_p2_start
            GROUP BY 1
        ),
        refusal AS ({refusal_sql}),
        appr AS ({approvals_sql}),
        dur AS ({"SELECT drug_molregno AS parent_molregno, approval_type, current_status, withdrawal_reason, "
                 "durable_approval FROM drug_approvals" if has_durability else
                 "SELECT NULL::BIGINT AS parent_molregno, NULL::VARCHAR AS approval_type, "
                 "NULL::VARCHAR AS current_status, NULL::VARCHAR AS withdrawal_reason, "
                 "NULL::BOOLEAN AS durable_approval WHERE FALSE"})
        SELECT c.*, p3.first_p3_after_p2, p3.first_p3_before_p2,
               dur.approval_type, dur.current_status, dur.withdrawal_reason, dur.durable_approval,
               coalesce(p3.any_p2_3_after_p2 AND NOT coalesce(p3.any_pure_p3_after_p2, FALSE), FALSE)
                   AS advanced_only_via_phase2_3,
               a.any_ongoing_all, a.last_activity_all, a.any_ongoing_industry, a.last_activity_industry,
               coalesce(a.n_industry_trials, 0) AS n_industry_trials, a.n_trials_all_phases,
               appr.first_approval_date AS regulator_first_approval_date, appr.regulators,
               coalesce(res.p3_met, FALSE) AS p3_primary_met, coalesce(res.p3_not_met, FALSE) AS p3_primary_not_met,
               coalesce(res.p2_met, FALSE) AS p2_primary_met, coalesce(res.p2_not_met, FALSE) AS p2_primary_not_met,
               coalesce(res.n_trials_with_results, 0) AS n_trials_with_results,
               coalesce(p3stop.p3_stopped_efficacy_or_safety, FALSE) AS p3_stopped_efficacy_or_safety,
               coalesce(refusal.refused, FALSE) AS refused_by_regulator
        FROM cohort c
        LEFT JOIN p3 USING (parent_molregno)
        LEFT JOIN activity a USING (parent_molregno)
        LEFT JOIN appr USING (parent_molregno)
        LEFT JOIN dur USING (parent_molregno)
        LEFT JOIN res USING (parent_molregno)
        LEFT JOIN p3stop USING (parent_molregno)
        LEFT JOIN refusal USING (parent_molregno)
    """).df()
    # Which trials count as "activity": industry-sponsored only (default), falling back to all trials for
    # drugs that never had an industry trial (e.g. academic-only compounds)
    use_ind = (activity == "industry") & (df["n_industry_trials"] > 0)
    df["activity_basis"] = "all trials"
    df.loc[use_ind, "activity_basis"] = "industry trials"
    df.loc[(activity == "industry") & ~use_ind, "activity_basis"] = "all trials (no industry trials)"
    df["any_ongoing"] = df["any_ongoing_industry"].where(use_ind, df["any_ongoing_all"])
    df["last_activity_date"] = df["last_activity_industry"].where(use_ind, df["last_activity_all"])

    # Drug-level stop reasons over its Phase 2 trials
    p2_stops = con.execute("""
        SELECT tm.parent_molregno, s.stop_reason, count(DISTINCT t.nct_id) AS n
        FROM trial_molecule tm JOIN trials t USING (nct_id) JOIN trial_stop_reasons s USING (nct_id)
        WHERE tm.is_study_drug AND t.has_p2
        GROUP BY 1, 2
    """).df()
    priority = ["safety", "efficacy", "enrollment", "business", "other", "no reason given"]
    counts = (p2_stops.pivot_table(index="parent_molregno", columns="stop_reason", values="n", fill_value=0)
              if len(p2_stops) else pd.DataFrame())
    df = df.set_index("parent_molregno")
    for reason in priority:
        df[f"n_p2_stopped_{reason.replace(' ', '_')}"] = (counts[reason] if reason in counts else 0)
    df = df.fillna({c: 0 for c in df.columns if c.startswith("n_p2_stopped_")})
    stop_cols = [f"n_p2_stopped_{r.replace(' ', '_')}" for r in priority]
    df["primary_stop_reason"] = df[stop_cols].apply(
        lambda r: next((p for p, c in zip(priority, stop_cols) if r[c] > 0), None), axis=1)
    df = df.reset_index()

    # Approval evidence: regulators (if loaded) or ChEMBL approval year
    p2_start = pd.to_datetime(df["first_p2_start"])
    reg_date = pd.to_datetime(df["regulator_first_approval_date"])
    chembl_year = pd.to_numeric(df["chembl_first_approval_year"], errors="coerce")
    # NB: nullable columns give <NA> for "no approval year"; treat that as not approved
    reg_after = (reg_date >= p2_start).fillna(False).astype(bool)
    chembl_after = (chembl_year >= p2_start.dt.year).fillna(False).astype(bool)
    df["approved_after_p2"] = reg_after | chembl_after
    df["approval_source"] = None
    df.loc[reg_after, "approval_source"] = "regulators"
    df.loc[chembl_after & ~reg_after, "approval_source"] = "ChEMBL only"
    df["first_approval_after_p2"] = reg_date.where(reg_after)
    df.loc[chembl_after & ~reg_after, "first_approval_after_p2"] = \
        pd.to_datetime(chembl_year.astype("Int64").astype(str) + "-07-01", errors="coerce")

    # Exclusions
    excl = pd.Series(None, index=df.index, dtype="object")
    excl[p2_start.isna()] = "no Phase 2 start date"
    reg_before = (reg_date < p2_start).fillna(False).astype(bool)        # regulator approval before Phase 2
    excl[excl.isna() & (df["approved_before_p2_entry"].fillna(False).astype(bool) | reg_before)] = \
        "approved before first Phase 2"
    outside = ((p2_start.dt.year < from_year) | (p2_start.dt.year > to_year)).fillna(False).astype(bool)
    excl[excl.isna() & outside] = f"first Phase 2 outside {from_year}-{to_year}"
    excl[excl.isna() & df["first_p3_before_p2"].notna()] = "Phase 3 before first Phase 2"
    df["exclusion_reason"] = excl

    as_of_ts = pd.Timestamp(as_of)
    years_since = lambda col: ((as_of_ts - pd.to_datetime(df[col])).dt.days / 365.25).round(1)
    df["years_since_last_activity"] = years_since("last_activity_date")
    df["years_since_last_activity_all"] = years_since("last_activity_all")

    def dormant_for(gap, basis="chosen"):
        ongoing_col, years_col = (("any_ongoing", "years_since_last_activity") if basis == "chosen"
                                  else ("any_ongoing_all", "years_since_last_activity_all"))
        ongoing = df[ongoing_col].astype("boolean").fillna(False).astype(bool)
        return (~ongoing & (df[years_col] >= gap)).fillna(False).astype(bool)

    def phase2_label(gap, basis="chosen"):
        advanced = (df["first_p3_after_p2"].notna() | df["approved_after_p2"]).astype(bool)
        dormant = dormant_for(gap, basis)
        lab = pd.Series("in_progress", index=df.index)
        lab[advanced] = "advanced"
        lab[~advanced & dormant] = "failed"
        lab[df["exclusion_reason"].notna()] = "excluded"
        return lab

    def market_label(gap):
        dormant = dormant_for(gap)
        lab = pd.Series("in_progress", index=df.index)
        lab[df["approved_after_p2"]] = "approved"
        lab[~df["approved_after_p2"] & dormant] = "not_approved"
        lab[df["exclusion_reason"].notna()] = "excluded"
        return lab

    df["phase2_label"] = phase2_label(gap_years)
    df["market_label"] = market_label(gap_years)
    df["advanced_via"] = None
    df.loc[df.phase2_label == "advanced", "advanced_via"] = "phase 3"
    df.loc[(df.phase2_label == "advanced") & df["advanced_only_via_phase2_3"].fillna(False).astype(bool),
           "advanced_via"] = "phase 2/3 trial only"
    df.loc[(df.phase2_label == "advanced") & df["first_p3_after_p2"].isna(), "advanced_via"] = "approved without phase 3"
    for g in (2, 5):
        df[f"phase2_label_gap{g}"] = phase2_label(g)
        df[f"market_label_gap{g}"] = market_label(g)
    # Final yes/no: got through development to an approval that held.
    #   yes = approved after first Phase 2 and the approval is durable (not withdrawn everywhere for safety or
    #         a failed confirmatory trial; durability unknown -> counted as durable)
    #   no  = never approved (failed in Phase 2, Phase 3 or review), or approval withdrawn for those reasons
    #   blank = in progress or excluded - leave these out of training
    durable = df["durable_approval"].astype("boolean").fillna(True).astype(bool)
    df["success"] = pd.Series(pd.NA, index=df.index, dtype="object")
    df.loc[(df.market_label == "approved") & durable, "success"] = "yes"
    df.loc[(df.market_label == "approved") & ~durable, "success"] = "no"
    df.loc[df.market_label == "not_approved", "success"] = "no"
    df["success_reason"] = None
    df.loc[df.success == "yes", "success_reason"] = "approved, approval still stands"
    df.loc[(df.success == "no") & (df.phase2_label == "failed"), "success_reason"] = "failed in Phase 2"
    df.loc[(df.success == "no") & (df.phase2_label == "advanced") & (df.market_label == "not_approved"),
           "success_reason"] = "advanced past Phase 2, never approved"
    df.loc[(df.success == "no") & (df.market_label == "approved"), "success_reason"] = \
        "approved, then withdrawn: " + df["withdrawal_reason"].fillna("")
    df.loc[(df.success == "no") & df.success_reason.isna(), "success_reason"] = "not approved"
    # Approved somewhere per ChEMBL (max phase 4) but no regulator approval and no year in our data:
    # e.g. approvals in Japan, China, Russia/Ukraine. Can't tell if before or after Phase 2 -> leave unlabelled.
    in_cohort = df["exclusion_reason"].isna()
    date_unknown = (in_cohort & ~df["approved_after_p2"] & df["regulator_first_approval_date"].isna()
                    & pd.to_numeric(df["chembl_first_approval_year"], errors="coerce").isna()
                    & (pd.to_numeric(df["chembl_max_phase"], errors="coerce") >= 4))
    df["approved_date_unknown"] = date_unknown
    df.loc[date_unknown, "market_label"] = "approved (date unknown)"
    df.loc[date_unknown, ["success", "success_reason"]] = [pd.NA, "approved somewhere, date unknown"]

    df["phase2_label_all_sponsors"] = phase2_label(gap_years, basis="all")   # old activity rule, for comparison

    # ---- MAIN LABEL: did the trials work? ----
    # yes = evidence was strong enough to justify approval or further development; no = it wasn't.
    # Modest efficacy followed by discontinuation counts as "no". Blank = in progress / unknown / excluded.
    tw = pd.Series(pd.NA, index=df.index, dtype="object")
    tier = pd.Series(pd.NA, index=df.index, dtype="object")
    why = pd.Series(pd.NA, index=df.index, dtype="object")

    def setv(mask, value, ev, reason):
        m = mask & tw.isna() & why.isna()
        tw[m], tier[m], why[m] = value, ev, reason

    durable_b = df["durable_approval"].astype("boolean").fillna(True).astype(bool)
    approved = df["approved_after_p2"] & in_cohort
    p2_fail_conf = df["p2_primary_not_met"] | (df["n_p2_stopped_efficacy"] > 0) | (df["n_p2_stopped_safety"] > 0)
    p3_fail_conf = df["p3_primary_not_met"] | df["p3_stopped_efficacy_or_safety"] | df["refused_by_regulator"]
    setv(~in_cohort, pd.NA, pd.NA, "excluded: " + df["exclusion_reason"].fillna(""))
    setv(approved & ~durable_b, "no", "confirmed", "approved, then withdrawn: " + df["withdrawal_reason"].fillna(""))
    setv(approved & durable_b, "yes", "confirmed", "approved")
    setv(date_unknown, pd.NA, pd.NA, "approved somewhere, date unknown")
    setv(in_cohort & df["p3_primary_met"], "yes", "confirmed", "Phase 3 primary endpoint met (posted results)")
    adv = in_cohort & (df.phase2_label == "advanced")
    setv(adv & (df.market_label == "in_progress"), pd.NA, pd.NA, "in progress (past Phase 2)")
    setv(adv & p3_fail_conf, "no", "confirmed",
         "Phase 3 failed: " + pd.Series(
             ["primary endpoint not met" if a else "stopped for efficacy/safety" if b else "refused by regulator"
              for a, b in zip(df["p3_primary_not_met"], df["p3_stopped_efficacy_or_safety"])], index=df.index))
    setv(adv, "no", "inferred", "reached Phase 3, never approved, no posted results")
    failed = in_cohort & (df.phase2_label == "failed")
    setv(failed & p2_fail_conf, "no", "confirmed",
         "Phase 2 failed: " + pd.Series(
             ["primary endpoint not met" if a else "stopped for efficacy/safety"
              for a in df["p2_primary_not_met"]], index=df.index))
    setv(failed & df["p2_primary_met"], "no", "inferred",
         "Phase 2 positive on a primary endpoint but development stopped (modest efficacy or strategic)")
    setv(failed & (df["n_p2_stopped_business"] > 0), "no", "inferred", "development stopped (business decision stated)")
    setv(failed, "no", "inferred", "development stopped, no reason given")
    setv(in_cohort, pd.NA, pd.NA, "in progress")
    df["trials_worked"], df["trials_worked_evidence"], df["trials_worked_reason"] = tw, tier, why

    df["industry_share_p2"] = (df["n_p2_industry"] / df["n_p2_trials"]).round(2)
    df["first_p2_year"] = p2_start.dt.year.astype("Int64")
    return df


# "Covered" countries: ones where a drug that reached market would show up in our approval data. That's the US,
# Canada, the EU/EEA (FDA, EMA, Health Canada), Japan when PMDA dates are loaded, and countries where Western
# companies run trials but whose approvals nearly always follow an FDA/EMA one (UK, Switzerland, Australia,
# New Zealand, Israel). Drugs tested only outside these are where approvals we can't see are most likely.
COVERED_COUNTRIES = {"United Kingdom", "Switzerland", "Australia", "New Zealand", "Israel",
    "United States", "Canada", "Austria", "Belgium", "Bulgaria", "Croatia", "Cyprus", "Czechia", "Czech Republic",
    "Denmark", "Estonia", "Finland", "France", "Germany", "Greece", "Hungary", "Ireland", "Italy", "Latvia",
    "Lithuania", "Luxembourg", "Malta", "Netherlands", "Poland", "Portugal", "Romania", "Slovakia", "Slovenia",
    "Spain", "Sweden", "Iceland", "Liechtenstein", "Norway"}


def possible_missing_approvals(con, df: pd.DataFrame) -> pd.DataFrame:
    """'No' drugs whose trials mostly ran only outside the markets we load: check these for approvals
    in Japan, China, Korea etc. and add any you find to approvals_manual.csv."""
    cols = ["chembl_id", "pref_name", "trials_worked_reason", "n_trials", "share_trials_outside_covered",
            "countries", "chembl_max_phase", "first_p2_year", "last_activity_date"]
    tables = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    if "aact_facilities" not in tables:
        return pd.DataFrame(columns=cols)
    no = df[df.trials_worked == "no"][["parent_molregno"]]
    covered = set(COVERED_COUNTRIES)
    if "drug_approval_events" in tables and con.execute(
            "SELECT count(*) FROM drug_approval_events WHERE regulator = 'PMDA'").fetchall()[0][0]:
        covered.add("Japan")
    con.register("no_df", no)
    con.register("cov_df", pd.DataFrame({"country": sorted(covered)}))
    per_drug = con.execute("""
        WITH tr AS (
            SELECT tm.parent_molregno, f.nct_id,
                   bool_or(f.country IN (SELECT country FROM cov_df)) AS any_covered,
                   string_agg(DISTINCT f.country, '; ') AS countries
            FROM no_df JOIN trial_molecule tm USING (parent_molregno)
            JOIN aact_facilities f USING (nct_id)
            WHERE tm.is_study_drug AND f.country IS NOT NULL
            GROUP BY 1, 2)
        SELECT parent_molregno, count(*) AS n_trials,
               round(avg(CASE WHEN any_covered THEN 0 ELSE 1 END), 2) AS share_trials_outside_covered,
               string_agg(DISTINCT countries, '; ') AS countries
        FROM tr GROUP BY 1
    """).df()
    con.unregister("no_df")
    con.unregister("cov_df")
    out = df.merge(per_drug, on="parent_molregno")
    out = out[out.share_trials_outside_covered > 0.5]          # most trials ran only outside covered markets
    out["countries"] = out["countries"].map(lambda c: "; ".join(sorted(set(str(c).split("; ")))))
    return out.sort_values(["share_trials_outside_covered", "n_trials"], ascending=False)[cols]


def write_outputs(con, df: pd.DataFrame, out: Path, gap: float, years, as_of, has_approvals: bool):
    out.mkdir(parents=True, exist_ok=True)
    cols = ["chembl_id", "pref_name", "molecule_type", "first_p2_start", "first_p2_year",
            "trials_worked", "trials_worked_evidence", "trials_worked_reason", "success", "success_reason", "phase2_label", "advanced_via", "market_label", "exclusion_reason",
            "first_p3_after_p2", "first_approval_after_p2", "approval_source", "regulators", "approval_type",
            "current_status", "withdrawal_reason", "durable_approval", "approved_date_unknown", "activity_basis", "n_industry_trials", "any_ongoing",
            "last_activity_date", "years_since_last_activity", "phase2_label_all_sponsors",
            "p2_primary_met", "p2_primary_not_met", "p3_primary_met", "p3_primary_not_met",
            "n_trials_with_results", "p3_stopped_efficacy_or_safety", "refused_by_regulator",
            "primary_stop_reason", "n_p2_trials", "n_p2_completed", "n_p2_terminated", "n_p2_withdrawn",
            "n_p2_ongoing", "industry_share_p2", "n_trials_all_phases", "chembl_max_phase",
            "chembl_first_approval_year", "phase2_label_gap2", "phase2_label_gap5", "market_label_gap2",
            "market_label_gap5"] + [c for c in df.columns if c.startswith("n_p2_stopped_")]
    labels = df[cols].sort_values(["trials_worked", "phase2_label", "n_p2_trials"], ascending=[False, True, False],
                                  na_position="last")
    labels.to_csv(out / "drug_labels.csv", index=False)
    con.register("lab_df", df[["parent_molregno"] + cols])
    con.execute("CREATE OR REPLACE TABLE drug_labels AS SELECT * FROM lab_df")
    con.unregister("lab_df")

    con.execute("""
        SELECT s.nct_id, t.overall_status, s.stop_reason, t.why_stopped, t.has_p2, t.has_p3,
               t.start_date, t.sponsor_class
        FROM trial_stop_reasons s JOIN trials t USING (nct_id) ORDER BY s.stop_reason, t.start_date
    """).df().to_csv(out / "trial_stop_reasons.csv", index=False)

    cohort = df[df.exclusion_reason.isna()]
    missing = possible_missing_approvals(con, cohort)
    missing.to_csv(out / "possible_missing_approvals.csv", index=False)
    res = cohort[cohort.phase2_label.isin(["advanced", "failed"])]
    rate = lambda d: (d.phase2_label == "advanced").mean() if len(d) else float("nan")
    mres = cohort[cohort.market_label.isin(["approved", "not_approved"])]
    mrate = lambda d: (d.market_label == "approved").mean() if len(d) else float("nan")

    lines = [f"Drug labels summary  (build_labels.py {LABELS_VERSION})", "=" * 50,
             f"As of {as_of}; failure gap {gap:g} years; cohort = first Phase 2 in {years[0]}-{years[1]}",
             f"Approval data: {'regulators (build_approvals.py) + ChEMBL' if has_approvals else 'ChEMBL only - run build_approvals.py for regulator data'}",
             "", "All Phase 2 drugs:", df.groupby(df.exclusion_reason.fillna("in cohort")).size().to_string(),
             "", f"Cohort ({len(cohort):,} drugs) - Phase 2 label:",
             cohort.phase2_label.value_counts().to_string(),
             f"Phase 2 -> 3 rate among resolved drugs: {rate(res):.1%}  (published industry estimates ~30-40%)",
             "", "How 'advanced' drugs advanced:", cohort.advanced_via.value_counts().to_string(),
             "", "Cohort - market label:", cohort.market_label.value_counts().to_string(),
             f"Reached market among resolved drugs: {mrate(mres):.1%}  (published Phase 2 -> approval ~15%)",
             "", "FINAL LABEL - success (yes = approved and the approval held; no = failed or approval withdrawn "
                 "for safety / failed confirmation; blank = in progress, leave out of training):",
             cohort.success.fillna("(blank: in progress)").value_counts().to_string(),
             f"Success rate among labelled drugs: {(cohort.success == 'yes').sum() / max(cohort.success.notna().sum(), 1):.1%}",
             "Why 'no':", cohort[cohort.success == "no"].success_reason.value_counts().to_string(),
             "", "MAIN LABEL - trials_worked (yes = evidence strong enough for approval or further development; "
                 "no = it wasn't, incl. modest efficacy then discontinued; blank = in progress / unknown):",
             cohort.trials_worked.fillna("(blank)").value_counts().to_string(),
             f"trials_worked = yes among labelled drugs: "
             f"{(cohort.trials_worked == 'yes').sum() / max(cohort.trials_worked.notna().sum(), 1):.1%}",
             "By evidence (confirmed = approval, posted results, stated efficacy/safety stop or refusal; "
             "inferred = development simply stopped):",
             pd.crosstab(cohort.trials_worked.fillna("(blank)"), cohort.trials_worked_evidence.fillna("-"))
             .to_string(),
             "Reasons:", cohort.trials_worked_reason.value_counts().to_string(),
             "", "Activity rule: " + ", ".join(f"{k} {v:,}" for k, v in cohort.activity_basis.value_counts().items()),
             "Phase 2 label, industry-only activity (rows) vs all sponsors (columns):",
             pd.crosstab(cohort.phase2_label, cohort.phase2_label_all_sponsors).to_string(),
             f"Approved somewhere but date unknown (left blank): {int(cohort.approved_date_unknown.sum()):,}",
             f"'No' drugs whose trials ran mostly outside countries we have approval data for (check for approvals we "
             f"can't see; possible_missing_approvals.csv): {len(missing):,}",
             f"Drugs with posted results on at least one Phase 2/3 trial: {int((cohort.n_trials_with_results > 0).sum()):,}"
             + ("" if "n_trials_with_results" in cohort and cohort.n_trials_with_results.sum() else
                "  (run fetch_results.py to add trial results)"),
             "", "Sensitivity to the failure gap (cohort):"]
    sens = []
    for g, col, mcol in ((2, "phase2_label_gap2", "market_label_gap2"), (gap, "phase2_label", "market_label"),
                         (5, "phase2_label_gap5", "market_label_gap5")):
        vc = cohort[col].value_counts()
        r = cohort[cohort[col].isin(["advanced", "failed"])]
        m = cohort[cohort[mcol].isin(["approved", "not_approved"])]
        sens.append((f"{g:g} years", vc.get("advanced", 0), vc.get("failed", 0), vc.get("in_progress", 0),
                     f"{(r[col] == 'advanced').mean():.1%}" if len(r) else "-",
                     f"{(m[mcol] == 'approved').mean():.1%}" if len(m) else "-"))
    lines += [pd.DataFrame(sens, columns=["gap", "advanced", "failed", "in_progress", "P2->P3 rate",
                                          "market rate"]).to_string(index=False)]
    changed = (cohort.phase2_label_gap2 != cohort.phase2_label_gap5).sum()
    lines += [f"Drugs whose Phase 2 label differs between a 2- and 5-year gap: {changed:,}",
              "", "Phase 2 -> 3 rate by first-Phase-2 year (resolved drugs):"]
    by_year = res.groupby("first_p2_year").agg(resolved=("phase2_label", "size"),
                                               rate=("phase2_label", lambda s: (s == "advanced").mean()))
    by_year["rate"] = by_year["rate"].map("{:.1%}".format)
    lines += [by_year.to_string(), "", "Phase 2 -> 3 rate by molecule type (resolved drugs, n >= 20):"]
    by_type = res.groupby(res.molecule_type.fillna("unknown")).agg(
        resolved=("phase2_label", "size"), rate=("phase2_label", lambda s: (s == "advanced").mean()))
    by_type = by_type[by_type.resolved >= 20].sort_values("resolved", ascending=False)
    by_type["rate"] = by_type["rate"].map("{:.1%}".format)
    lines += [by_type.to_string(), "", "Failed drugs - primary stop reason of their Phase 2 trials:",
              cohort[cohort.phase2_label == "failed"].primary_stop_reason.fillna("completed (none stopped)")
              .value_counts().to_string(),
              "", "Next: check spot_check.csv against what you know about those drugs."]
    text = "\n".join(lines)
    (out / "label_summary.txt").write_text(text + "\n")
    print(text)

    # Spot-check sample: the best-known drugs in each label (most trials) + a random draw
    parts = []
    for lab, n in (("advanced", 15), ("failed", 20), ("in_progress", 10)):
        d = cohort[cohort.phase2_label == lab]
        top = d.nlargest(min(n // 2, len(d)), "n_trials_all_phases")
        rnd = d.drop(top.index).sample(min(n - len(top), len(d) - len(top)), random_state=0) if len(d) > len(top) else d.iloc[0:0]
        parts += [top.assign(sample="best known"), rnd.assign(sample="random")]
    spot = pd.concat(parts)[["sample", "chembl_id", "pref_name", "trials_worked", "trials_worked_evidence",
                             "trials_worked_reason", "success", "success_reason", "phase2_label",
                             "advanced_via", "market_label",
                             "regulators", "first_p2_start", "first_p3_after_p2", "first_approval_after_p2",
                             "last_activity_date", "primary_stop_reason", "n_trials_all_phases"]]
    spot["your_check (correct / wrong / unsure)"] = ""
    spot["notes"] = ""
    spot.to_csv(out / "spot_check.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/trials.duckdb", type=Path)
    ap.add_argument("--out", default="output/labels", type=Path)
    ap.add_argument("--gap-years", type=float, default=3.0, help="years without activity before 'failed' (default 3)")
    ap.add_argument("--from-year", type=int, default=2008)
    ap.add_argument("--to-year", type=int, default=2019)
    ap.add_argument("--activity", choices=["industry", "all"], default="industry",
                    help="which trials keep a drug 'in progress': industry-sponsored only (default) or all")
    ap.add_argument("--as-of", help="date to measure inactivity against (default: date of your trial snapshot)")
    args = ap.parse_args()

    print(f"build_labels.py {LABELS_VERSION}")
    con = duckdb.connect(str(args.db))
    as_of = as_of_date(con, args.as_of)
    has_approvals = bool(con.execute("SELECT count(*) FROM information_schema.tables "
                                     "WHERE table_name = 'drug_approval_events'").fetchall()[0][0])
    df = build(con, args.gap_years, args.from_year, args.to_year, as_of, args.activity)
    write_outputs(con, df, args.out, args.gap_years, (args.from_year, args.to_year), as_of, has_approvals)
    con.close()


if __name__ == "__main__":
    main()
