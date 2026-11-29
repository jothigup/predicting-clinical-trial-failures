#!/usr/bin/env python3
"""Map AACT trial interventions to ChEMBL molecules and build the Phase 2 drug cohort.

Usage:
    python match_drugs.py --db data/trials.duckdb --out output/

Builds these DuckDB tables:
    trials              typed, normalised AACT studies (+ phase flags, lead sponsor)
    drug_interventions  Drug/Biological interventions with their arm role
    intervention_keys   normalised name keys generated from each intervention
    chembl_name_keys    ChEMBL synonym/pref-name keys -> parent molecule (unique keys only)
    trial_molecule      trial x parent molecule, with how it was matched
    phase2_molecules    one row per molecule with >=1 Phase 2 trial (the cohort)

Writes CSVs to --out: phase2_molecules.csv, unmatched_interventions.csv, ambiguous_keys.csv,
drug_merges.csv, drug_merge_review.csv, match_summary.txt
"""
import argparse
import re
from pathlib import Path

import duckdb
import pandas as pd

PIPELINE_VERSION = "v14"   # printed at start and written to match_summary.txt

# ---------------------------------------------------------------- name normalisation
# Must stay in sync with the SQL squash used for ChEMBL keys below:
#   regexp_replace(lower(s), '[^a-z0-9]', '', 'g')
NON_ALNUM = re.compile(r"[^a-z0-9]")
PAREN = re.compile(r"[(\[]([^)\]]*)[)\]]")                 # (synonym) and [synonym]
UNIT = r"(mg|mcg|µg|ug|g|ml|mg/kg|mg/m2|mg/m²|iu|units?|%)"
DOSE = re.compile(r"\s*\b\d[\d.,]*\s*" + UNIT + r"(?=\W|$).*$")       # "drug 10 mg ..." -> "drug"
LEADING_DOSE = re.compile(r"^\s*\d[\d.,]*\s*" + UNIT + r"(?=\W|$)\s*")  # "5% drug" -> "drug"
FORM = re.compile(r"\s+(tablets?|tabs?|capsules?|caps?|injection|injectable|for injection|oral|solution|"
                  r"suspension|infusion|iv|sc|im|intravenous|subcutaneous|cream|gel|ointment|patch|"
                  r"spray|inhaler|drops?|regimen)\b.*$")
# Formulations of the same active ingredient: also try the name without the prefix
FORMULATION_PREFIX = re.compile(r"^(nanoparticle albumin[- ]bound|albumin[- ]bound|nab[- ]?|"
                                r"(pegylated )?liposomal|liposome[- ]encapsulated)\s*")
SPLIT = re.compile(r"\s*(?:\+|;|,|/|&|\bplus\b|\band\b|\bwith\b|\bin combination with\b|\bfollowed by\b)\s*")
PLACEBO = re.compile(r"\b(?:placebo|vehicle|sham|dummy)\b", re.I)
STOP_KEYS = {"placebo", "saline", "normalsaline", "vehicle", "water", "sterilewater", "standardofcare",
             "chemotherapy", "control", "sham", "bestsupportivecare", "supportivecare", "usualcare",
             "drug", "studydrug", "investigationalproduct", "treatment"}
MIN_KEY_LEN = 4

# Abbreviations, regimens and well-known code names -> the drug names ChEMBL uses.
# Keys are squashed (lowercase, no punctuation). Expansions go through normal matching, so a name
# ChEMBL doesn't have is simply ignored. Extend this as you review unmatched_interventions.csv.
ALIASES = {
    # abbreviations
    "5fu": ["fluorouracil"], "s1": ["tegafur", "gimeracil", "oteracil"], "gcsf": ["filgrastim"],
    "gmcsf": ["sargramostim"], "il2": ["aldesleukin"], "rbv": ["ribavirin"], "atra": ["tretinoin"],
    "tmz": ["temozolomide"], "mtx": ["methotrexate"], "arac": ["cytarabine"], "6mp": ["mercaptopurine"],
    "mmf": ["mycophenolate mofetil"], "hcq": ["hydroxychloroquine"], "csa": ["cyclosporine", "ciclosporin"],
    "nac": ["acetylcysteine"], "nacetylcysteine": ["acetylcysteine"], "nacetylcystein": ["acetylcysteine"],
    "ftc": ["emtricitabine"], "tdf": ["tenofovir disoproxil fumarate", "tenofovir disoproxil"],
    "taf": ["tenofovir alafenamide"], "dex": ["dexamethasone"], "ivig": ["immune globulin"],
    # chemotherapy regimens -> component drugs
    "folfox": ["fluorouracil", "leucovorin", "oxaliplatin"],
    "mfolfox6": ["fluorouracil", "leucovorin", "oxaliplatin"],
    "folfiri": ["fluorouracil", "leucovorin", "irinotecan"],
    "folfirinox": ["fluorouracil", "leucovorin", "irinotecan", "oxaliplatin"],
    "mfolfirinox": ["fluorouracil", "leucovorin", "irinotecan", "oxaliplatin"],
    "folfoxiri": ["fluorouracil", "leucovorin", "irinotecan", "oxaliplatin"],
    "xelox": ["capecitabine", "oxaliplatin"], "capox": ["capecitabine", "oxaliplatin"],
    "xeliri": ["capecitabine", "irinotecan"], "gemox": ["gemcitabine", "oxaliplatin"],
    "sox": ["tegafur", "gimeracil", "oteracil", "oxaliplatin"],
    "chop": ["cyclophosphamide", "doxorubicin", "vincristine", "prednisone"],
    "rchop": ["rituximab", "cyclophosphamide", "doxorubicin", "vincristine", "prednisone"],
    "cmf": ["cyclophosphamide", "methotrexate", "fluorouracil"],
    "abvd": ["doxorubicin", "bleomycin", "vinblastine", "dacarbazine"],
    "flot": ["fluorouracil", "leucovorin", "oxaliplatin", "docetaxel"],
    # well-known code names
    "lcz696": ["sacubitril", "valsartan"], "cpx351": ["daunorubicin", "cytarabine"],
    "rc48": ["disitamab vedotin"], "rc48adc": ["disitamab vedotin"],
    "ql1706": ["iparomlimab", "tuvonralimab"], "n803": ["nogapendekin alfa inbakicept"],
}


def squash(s: str) -> str:
    return NON_ALNUM.sub("", s.lower())


def candidate_keys(raw: str) -> set[str]:
    """All plausible lookup keys for one intervention name string."""
    if not raw:
        return set()
    s = raw.lower().replace("®", "").replace("™", "").strip()
    parts = [s, PAREN.sub(" ", s)] + PAREN.findall(s)
    cands = set()
    for p in parts:
        p = LEADING_DOSE.sub("", p)
        no_dose = DOSE.sub("", p)
        for q in (p, no_dose, FORM.sub("", no_dose)):
            for piece in [q] + SPLIT.split(q):
                piece = FORM.sub("", DOSE.sub("", LEADING_DOSE.sub("", piece))).strip()
                cands.add(piece)
                cands.add(FORMULATION_PREFIX.sub("", piece))
    keys = set()
    for c in cands:
        k = squash(c)
        for alias in ALIASES.get(k, []):          # before the length filter: "5fu", "s1" are short
            keys.add(squash(alias))
        keys.add(k)
    return {k for k in keys if len(k) >= MIN_KEY_LEN and k not in STOP_KEYS and not k.isdigit()}


def display_norm(raw: str) -> str:
    """Human-readable grouping key for the unmatched report."""
    s = (raw or "").lower()
    s = DOSE.sub("", LEADING_DOSE.sub("", s)).strip() or s.strip()
    return re.sub(r"\s+", " ", s)


# Heuristic reason labels for the unmatched report
REASONS = [
    ("not a specific drug", re.compile(
        r"chemotherap|immunotherap|standard of care|\bsoc\b|best supportive|usual care|inhibitors?$|"
        r"pd-?l?1 (inhibitor|antibody|blockade)|^anti-?pd-?l?1|monoclonal antibody$|hormone therapy|"
        r"deprivation therapy|targeted therapy|investigational|study (drug|medication)|^control|"
        r"conditioning|premedication|radiation|radiotherapy|^vaccines?$|^antibiotics?$")),
    ("cell, tissue or plasma product (outside ChEMBL)", re.compile(
        r"\bcells?\b|plasma|lymphocyt|stem|car-?t|dendritic|platelet|microbio|fecal|transplant|marrow|"
        r"\bnk\b|lysate|\bblood\b|serum|tissue|exosome|graft|umbilical")),
    ("radiotracer / imaging agent", re.compile(r"^\[?\d+\s*[a-z]{1,2}\]|^\d+[a-z]{1,2}-|\b(f|ga|lu|tc|cu|zr)-?\d{2,3}\b|"
                                               r"\[(18f|68ga|177lu|99mtc|64cu|89zr)\]")),
    ("code name - likely not in ChEMBL yet", re.compile(
        r"^[a-z]{1,8}[- ]?\d{2,7}[a-z]?(-[a-z0-9]+)?$|^\d{2,4}[- ]?[a-z]{1,6}\d*$")),
]


def unmatched_reason(norm_name: str) -> str:
    n = (norm_name or "").strip()
    for label, rx in REASONS:
        if rx.search(n):
            return label
    if SPLIT.search(n):
        return "combination - check components"
    return "drug name - check ChEMBL / add alias"


# ---------------------------------------------------------------- SQL steps
NORM_STATUS = "regexp_replace(upper(coalesce({c}, '')), '[^A-Z]+', '_', 'g')"
PARSE_DATE = "coalesce(try_cast({c} AS DATE), try_cast({c} || '-01' AS DATE))"


def build_trials(con):
    con.execute(f"""
    CREATE OR REPLACE TABLE trials AS
    WITH s AS (
        SELECT nct_id,
               upper(replace(replace(coalesce(phase, ''), ' ', ''), '_', '')) AS phase_norm,
               phase AS phase_raw,
               {NORM_STATUS.format(c='study_type')}     AS study_type,
               {NORM_STATUS.format(c='overall_status')} AS overall_status,
               {PARSE_DATE.format(c='start_date')}      AS start_date,
               {PARSE_DATE.format(c='completion_date')} AS completion_date,
               why_stopped, brief_title,
               try_cast(enrollment AS INTEGER) AS enrollment
        FROM aact_studies
    ),
    lead AS (
        SELECT nct_id, any_value(name) AS lead_sponsor,
               any_value({NORM_STATUS.format(c='agency_class')}) AS sponsor_class
        FROM aact_sponsors WHERE lower(lead_or_collaborator) = 'lead' GROUP BY nct_id
    )
    SELECT s.*,
           phase_norm LIKE '%PHASE1%' AS has_p1,
           phase_norm LIKE '%PHASE2%' AS has_p2,
           phase_norm LIKE '%PHASE3%' AS has_p3,
           phase_norm LIKE '%PHASE4%' AS has_p4,
           lead.lead_sponsor, lead.sponsor_class
    FROM s LEFT JOIN lead USING (nct_id)
    """)


def build_drug_interventions(con):
    con.execute(f"""
    CREATE OR REPLACE TABLE drug_interventions AS
    WITH roles AS (
        SELECT dgi.intervention_id,
               list(DISTINCT {NORM_STATUS.format(c='dg.group_type')}) AS arm_roles
        FROM aact_design_group_interventions dgi
        JOIN aact_design_groups dg ON dg.id = dgi.design_group_id
        GROUP BY 1
    ),
    base AS (
        SELECT i.id AS intervention_id, i.nct_id, upper(i.intervention_type) AS intervention_type,
               i.name, r.arm_roles
        FROM aact_interventions i
        JOIN trials t USING (nct_id)
        LEFT JOIN roles r ON r.intervention_id = i.id
        WHERE t.study_type = 'INTERVENTIONAL'
          AND upper(i.intervention_type) IN ('DRUG', 'BIOLOGICAL')
    )
    SELECT *,
        CASE
            WHEN regexp_matches(name, '(?i)\\b(placebo|vehicle|sham|dummy)\\b') THEN 'placebo'
            WHEN arm_roles IS NULL THEN 'unlinked'          -- old records without arm links
            WHEN list_contains(arm_roles, 'EXPERIMENTAL')
                 AND list_has_any(arm_roles, ['ACTIVE_COMPARATOR', 'PLACEBO_COMPARATOR', 'SHAM_COMPARATOR'])
                 THEN 'background'                       -- in both arms: likely background therapy
            WHEN list_contains(arm_roles, 'EXPERIMENTAL') THEN 'experimental'
            WHEN list_has_any(arm_roles, ['ACTIVE_COMPARATOR', 'PLACEBO_COMPARATOR', 'SHAM_COMPARATOR'])
                 THEN 'comparator'
            ELSE 'other'                                  -- e.g. single-arm 'Other' groups
        END AS arm_role
    FROM base
    """)
    con.execute("""
    ALTER TABLE drug_interventions ADD COLUMN is_study_drug BOOLEAN;
    UPDATE drug_interventions SET is_study_drug = arm_role IN ('experimental', 'unlinked', 'other');
    """)


def build_intervention_keys(con):
    has_other = con.execute(
        "SELECT count(*) FROM information_schema.tables WHERE table_name = 'aact_intervention_other_names'"
    ).fetchone()[0]
    other_sql = """
        UNION ALL
        SELECT o.intervention_id, o.name AS raw, 'other_name' AS source
        FROM aact_intervention_other_names o
        JOIN drug_interventions d ON d.intervention_id = o.intervention_id
    """ if has_other else ""
    raws = con.execute(f"""
        SELECT intervention_id, name AS raw, 'name' AS source FROM drug_interventions
        {other_sql}
    """).df()
    raws = raws[raws["raw"].notna() & ~raws["raw"].str.contains(PLACEBO, na=False)]

    uniq = raws["raw"].drop_duplicates()
    key_rows = [(r, k) for r in uniq for k in candidate_keys(r)]
    keys_df = pd.DataFrame(key_rows, columns=["raw", "name_key"])
    con.register("keys_df", keys_df)
    con.register("raws_df", raws)
    con.execute("""
        CREATE OR REPLACE TABLE intervention_keys AS
        SELECT DISTINCT r.intervention_id, r.source, k.name_key
        FROM raws_df r JOIN keys_df k USING (raw)
    """)
    con.unregister("keys_df")
    con.unregister("raws_df")


# Salt / ester / counter-ion suffixes (lowercase). "X <suffix>" is treated as a form of base drug X,
# with up to two suffix words ("hydrocortisone sodium succinate", "betamethasone phosphoric acid").
_SALT_WORD = ("((di|tri|tetra)?(sodium|potassium|calcium|magnesium|lithium|zinc|ammonium)|"
              "(di|tri|tetra)?hydrochloride|hydrobromide|(di)?acetate|(di)?phosphate|phosphoric acid|"
              "(tetra)?triflutate|trifluoroacetate|"
              # ester / prodrug promoieties written as a separate word ("varespladib methyl")
              "methyl|ethyl|isopropyl|propyl|butyl|cilexetil|axetil|proxetil|pivoxil|medoxomil|acetyl|"
              "sulfate|sulphate|mesylate|mesilate|maleate|fumarate|tartrate|bitartrate|citrate|"
              "succinate|succinic acid|lactate|gluconate|besylate|besilate|tosylate|tosilate|"
              "decanoate|enanthate|cypionate|undecanoate|propionate|dipropionate|valerate|butyrate|"
              "palmitate|stearate|acetonide|etabonate|furoate|pivalate|tromethamine|meglumine|"
              "bromide|chloride|iodide|nitrate|hemihydrate|monohydrate|dihydrate|trihydrate|hydrate|"
              "anhydrous)")
SALT_FORMS = f"{_SALT_WORD}( {_SALT_WORD})?"


def build_chembl_keys(con, merges: bool = False, manual_merges: Path | None = None) -> dict | None:
    """Lookup keys -> drug. With merges=True, duplicate ChEMBL entries of one drug are merged first
    (see drug_merges.py), so they become one drug and stop counting as ambiguous."""
    con.execute("""
    CREATE OR REPLACE TABLE chembl_parent_raw AS
    SELECT m.molregno, coalesce(h.parent_molregno, m.molregno) AS parent_molregno
    FROM chembl_molecule_dictionary m
    LEFT JOIN chembl_molecule_hierarchy h USING (molregno);

    CREATE OR REPLACE TABLE chembl_names_raw AS
    SELECT molregno, synonyms AS s FROM chembl_molecule_synonyms
    UNION ALL SELECT molregno, pref_name FROM chembl_molecule_dictionary WHERE pref_name IS NOT NULL
    UNION ALL SELECT molregno, chembl_id FROM chembl_molecule_dictionary;
    """)
    stats = None
    if merges:
        from drug_merges import build_drug_merges
        stats = build_drug_merges(con, SALT_FORMS, manual_merges)
    else:
        con.execute("""CREATE OR REPLACE TABLE drug_merge_map AS
                       SELECT DISTINCT parent_molregno, parent_molregno AS drug_molregno FROM chembl_parent_raw;
                       CREATE OR REPLACE TABLE chembl_drug_groups (drug_molregno BIGINT, drug_chembl_id VARCHAR,
                           drug_name VARCHAR, n_entries BIGINT, member_chembl_ids VARCHAR, member_names VARCHAR,
                           group_max_phase DOUBLE, group_first_approval DOUBLE);""")
    con.execute("""
    -- parent_molregno from here on is the merged drug
    CREATE OR REPLACE TABLE chembl_parent AS
    SELECT r.molregno, coalesce(mm.drug_molregno, r.parent_molregno) AS parent_molregno
    FROM chembl_parent_raw r LEFT JOIN drug_merge_map mm USING (parent_molregno);

    CREATE OR REPLACE TABLE chembl_all_keys AS
    SELECT DISTINCT regexp_replace(lower(n.s), '[^a-z0-9]', '', 'g') AS name_key, p.parent_molregno
    FROM chembl_names_raw n JOIN chembl_parent p USING (molregno)
    WHERE n.s IS NOT NULL;
    """)
    con.execute("""
    -- A key that points to several parent molecules (e.g. a racemate and one enantiomer both listed
    -- as "ketamine") is resolved only when there is a clear winner:
    --   1. the molecule whose preferred name IS the key, if exactly one is; else
    --   2. the base drug, if the others are only its salt/ester forms (brand "Decadron" ->
    --      DEXAMETHASONE vs DEXAMETHASONE PHOSPHORIC ACID). Conjugates such as TRASTUZUMAB EMTANSINE
    --      are not salt forms, so Kadcyla stays ambiguous; else
    --   3. the molecule with the highest max phase, if exactly one is.
    -- Otherwise the key stays ambiguous and is not used.
    CREATE OR REPLACE TABLE chembl_key_candidates AS
    WITH c AS (
        SELECT a.name_key, a.parent_molregno,
               lower(trim(coalesce(m.pref_name, ''))) AS pname,
               (regexp_replace(lower(coalesce(m.pref_name, '')), '[^a-z0-9]', '', 'g') = a.name_key)::INT AS pref_match,
               coalesce(try_cast(m.max_phase AS DOUBLE), -9) AS phase,
               count(*) OVER (PARTITION BY a.name_key) AS n_candidates
        FROM chembl_all_keys a
        LEFT JOIN chembl_molecule_dictionary m ON m.molregno = a.parent_molregno
        WHERE length(a.name_key) >= 4
    ),
    salt AS (   -- is this candidate the base drug of which every other candidate is a salt/ester form?
        SELECT x.name_key, x.parent_molregno,
               (x.pname <> '' AND bool_and(
                    y.parent_molregno = x.parent_molregno
                    OR (starts_with(y.pname, x.pname || ' ')
                        AND regexp_full_match(substr(y.pname, length(x.pname) + 2), '{SALT_FORMS}'))))::INT
                   AS salt_base
        FROM c x JOIN c y USING (name_key)
        WHERE x.n_candidates > 1
        GROUP BY x.name_key, x.parent_molregno, x.pname
    )
    SELECT c.name_key, c.parent_molregno, c.pref_match, coalesce(salt.salt_base, 0) AS salt_base,
           c.phase, c.n_candidates
    FROM c LEFT JOIN salt USING (name_key, parent_molregno);

    CREATE OR REPLACE TABLE chembl_name_keys AS
    WITH ranked AS (
        SELECT *,
               row_number() OVER w AS rn,
               lead(pref_match) OVER w AS next_pref,
               lead(salt_base) OVER w AS next_salt,
               lead(phase) OVER w AS next_phase
        FROM chembl_key_candidates
        WINDOW w AS (PARTITION BY name_key ORDER BY pref_match DESC, salt_base DESC, phase DESC, parent_molregno)
    )
    SELECT name_key, parent_molregno,
           CASE WHEN n_candidates = 1 THEN 'unique'
                WHEN pref_match > next_pref THEN 'resolved_by_name'
                WHEN salt_base > next_salt THEN 'resolved_by_salt_form'
                ELSE 'resolved_by_phase' END AS key_status
    FROM ranked
    WHERE rn = 1
      AND (n_candidates = 1 OR pref_match > next_pref
           OR (pref_match = next_pref AND salt_base > next_salt)
           OR (pref_match = next_pref AND salt_base = next_salt AND phase > next_phase));
    """.replace("{SALT_FORMS}", SALT_FORMS))
    return stats


def build_trial_molecule(con):
    con.execute("""
    CREATE OR REPLACE TABLE intervention_molecule AS
    SELECT ik.intervention_id, ck.parent_molregno, any_value(ik.source) AS matched_on,
           -- best evidence for this link: an exact unique key beats a resolved ambiguous one
           CASE WHEN bool_or(ck.key_status = 'unique') THEN 'unique'
                WHEN bool_or(ck.key_status = 'resolved_by_name') THEN 'resolved_by_name'
                WHEN bool_or(ck.key_status = 'resolved_by_salt_form') THEN 'resolved_by_salt_form'
                ELSE 'resolved_by_phase' END AS key_status
    FROM intervention_keys ik JOIN chembl_name_keys ck USING (name_key)
    GROUP BY 1, 2;

    CREATE OR REPLACE TABLE ref_trial_molecule AS
    WITH r AS (
        SELECT unnest(regexp_extract_all(
                   upper(coalesce(ir.ref_id, '') || ' ' || coalesce(ir.ref_url, '')), 'NCT[0-9]{8}')) AS nct_id,
               di.molregno, di.mesh_heading
        FROM chembl_indication_refs ir
        JOIN chembl_drug_indication di USING (drugind_id)
        WHERE upper(ir.ref_type) LIKE 'CLINICAL%'
    )
    SELECT DISTINCT r.nct_id, p.parent_molregno, r.mesh_heading AS chembl_indication
    FROM r JOIN chembl_parent p USING (molregno)
    JOIN trials t USING (nct_id)
    WHERE t.study_type = 'INTERVENTIONAL';

    CREATE OR REPLACE TABLE trial_molecule AS
    WITH by_name AS (
        SELECT d.nct_id, im.parent_molregno,
               bool_or(d.is_study_drug) AS is_study_drug,
               string_agg(DISTINCT d.arm_role, ',') AS arm_roles
        FROM intervention_molecule im JOIN drug_interventions d USING (intervention_id)
        GROUP BY 1, 2
    ),
    by_ref AS (
        SELECT nct_id, parent_molregno, string_agg(DISTINCT chembl_indication, '; ') AS chembl_indications
        FROM ref_trial_molecule GROUP BY 1, 2
    )
    SELECT coalesce(n.nct_id, r.nct_id) AS nct_id,
           coalesce(n.parent_molregno, r.parent_molregno) AS parent_molregno,
           n.nct_id IS NOT NULL AS via_name,
           r.nct_id IS NOT NULL AS via_chembl_ref,
           -- ChEMBL-curated links count as the study drug; name matches use the arm role
           coalesce(n.is_study_drug, FALSE) OR r.nct_id IS NOT NULL AS is_study_drug,
           n.arm_roles, r.chembl_indications
    FROM by_name n FULL OUTER JOIN by_ref r
      ON n.nct_id = r.nct_id AND n.parent_molregno = r.parent_molregno;
    """)


def build_phase2_cohort(con):
    con.execute("""
    CREATE OR REPLACE TABLE phase2_molecules AS
    WITH tm AS (
        SELECT tm.parent_molregno, t.*
        FROM trial_molecule tm JOIN trials t USING (nct_id)
        WHERE tm.is_study_drug
    ),
    p1 AS (SELECT parent_molregno, min(start_date) AS first_p1_start, count(DISTINCT nct_id) AS n_p1_trials
           FROM tm WHERE has_p1 GROUP BY 1),
    p2 AS (SELECT parent_molregno,
                  min(start_date) AS first_p2_start,
                  count(DISTINCT nct_id) AS n_p2_trials,
                  count(DISTINCT nct_id) FILTER (WHERE overall_status = 'TERMINATED') AS n_p2_terminated,
                  count(DISTINCT nct_id) FILTER (WHERE overall_status = 'WITHDRAWN')  AS n_p2_withdrawn,
                  count(DISTINCT nct_id) FILTER (WHERE overall_status = 'COMPLETED')  AS n_p2_completed,
                  count(DISTINCT nct_id) FILTER (WHERE overall_status IN
                      ('RECRUITING', 'NOT_YET_RECRUITING', 'ACTIVE_NOT_RECRUITING', 'ENROLLING_BY_INVITATION'))
                      AS n_p2_ongoing,
                  count(DISTINCT nct_id) FILTER (WHERE sponsor_class = 'INDUSTRY') AS n_p2_industry
           FROM tm WHERE has_p2 GROUP BY 1),
    p3 AS (SELECT parent_molregno, min(start_date) AS first_p3_start, count(DISTINCT nct_id) AS n_p3_trials
           FROM tm WHERE has_p3 GROUP BY 1)
    SELECT m.chembl_id, m.pref_name, m.molecule_type,
           -- for merged drugs: furthest phase / earliest approval across all its ChEMBL entries
           coalesce(g.group_max_phase, try_cast(m.max_phase AS DOUBLE)) AS chembl_max_phase,
           try_cast(coalesce(g.group_first_approval, try_cast(m.first_approval AS DOUBLE)) AS INTEGER)
               AS chembl_first_approval_year,
           coalesce(g.n_entries, 1) AS n_chembl_entries, g.member_chembl_ids AS merged_chembl_ids,
           p2.*,
           p1.first_p1_start, coalesce(p1.n_p1_trials, 0) AS n_p1_trials,
           p3.first_p3_start, coalesce(p3.n_p3_trials, 0) AS n_p3_trials,
           p3.parent_molregno IS NOT NULL AS has_any_p3,
           -- repurposing flag: approved (anywhere ChEMBL knows of) in a year before its first registered
           -- Phase 2. Same-year cases are left FALSE because the order within the year is unknown.
           coalesce(try_cast(coalesce(g.group_first_approval, try_cast(m.first_approval AS DOUBLE)) AS INTEGER)
                    < year(p2.first_p2_start), FALSE) AS approved_before_p2_entry
    FROM p2
    JOIN chembl_molecule_dictionary m ON m.molregno = p2.parent_molregno
    LEFT JOIN chembl_drug_groups g ON g.drug_molregno = p2.parent_molregno
    LEFT JOIN p1 USING (parent_molregno)
    LEFT JOIN p3 USING (parent_molregno)
    ORDER BY p2.n_p2_trials DESC
    """)
    # Add physicochemical properties and structure identifiers of the parent molecule, if loaded
    have = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    for table in ("chembl_compound_properties", "chembl_compound_structures"):
        if table in have:
            con.execute(f"""
                CREATE OR REPLACE TABLE phase2_molecules AS
                SELECT p.*, x.* EXCLUDE (molregno)
                FROM phase2_molecules p LEFT JOIN {table} x ON x.molregno = p.parent_molregno
                ORDER BY p.n_p2_trials DESC
            """)
        else:
            print(f"  ({table} not loaded - skipping those columns)")


def write_reports(con, out: Path, merge_stats: dict | None = None):
    out.mkdir(parents=True, exist_ok=True)
    con.execute("SELECT * EXCLUDE (drug_molregno) FROM chembl_drug_groups ORDER BY n_entries DESC, drug_name"
                ).df().to_csv(out / "drug_merges.csv", index=False)
    if con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'drug_merge_pairs'"
                   ).fetchone()[0]:
        con.execute("""
            SELECT a_chembl AS chembl_id, a_name AS name, b_chembl AS other_chembl_id, b_name AS other_name,
                   why, shared_names, interventions_using_names
            FROM drug_merge_pairs p
            JOIN drug_merge_map ma ON ma.parent_molregno = p.a
            JOIN drug_merge_map mb ON mb.parent_molregno = p.b
            WHERE p.decision = 'not merged' AND ma.drug_molregno <> mb.drug_molregno  -- still separate drugs
            ORDER BY interventions_using_names DESC
        """).df().to_csv(out / "drug_merge_review.csv", index=False)
    con.execute("SELECT * FROM phase2_molecules").df().to_csv(out / "phase2_molecules.csv", index=False)

    # Unmatched study-drug interventions in Phase 2 trials, grouped by normalised name
    unmatched = con.execute("""
        SELECT d.intervention_id, d.nct_id, d.name,
               EXISTS (SELECT 1 FROM trial_molecule tm WHERE tm.nct_id = d.nct_id AND tm.is_study_drug)
                   AS trial_has_other_match,
               t.sponsor_class
        FROM drug_interventions d JOIN trials t USING (nct_id)
        WHERE t.has_p2 AND d.is_study_drug
          AND d.intervention_id NOT IN (SELECT intervention_id FROM intervention_molecule)
    """).df()
    if len(unmatched):
        unmatched["norm_name"] = unmatched["name"].map(display_norm)
        rep = (unmatched.groupby("norm_name")
               .agg(n_trials=("nct_id", "nunique"),
                    example_name=("name", "first"),
                    example_nct=("nct_id", "first"),
                    share_trials_matched_otherwise=("trial_has_other_match", "mean"),
                    share_industry=("sponsor_class", lambda s: (s == "INDUSTRY").mean()))
               .sort_values("n_trials", ascending=False))
        rep.insert(0, "likely_reason", [unmatched_reason(n) for n in rep.index])
        rep.to_csv(out / "unmatched_interventions.csv")
        reason_summary = (rep.assign(industry_trials=rep.n_trials * rep.share_industry)
                          .groupby("likely_reason")[["n_trials", "industry_trials"]].sum()
                          .sort_values("n_trials", ascending=False).round(0).astype(int))
    else:
        reason_summary = None

    con.execute("""
        WITH unique_linked AS (   -- interventions that already match through an unambiguous name
            SELECT DISTINCT ik.intervention_id
            FROM intervention_keys ik JOIN chembl_name_keys ck USING (name_key)
            WHERE ck.key_status = 'unique'),
        hit AS (SELECT name_key, count(DISTINCT intervention_id) AS n_interventions_hit,
                       count(DISTINCT intervention_id) FILTER (
                           WHERE intervention_id NOT IN (SELECT intervention_id FROM unique_linked))
                           AS n_interventions_depending_on_it
                FROM intervention_keys GROUP BY 1),
        cands AS (
            SELECT c.name_key, count(*) AS n_molecules,
                   string_agg(coalesce(m.pref_name, m.chembl_id) || ' (phase ' || coalesce(m.max_phase::VARCHAR, '?')
                              || ')', '; ' ORDER BY c.pref_match DESC, c.phase DESC) AS candidates
            FROM chembl_key_candidates c
            LEFT JOIN chembl_molecule_dictionary m ON m.molregno = c.parent_molregno
            WHERE c.n_candidates > 1 GROUP BY 1)
        SELECT cands.name_key, coalesce(k.key_status, 'still_ambiguous') AS status,
               pm.pref_name AS resolved_to, cands.n_molecules, cands.candidates,
               hit.n_interventions_depending_on_it, hit.n_interventions_hit
        FROM cands JOIN hit USING (name_key)
        LEFT JOIN chembl_name_keys k USING (name_key)
        LEFT JOIN chembl_molecule_dictionary pm ON pm.molregno = k.parent_molregno
        ORDER BY hit.n_interventions_depending_on_it DESC, hit.n_interventions_hit DESC
    """).df().to_csv(out / "ambiguous_keys.csv", index=False)

    q = lambda sql: con.execute(sql).fetchone()[0]
    p2_trials = q("""SELECT count(DISTINCT t.nct_id) FROM trials t JOIN drug_interventions d USING (nct_id)
                     WHERE t.has_p2 AND d.is_study_drug""")
    p2_trials_matched = q("""SELECT count(DISTINCT tm.nct_id) FROM trial_molecule tm JOIN trials t USING (nct_id)
                             WHERE t.has_p2 AND tm.is_study_drug""")
    p2_iv = q("""SELECT count(*) FROM drug_interventions d JOIN trials t USING (nct_id)
                 WHERE t.has_p2 AND d.is_study_drug""")
    p2_iv_matched = q("""SELECT count(*) FROM drug_interventions d JOIN trials t USING (nct_id)
                         WHERE t.has_p2 AND d.is_study_drug
                           AND d.intervention_id IN (SELECT intervention_id FROM intervention_molecule)""")
    n_mol = q("SELECT count(*) FROM phase2_molecules")
    n_repurposed = q("SELECT count(*) FROM phase2_molecules WHERE approved_before_p2_entry")
    by_class = con.execute("""
        WITH x AS (
            SELECT t.nct_id, any_value(t.sponsor_class) AS cls,
                   bool_or(tm.nct_id IS NOT NULL) AS matched
            FROM trials t JOIN drug_interventions d USING (nct_id)
            LEFT JOIN trial_molecule tm ON tm.nct_id = t.nct_id AND tm.is_study_drug
            WHERE t.has_p2 AND d.is_study_drug GROUP BY 1)
        SELECT coalesce(cls, 'UNKNOWN') AS sponsor_class, count(*) AS trials,
               round(100.0 * avg(matched::INT), 1) AS pct_matched
        FROM x GROUP BY 1 ORDER BY 2 DESC
    """).df()

    key_status = con.execute("""
        SELECT im.key_status, count(DISTINCT im.intervention_id) AS interventions
        FROM intervention_molecule im JOIN drug_interventions d USING (intervention_id)
        JOIN trials t USING (nct_id) WHERE t.has_p2 AND d.is_study_drug
        GROUP BY 1 ORDER BY 2 DESC
    """).df()

    pct = lambda a, b: f"{100 * a / b:.1f}%" if b else "n/a"
    lines = [
        f"Phase 2 drug matching summary  (match_drugs.py {PIPELINE_VERSION})",
        "=" * 50,
        f"Phase 2 (incl. 1/2, 2/3) interventional trials with a study drug: {p2_trials:,}",
        f"  ...with >=1 ChEMBL molecule matched:  {p2_trials_matched:,} ({pct(p2_trials_matched, p2_trials)})",
        f"Study-drug interventions in those trials: {p2_iv:,}",
        f"  ...name-matched to ChEMBL:             {p2_iv_matched:,} ({pct(p2_iv_matched, p2_iv)})",
        f"Molecules in Phase 2 cohort:              {n_mol:,}",
        f"  ...already approved before first Phase 2 (repurposing): {n_repurposed:,}",
        "",
        "Trial match rate by lead sponsor class:",
        by_class.to_string(index=False),
        "",
        "Duplicate ChEMBL entries merged into one drug:",
        ((f"  {merge_stats['entries_merged']:,} ChEMBL entries combined into {merge_stats['groups']:,} drugs. "
          "Merge links by rule: " + ", ".join(f"{k} {v:,}" for k, v in merge_stats["by_rule"].items()))
         if merge_stats.get("groups") else "  none found")
        if merge_stats else "  (merging switched off with --no-merges)",
        "  See drug_merges.csv; check drug_merge_review.csv for pairs that were NOT merged.",
        "",
        "How name-matched drug links were made (ambiguous names: exact name > base drug over salt/ester > highest phase):",
        key_status.to_string(index=False),
        "",
        "Unmatched study-drug mentions by likely reason:",
        reason_summary.to_string() if reason_summary is not None else "  (none)",
        "",
        "Next: review unmatched_interventions.csv (top rows by n_trials, see likely_reason) and",
        "ambiguous_keys.csv (check the resolved_by_phase rows look right; add aliases for misses).",
    ]
    text = "\n".join(lines)
    (out / "match_summary.txt").write_text(text + "\n")
    print(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/trials.duckdb", type=Path)
    ap.add_argument("--out", default="output", type=Path)
    ap.add_argument("--manual-merges", default="drug_merges_manual.csv", type=Path,
                    help="your merge/separate overrides (default: drug_merges_manual.csv; ignored if missing)")
    ap.add_argument("--no-merges", action="store_true", help="don't merge duplicate ChEMBL entries")
    args = ap.parse_args()

    print(f"match_drugs.py {PIPELINE_VERSION}")
    if args.manual_merges.exists():
        print(f"Using manual merges from {args.manual_merges}")
    con = duckdb.connect(str(args.db))
    merge_stats = {}
    steps = [("trials", build_trials), ("drug interventions + arm roles", build_drug_interventions),
             ("intervention name keys", build_intervention_keys),
             ("ChEMBL name keys + duplicate-drug merges",
              lambda c: merge_stats.update(build_chembl_keys(c, merges=not args.no_merges,
                                                             manual_merges=args.manual_merges) or {})),
             ("trial x molecule links", build_trial_molecule), ("Phase 2 cohort", build_phase2_cohort)]
    for label, fn in steps:
        print(f"Building {label}...")
        fn(con)
    print()
    write_reports(con, args.out, merge_stats)
    con.close()


if __name__ == "__main__":
    main()
