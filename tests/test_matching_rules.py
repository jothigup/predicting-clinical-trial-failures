#!/usr/bin/env python3
"""Unit tests for name normalisation and ambiguous-name resolution in match_drugs.py.

    python tests/test_matching_rules.py

Examples are taken from real unmatched names in a full ClinicalTrials.gov run.
"""
import sys
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
# Scripts live either in the folder above tests/ or in a sibling scripts/ folder - use whichever has them.
ROOT = next((d for d in (HERE.parent, HERE.parent / "scripts") if (d / "match_drugs.py").exists()), HERE.parent)

sys.path.insert(0, str(ROOT))
from match_drugs import (build_chembl_keys, build_trial_molecule, candidate_keys,  # noqa: E402
                         unmatched_reason)


def check_names():
    cases = {
        "capecitabine [Xeloda]": {"capecitabine", "xeloda"},            # [brackets] like (parens)
        "5% GM-XANTHO [GM-XAN003]": {"gmxantho", "gmxan003"},          # leading dose no longer erases name
        "Nab-paclitaxel": {"paclitaxel"},                              # formulation prefix
        "Albumin-Bound Paclitaxel": {"paclitaxel"},
        "Pegylated Liposomal Doxorubicin": {"doxorubicin"},
        "5-FU": {"fluorouracil"},                                      # abbreviations
        "S-1": {"tegafur", "gimeracil", "oteracil"},
        "NAC 2400mg/day": {"acetylcysteine"},
        "mFOLFOX6": {"fluorouracil", "leucovorin", "oxaliplatin"},     # regimens
        "FOLFOX regimen": {"fluorouracil", "leucovorin", "oxaliplatin"},
        "FTC/TDF": {"emtricitabine", "tenofovirdisoproxil"},
        "LCZ696": {"sacubitril", "valsartan"},                         # known code names
        "ABC-123 10 mg tablets": {"abc123"},                           # existing behaviour kept
        "Pembrolizumab (MK-3475)": {"pembrolizumab", "mk3475"},
    }
    for raw, must_have in cases.items():
        got = candidate_keys(raw)
        assert must_have <= got, f"{raw!r}: missing {must_have - got} (got {sorted(got)})"
    assert candidate_keys("Placebo") == set()
    assert "chemotherapy" not in candidate_keys("Chemotherapy")

    reasons = {"chemotherapy": "not a specific drug", "pd-1 inhibitor": "not a specific drug",
               "mesenchymal stem cells": "cell, tissue or plasma product (outside ChEMBL)",
               "convalescent plasma": "cell, tissue or plasma product (outside ChEMBL)",
               "[68ga]ga-pentixafor": "radiotracer / imaging agent",
               "ql1706": "code name - likely not in ChEMBL yet",
               "iparomlimab and tuvonralimab": "combination - check components",
               "ketamine": "drug name - check ChEMBL / add alias"}
    for n, want in reasons.items():
        assert unmatched_reason(n) == want, (n, unmatched_reason(n))
    print(f"name normalisation: {len(cases)} cases OK, {len(reasons)} reason labels OK")


def check_ambiguity():
    con = duckdb.connect()
    md = pd.DataFrame([
        # molregno, chembl_id, pref_name, max_phase
        (1, "C1", "KETAMINE", 4.0), (2, "C2", "ESKETAMINE", 4.0),      # same synonym, one pref-name match
        (3, "C3", "BICALUTAMIDE", 4.0), (4, "C4", "(R)-BICA", 2.0),     # "bica" synonym: highest phase wins
        (5, "C5", "BICA-OTHER", 2.0),
        (6, "C6", "ALPHA-1", 1.0), (7, "C7", "BETA-2", 1.0),            # "zeta": true tie -> stays ambiguous
        (8, "C8", "KETAMINE HYDROCHLORIDE", 4.0),                       # salt of 1: same parent, not ambiguous
        (9, "C9", "DEXAMETHASONE", 4.0), (10, "C10", "DEXAMETHASONE PHOSPHORIC ACID", 4.0),  # brand -> base drug
        (11, "C11", "HYDROCORTISONE", 4.0), (12, "C12", "HYDROCORTISONE ACETATE", 4.0),
        (13, "C13", "HYDROCORTISONE SODIUM SUCCINATE", 4.0),
        (14, "C14", "TRASTUZUMAB", 4.0), (15, "C15", "TRASTUZUMAB EMTANSINE", 4.0),  # conjugate, not a salt
        (16, "C16", "APREPITANT", 4.0), (17, "C17", "FOSAPREPITANT", 4.0),           # prodrug, different name
    ], columns=["molregno", "chembl_id", "pref_name", "max_phase"])
    syn = pd.DataFrame([(2, "OTHER", "Ketamine"), (3, "OTHER", "BICA"), (4, "OTHER", "BICA"),
                        (6, "OTHER", "ZETA"), (7, "OTHER", "ZETA"), (8, "OTHER", "KETAMINE"),
                        (9, "TRADE_NAME", "DECADRON"), (10, "TRADE_NAME", "DECADRON"),
                        (11, "TRADE_NAME", "CORTEF"), (12, "TRADE_NAME", "CORTEF"), (13, "TRADE_NAME", "CORTEF"),
                        (14, "TRADE_NAME", "KADCYLA"), (15, "TRADE_NAME", "KADCYLA"),
                        (16, "TRADE_NAME", "EMEND"), (17, "TRADE_NAME", "EMEND")],
                       columns=["molregno", "syn_type", "synonyms"])
    hier = pd.DataFrame([(8, 1, 1)], columns=["molregno", "parent_molregno", "active_molregno"])
    for name, df in {"chembl_molecule_dictionary": md, "chembl_molecule_synonyms": syn,
                     "chembl_molecule_hierarchy": hier}.items():
        con.register("df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM df")
        con.unregister("df")
    build_chembl_keys(con)
    got = dict((k, (m, st)) for k, m, st in
               con.execute("SELECT name_key, parent_molregno, key_status FROM chembl_name_keys").fetchall())
    assert got["ketamine"] == (1, "resolved_by_name"), got["ketamine"]
    assert got["bica"] == (3, "resolved_by_phase"), got["bica"]
    assert "zeta" not in got, got.get("zeta")
    assert got["decadron"] == (9, "resolved_by_salt_form"), got.get("decadron")
    assert got["cortef"] == (11, "resolved_by_salt_form"), got.get("cortef")   # two salt forms + base
    assert "kadcyla" not in got, got.get("kadcyla")       # T-DM1 must not collapse into trastuzumab
    assert "emend" not in got, got.get("emend")           # aprepitant vs fosaprepitant stays ambiguous
    assert got["esketamine"] == (2, "unique")
    assert got["ketaminehydrochloride"] == (1, "unique")       # salt name maps to its parent
    print("ambiguity resolution: by-name, by-salt-form, by-phase, ties and salt->parent cases OK")


def check_link_labels():
    """A link made through a salt-resolved name must be reported as such (regression: was 'by phase')."""
    con = duckdb.connect()
    tables = {
        "chembl_molecule_dictionary": pd.DataFrame([(1, "C1", "DEXAMETHASONE", 4.0),
                                                    (2, "C2", "DEXAMETHASONE PHOSPHORIC ACID", 4.0)],
                                                   columns=["molregno", "chembl_id", "pref_name", "max_phase"]),
        "chembl_molecule_synonyms": pd.DataFrame([(1, "T", "DECADRON"), (2, "T", "DECADRON")],
                                                 columns=["molregno", "syn_type", "synonyms"]),
        "chembl_molecule_hierarchy": pd.DataFrame(columns=["molregno", "parent_molregno",
                                                           "active_molregno"]).astype("Int64"),
    }
    for name, df in tables.items():
        con.register("df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM df")
        con.unregister("df")
    build_chembl_keys(con)
    con.execute("CREATE TABLE intervention_keys AS SELECT 'i1' AS intervention_id, 'name' AS source, "
                "'decadron' AS name_key")
    con.execute("CREATE TABLE drug_interventions AS SELECT 'i1' AS intervention_id, 'N1' AS nct_id, "
                "TRUE AS is_study_drug, 'experimental' AS arm_role")
    con.execute("CREATE TABLE trials AS SELECT 'N1' AS nct_id, 'INTERVENTIONAL' AS study_type")
    con.execute("CREATE TABLE chembl_indication_refs (indref_id INT, drugind_id INT, ref_type VARCHAR, "
                "ref_id VARCHAR, ref_url VARCHAR)")
    con.execute("CREATE TABLE chembl_drug_indication (drugind_id INT, molregno INT, mesh_heading VARCHAR)")
    build_trial_molecule(con)
    status = con.execute("SELECT key_status FROM intervention_molecule").fetchone()[0]
    assert status == "resolved_by_salt_form", status
    print("link labels: salt-resolved links reported correctly")


def _merge_fixture(tmpdir: Path, manual_rows=None):
    con = duckdb.connect()
    mols = [  # molregno, chembl_id, pref_name, max_phase, first_approval
        (1, "C1", "IMC-GP100", -1.0, None), (2, "C2", "TEBENTAFUSP", 4.0, 2022),        # code -> named drug
        (3, "C3", "AMG-888", 2.0, None), (4, "C4", "PATRITUMAB", 3.0, None),
        (5, "C5", "SGN-30", 3.0, None), (6, "C6", "BRENTUXIMAB VEDOTIN", 4.0, 2011),    # conjugate: keep apart
        (7, "C7", "LY-2940094", 2.0, None), (8, "C8", "LY2940094", 2.0, None),          # formatting duplicate
        (9, "C9", "ABIRATERONE", 4.0, 2011), (10, "C10", "ABIRATERONE ACETATE", 4.0, 2011),   # ester
        (11, "C11", "BECLOMETHASONE", 2.0, None), (12, "C12", "BECLOMETHASONE DIPROPIONATE", 4.0, 1976),
        (13, "C13", "KETAMINE", 4.0, 1970), (14, "C14", "ESKETAMINE", 4.0, 2019),       # enantiomer: apart
        (15, "C15", "TRASTUZUMAB", 4.0, 1998), (16, "C16", "TRASTUZUMAB EMTANSINE", 4.0, 2013),
        (17, "C17", "J591", 2.0, None), (18, "C18", "HUJ591 177LU", 2.0, None),         # radiolabel: apart
        (19, "C19", "RABEPRAZOLE", 4.0, 1999), (20, "C20", "LUCITANIB", 2.0, None),     # shared code E3810
        (21, "C21", "KARENITECIN", 3.0, None), (22, "C22", "COSITECAN", 2.0, None),     # only via manual merge
        (23, "C23", "ETIRINOTECAN PEGOL", 3.0, None), (24, "C24", "ETIRINOTECAN PEGOL TETRAHYDROCHLORIDE", -1.0, None),
        (25, "C25", "TAPRENEPAG", 2.0, None), (26, "C26", "TAPRENEPAG ISOPROPYL", 2.0, None),  # ester prodrug
        (27, "C27", "INCB-40093", 2.0, None), (28, "C28", "DEZAPELISIB", 2.0, None),          # zero-padded code
    ]
    syns = [(2, "RESEARCH_CODE", "IMC-gp100"), (4, "RESEARCH_CODE", "AMG 888"), (6, "RESEARCH_CODE", "SGN-30"),
            (14, "OTHER", "KETAMINE"), (16, "TRADE_NAME", "KADCYLA"), (15, "TRADE_NAME", "KADCYLA"),
            (17, "OTHER", "HUJ591"), (18, "OTHER", "HUJ591"), (19, "RESEARCH_CODE", "E3810"),
            (20, "RESEARCH_CODE", "E-3810"), (21, "OTHER", "BNP1350"), (22, "OTHER", "BNP1350"),
            (27, "OTHER", "INCB040093"), (28, "RESEARCH_CODE", "INCB040093")]
    tables = {"chembl_molecule_dictionary": pd.DataFrame(mols, columns=["molregno", "chembl_id", "pref_name",
                                                                        "max_phase", "first_approval"]),
              "chembl_molecule_synonyms": pd.DataFrame(syns, columns=["molregno", "syn_type", "synonyms"]),
              "chembl_molecule_hierarchy": pd.DataFrame(columns=["molregno", "parent_molregno",
                                                                 "active_molregno"]).astype("Int64")}
    for name, df in tables.items():
        con.register("df", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM df")
        con.unregister("df")
    manual = None
    if manual_rows:
        manual = tmpdir / "drug_merges_manual.csv"
        pd.DataFrame(manual_rows, columns=["action", "chembl_id", "other_chembl_id", "note"]).to_csv(manual, index=False)
    stats = build_chembl_keys(con, merges=True, manual_merges=manual)
    drug_of = dict(con.execute("""SELECT m.pref_name, d.pref_name FROM drug_merge_map x
                                  JOIN chembl_molecule_dictionary m ON m.molregno = x.parent_molregno
                                  JOIN chembl_molecule_dictionary d ON d.molregno = x.drug_molregno""").fetchall())
    return con, stats, drug_of


def check_merges():
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        con, stats, drug_of = _merge_fixture(Path(tmp))
        same = lambda a, b: drug_of[a] == drug_of[b]
        assert drug_of["IMC-GP100"] == "TEBENTAFUSP", drug_of["IMC-GP100"]
        assert drug_of["AMG-888"] == "PATRITUMAB"
        assert same("LY-2940094", "LY2940094")
        assert drug_of["ABIRATERONE ACETATE"] == "ABIRATERONE"
        assert drug_of["ETIRINOTECAN PEGOL TETRAHYDROCHLORIDE"] == "ETIRINOTECAN PEGOL"
        assert drug_of["TAPRENEPAG ISOPROPYL"] == "TAPRENEPAG"
        assert drug_of["INCB-40093"] == "DEZAPELISIB", drug_of["INCB-40093"]
        assert drug_of["BECLOMETHASONE DIPROPIONATE"] == "BECLOMETHASONE"       # base drug is canonical...
        g = con.execute("""SELECT group_max_phase, group_first_approval FROM chembl_drug_groups
                           WHERE drug_name = 'BECLOMETHASONE'""").fetchone()
        assert g == (4.0, 1976), g                                               # ...but keeps the ester's phase
        for a, b in [("SGN-30", "BRENTUXIMAB VEDOTIN"), ("KETAMINE", "ESKETAMINE"),
                     ("TRASTUZUMAB", "TRASTUZUMAB EMTANSINE"), ("J591", "HUJ591 177LU"),
                     ("RABEPRAZOLE", "LUCITANIB"), ("KARENITECIN", "COSITECAN")]:
            assert not same(a, b), (a, b)
        keys = dict(con.execute("SELECT name_key, key_status FROM chembl_name_keys").fetchall())
        assert keys["imcgp100"] == "unique" and keys["abirateroneacetate"] == "unique"   # no longer ambiguous
        assert "kadcyla" not in keys                                                      # still ambiguous
        why = dict(con.execute("SELECT a_name || ' / ' || b_name, why FROM drug_merge_pairs").fetchall())
        assert why["SGN-30 / BRENTUXIMAB VEDOTIN"] == "conjugate vs unconjugated", why
        assert why["KETAMINE / ESKETAMINE"] == "enantiomer / stereo form", why

        # manual overrides: force one merge, undo another
        con, stats, drug_of = _merge_fixture(Path(tmp), [("merge", "C21", "C22", "same drug (BNP1350)"),
                                                          ("separate", "C3", "C4", "test")])
        assert drug_of["KARENITECIN"] == drug_of["COSITECAN"]
        assert drug_of["AMG-888"] != drug_of["PATRITUMAB"]
        assert stats["by_rule"].get("manual") == 1, stats
    print("duplicate-drug merges: code/name (incl. zero-padded), formatting, salt/ester/prodrug, exclusions "
          "and manual overrides OK")


if __name__ == "__main__":
    check_names()
    check_ambiguity()
    check_link_labels()
    check_merges()
    print("\nALL CHECKS PASSED")
