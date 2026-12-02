#!/usr/bin/env python3
"""Build a tiny synthetic AACT zip + ChEMBL SQLite to smoke-test the pipeline.

    python tests/make_fixture.py --out tests/fixture
    python load_data.py --aact-zip tests/fixture/aact_fixture.zip --chembl-db tests/fixture/chembl_fixture.db --db tests/fixture/test.duckdb
    python match_drugs.py --db tests/fixture/test.duckdb --out tests/fixture/output
"""
import argparse
import sqlite3
import zipfile
from pathlib import Path


def pipe(rows):
    return "\n".join("|".join("" if v is None else str(v) for v in r) for r in rows) + "\n"


AACT = {
    "studies": [
        ("nct_id", "study_type", "phase", "overall_status", "start_date", "completion_date",
         "why_stopped", "brief_title", "enrollment"),
        # new-style enums
        ("NCT00000001", "INTERVENTIONAL", "PHASE2", "TERMINATED", "2012-03-01", "2013-06-01",
         "Lack of efficacy", 'ABC-123 in "hard" disease', "80"),
        ("NCT00000002", "INTERVENTIONAL", "PHASE2/PHASE3", "COMPLETED", "2014-01", "2016-01", None,
         "Pembrolizumab + docetaxel", "300"),
        ("NCT00000003", "INTERVENTIONAL", "PHASE1", "COMPLETED", "2010-05-01", "2011-01-01", None, "ABC-123 FIH", "30"),
        ("NCT00000004", "INTERVENTIONAL", "PHASE3", "RECRUITING", "2015-09-01", None, None, "abc123 pivotal", "600"),
        # old-style enums, no arm links
        ("NCT00000005", "Interventional", "Phase 2", "Completed", "2005-02-01", "2007-01-01", None, "Imatinib", "50"),
        ("NCT00000006", "INTERVENTIONAL", "PHASE2", "WITHDRAWN", "2018-01-01", None, "Funding", "Mystery drug", "0"),
        ("NCT00000007", "INTERVENTIONAL", "PHASE2", "COMPLETED", "2011-01-01", "2012-01-01", None, "Ref-only drug", "40"),
        ("NCT00000008", "OBSERVATIONAL", "", "COMPLETED", "2011-01-01", None, None, "Registry of ABC-123", "1000"),
        ("NCT00000009", "INTERVENTIONAL", "PHASE2", "COMPLETED", "2013-01-01", None, None, "Ambiguous name", "20"),
    ],
    "interventions": [
        ("id", "nct_id", "intervention_type", "name", "description"),
        (1, "NCT00000001", "DRUG", "ABC-123 10 mg tablets", ""),
        (2, "NCT00000001", "DRUG", "Placebo to match ABC-123", ""),
        (3, "NCT00000002", "BIOLOGICAL", "Pembrolizumab (MK-3475)", ""),
        (4, "NCT00000002", "DRUG", "Docetaxel", ""),
        (5, "NCT00000003", "DRUG", "ABC 123", ""),
        (6, "NCT00000004", "DRUG", "abc123", ""),
        (7, "NCT00000005", "Drug", "Imatinib Mesylate 400mg", ""),
        (8, "NCT00000006", "DRUG", "Mystery-999", ""),
        (9, "NCT00000007", "DRUG", "Codename Q", ""),
        (10, "NCT00000008", "DRUG", "ABC-123", ""),
        (11, "NCT00000009", "DRUG", "Zeta", ""),
    ],
    "intervention_other_names": [
        ("id", "nct_id", "intervention_id", "name"),
        (1, "NCT00000002", 3, "Keytruda"),
    ],
    "design_groups": [
        ("id", "nct_id", "group_type", "title", "description"),
        (1, "NCT00000001", "EXPERIMENTAL", "ABC-123", ""),
        (2, "NCT00000001", "PLACEBO_COMPARATOR", "Placebo", ""),
        (3, "NCT00000002", "EXPERIMENTAL", "Pembro + docetaxel", ""),
        (4, "NCT00000002", "ACTIVE_COMPARATOR", "Docetaxel", ""),
        (5, "NCT00000003", "EXPERIMENTAL", "Dose escalation", ""),
        (6, "NCT00000004", "EXPERIMENTAL", "abc123", ""),
        (7, "NCT00000006", "EXPERIMENTAL", "Mystery", ""),
        (8, "NCT00000007", "EXPERIMENTAL", "Q", ""),
        (9, "NCT00000009", "EXPERIMENTAL", "Zeta", ""),
    ],
    "design_group_interventions": [
        ("id", "nct_id", "design_group_id", "intervention_id"),
        (1, "NCT00000001", 1, 1), (2, "NCT00000001", 2, 2),
        (3, "NCT00000002", 3, 3), (4, "NCT00000002", 3, 4), (5, "NCT00000002", 4, 4),
        (6, "NCT00000003", 5, 5), (7, "NCT00000004", 6, 6), (8, "NCT00000006", 7, 8),
        (9, "NCT00000007", 8, 9), (10, "NCT00000009", 9, 11),
    ],
    "sponsors": [
        ("id", "nct_id", "agency_class", "lead_or_collaborator", "name"),
        (1, "NCT00000001", "INDUSTRY", "lead", "Acme Bio"),
        (2, "NCT00000002", "INDUSTRY", "lead", "Big Pharma"),
        (3, "NCT00000003", "INDUSTRY", "lead", "Acme Bio"),
        (4, "NCT00000004", "INDUSTRY", "lead", "Acme Bio"),
        (5, "NCT00000005", "Other", "lead", "University Hospital"),
        (6, "NCT00000006", "OTHER", "lead", "Small Lab"),
        (7, "NCT00000007", "INDUSTRY", "lead", "Q Corp"),
        (8, "NCT00000009", "OTHER", "lead", "Uni"),
    ],
}

CHEMBL_SQL = """
CREATE TABLE molecule_dictionary (molregno INTEGER, chembl_id TEXT, pref_name TEXT, molecule_type TEXT,
    max_phase NUMERIC, first_approval INTEGER);
INSERT INTO molecule_dictionary VALUES
 (1,'CHEMBL001','ABC-123','Small molecule',3,NULL),
 (2,'CHEMBL002','PEMBROLIZUMAB','Antibody',4,2014),
 (3,'CHEMBL003','IMATINIB','Small molecule',4,2001),
 (4,'CHEMBL004','IMATINIB MESYLATE','Small molecule',4,2001),
 (5,'CHEMBL005','DOCETAXEL','Small molecule',4,1996),
 (6,'CHEMBL006','XYZ-77','Small molecule',2,NULL),
 (7,'CHEMBL007','ALPHA-1','Small molecule',1,NULL),
 (8,'CHEMBL008','BETA-2','Small molecule',1,NULL);
CREATE TABLE molecule_synonyms (molregno INTEGER, syn_type TEXT, synonyms TEXT);
INSERT INTO molecule_synonyms VALUES
 (1,'RESEARCH_CODE','ABC 123'), (2,'RESEARCH_CODE','MK-3475'), (2,'TRADE_NAME','KEYTRUDA'),
 (4,'TRADE_NAME','GLEEVEC'), (6,'RESEARCH_CODE','XYZ77'), (7,'OTHER','ZETA'), (8,'OTHER','ZETA');
CREATE TABLE molecule_hierarchy (molregno INTEGER, parent_molregno INTEGER, active_molregno INTEGER);
INSERT INTO molecule_hierarchy VALUES (3,3,3),(4,3,3);
CREATE TABLE drug_indication (drugind_id INTEGER, molregno INTEGER, max_phase_for_ind NUMERIC,
    mesh_id TEXT, mesh_heading TEXT, efo_id TEXT, efo_term TEXT);
INSERT INTO drug_indication VALUES (1,6,2,'D000001','Some Disease','EFO_1','some disease'),
                                   (2,2,4,'D000002','Lung Neoplasms','EFO_2','lung cancer');
CREATE TABLE indication_refs (indref_id INTEGER, drugind_id INTEGER, ref_type TEXT, ref_id TEXT, ref_url TEXT);
INSERT INTO indication_refs VALUES
 (1,1,'ClinicalTrials','NCT00000007','https://clinicaltrials.gov/search?id=%22NCT00000007%22'),
 (2,2,'ClinicalTrials','NCT00000002,NCT99999999',NULL),
 (3,2,'FDA','label',NULL);
CREATE TABLE drug_mechanism (mec_id INTEGER, molregno INTEGER, mechanism_of_action TEXT, tid INTEGER, action_type TEXT);
INSERT INTO drug_mechanism VALUES (1,2,'PD-1 inhibitor',100,'INHIBITOR');
CREATE TABLE compound_properties (molregno INTEGER, mw_freebase NUMERIC, full_mwt NUMERIC, alogp NUMERIC,
    cx_logp NUMERIC, cx_logd NUMERIC, psa NUMERIC, hba INTEGER, hbd INTEGER, rtb INTEGER, aromatic_rings INTEGER,
    heavy_atoms INTEGER, num_ro5_violations INTEGER, qed_weighted NUMERIC, np_likeness_score NUMERIC,
    molecular_species TEXT, full_molformula TEXT);
INSERT INTO compound_properties VALUES
 (1,412.5,412.5,3.1,3.0,2.5,88.2,6,2,5,3,30,0,0.71,-1.2,'NEUTRAL','C22H24N4O3'),
 (3,493.6,493.6,4.6,3.5,3.2,86.3,7,2,7,4,37,0,0.39,-1.0,'NEUTRAL','C29H31N7O');
CREATE TABLE compound_structures (molregno INTEGER, molfile TEXT, standard_inchi TEXT, standard_inchi_key TEXT,
    canonical_smiles TEXT);
INSERT INTO compound_structures VALUES
 (1,'BIG MOLFILE','InChI=1S/x','AAAAAAAAAAAAAA-BBBBBBBBBB-N','CC(=O)Nc1ccc(O)cc1'),
 (3,'BIG MOLFILE','InChI=1S/y','KTUFNOKKBVMGRW-UHFFFAOYSA-N','Cc1ccc(NC(=O)c2ccc(CN3CCN(C)CC3)cc2)cc1Nc1nccc(-c2cccnc2)n1');
CREATE TABLE target_dictionary (tid INTEGER, chembl_id TEXT, pref_name TEXT, target_type TEXT, organism TEXT);
INSERT INTO target_dictionary VALUES (100,'CHEMBL3307223','Programmed cell death protein 1','SINGLE PROTEIN','Homo sapiens');
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/fixture", type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    zpath = args.out / "aact_fixture.zip"
    with zipfile.ZipFile(zpath, "w") as zf:
        for table, rows in AACT.items():
            zf.writestr(f"export/{table}.txt", pipe(rows))

    dbpath = args.out / "chembl_fixture.db"
    dbpath.unlink(missing_ok=True)
    con = sqlite3.connect(dbpath)
    con.executescript(CHEMBL_SQL)
    con.close()
    print(f"Wrote {zpath} and {dbpath}")


if __name__ == "__main__":
    main()
