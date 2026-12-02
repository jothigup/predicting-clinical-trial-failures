#!/usr/bin/env python3
"""Load AACT flat files and the ChEMBL tables we need into one DuckDB database.

Usage:
    python load_data.py --aact-zip data/20250903_export_ctgov.zip \
                        --chembl-db data/chembl/chembl_35/chembl_35_sqlite/chembl_35.db \
                        --db data/trials.duckdb

AACT tables land as aact_<table> (all columns as text; typed later in match_drugs.py).
ChEMBL tables land as chembl_<table>. Re-running replaces them.
Keep each AACT zip you download (dated filename) - those are your historical snapshots.
"""
import argparse
import sqlite3
import sys
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

# Required for the Phase 2 cohort; the rest are for later features (PI/site history, design).
AACT_REQUIRED = ["studies", "interventions", "design_groups", "design_group_interventions", "sponsors"]
AACT_OPTIONAL = ["intervention_other_names", "browse_conditions", "conditions", "calculated_values",
                 "designs", "eligibilities", "overall_officials", "facilities"]

# table -> columns we want (only those that exist in your ChEMBL release are copied)
CHEMBL_TABLES = {
    "molecule_dictionary": ["molregno", "chembl_id", "pref_name", "molecule_type", "max_phase",
                            "first_approval", "oral", "parenteral", "topical", "natural_product",
                            "first_in_class", "therapeutic_flag"],
    "molecule_synonyms": ["molregno", "syn_type", "synonyms"],
    "molecule_hierarchy": ["molregno", "parent_molregno", "active_molregno"],
    "drug_indication": ["drugind_id", "molregno", "max_phase_for_ind", "mesh_id", "mesh_heading",
                        "efo_id", "efo_term"],
    "indication_refs": ["indref_id", "drugind_id", "ref_type", "ref_id", "ref_url"],
    "drug_mechanism": ["mec_id", "molregno", "mechanism_of_action", "tid", "action_type"],
    "target_dictionary": ["tid", "chembl_id", "pref_name", "target_type", "organism"],
    "compound_properties": ["molregno", "mw_freebase", "full_mwt", "alogp", "cx_logp", "cx_logd", "psa",
                            "hba", "hbd", "rtb", "aromatic_rings", "heavy_atoms", "num_ro5_violations",
                            "qed_weighted", "np_likeness_score", "molecular_species", "full_molformula"],
    "compound_structures": ["molregno", "canonical_smiles", "standard_inchi_key"],  # molfile skipped
}


def load_aact(con: duckdb.DuckDBPyConnection, zip_path: Path, extract_dir: Path) -> None:
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = {Path(m).name: m for m in zf.namelist() if m.endswith(".txt")}
        if "studies.txt" not in members:
            sys.exit(f"{zip_path} has no studies.txt - is this the AACT *flat text files* zip "
                     "(not the PostgreSQL dump)?")
        for table in AACT_REQUIRED + AACT_OPTIONAL:
            member = members.get(f"{table}.txt")
            if member is None:
                level = "ERROR" if table in AACT_REQUIRED else "skip"
                print(f"  [{level}] {table}.txt not in zip")
                if table in AACT_REQUIRED:
                    sys.exit(1)
                continue
            target = extract_dir / f"{table}.txt"
            if not target.exists():
                with zf.open(member) as src, open(target, "wb") as dst:
                    while chunk := src.read(1 << 20):
                        dst.write(chunk)
            path = str(target).replace("'", "''")
            con.execute(f"""
                CREATE OR REPLACE TABLE aact_{table} AS
                SELECT * FROM read_csv('{path}', delim='|', header=true, all_varchar=true,
                                       max_line_size=10000000,
                                       store_rejects=true, rejects_table='rej_{table}',
                                       rejects_scan='rejscan_{table}')
            """)
            n = con.execute(f"SELECT count(*) FROM aact_{table}").fetchone()[0]
            bad = con.execute(f"SELECT count(*) FROM rej_{table}").fetchone()[0]
            flag = f"  <-- {bad:,} rows rejected; inspect rej_{table}" if bad else ""
            print(f"  aact_{table}: {n:,} rows{flag}")


def load_chembl(con: duckdb.DuckDBPyConnection, chembl_db: Path, chunk: int = 200_000) -> None:
    src = sqlite3.connect(f"file:{chembl_db}?mode=ro", uri=True)
    for table, wanted in CHEMBL_TABLES.items():
        have = {r[1] for r in src.execute(f"PRAGMA table_info({table})")}
        if not have:
            print(f"  [skip] {table} not in this ChEMBL release")
            continue
        cols = [c for c in wanted if c in have]
        cur = src.execute(f"SELECT {', '.join(cols)} FROM {table}")
        con.execute(f"DROP TABLE IF EXISTS chembl_{table}")
        first, total = True, 0
        while rows := cur.fetchmany(chunk):
            df = pd.DataFrame(rows, columns=cols)
            if first:
                con.execute(f"CREATE TABLE chembl_{table} AS SELECT * FROM df")
                first = False
            else:
                con.execute(f"INSERT INTO chembl_{table} SELECT * FROM df")
            total += len(df)
        if first:  # empty table
            con.execute(f"CREATE TABLE chembl_{table} ({', '.join(c + ' VARCHAR' for c in cols)})")
        print(f"  chembl_{table}: {total:,} rows ({len(cols)} cols)")
    src.close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--aact-zip", type=Path,
                    help="AACT flat-files zip; omit if you built aact_* tables with fetch_ctgov.py")
    ap.add_argument("--chembl-db", type=Path,
                    help="ChEMBL SQLite file; omit if you used fetch_chembl_api.py")
    ap.add_argument("--db", default="data/trials.duckdb", type=Path)
    ap.add_argument("--extract-dir", type=Path, help="where to unzip AACT files (default: next to the zip)")
    args = ap.parse_args()

    for p in (args.aact_zip, args.chembl_db):
        if p is not None and not p.exists():
            sys.exit(f"Not found: {p}")
    args.db.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(args.db))
    if args.aact_zip:
        extract_dir = args.extract_dir or args.aact_zip.with_suffix("")
        print(f"Loading AACT from {args.aact_zip}")
        load_aact(con, args.aact_zip, extract_dir)
    else:
        print("No --aact-zip given: keeping existing aact_* tables (e.g. from fetch_ctgov.py)")
    if args.chembl_db:
        print(f"Loading ChEMBL from {args.chembl_db}")
        load_chembl(con, args.chembl_db)
    else:
        print("No --chembl-db given: keeping existing chembl_* tables (e.g. from fetch_chembl_api.py)")
    if not args.aact_zip and not args.chembl_db:
        sys.exit("Nothing to load: give --aact-zip and/or --chembl-db")
    con.execute("CREATE OR REPLACE TABLE load_info AS SELECT ? AS aact_zip, ? AS chembl_db, now() AS loaded_at",
                [str(args.aact_zip or "ctgov API"), str(args.chembl_db or "chembl API")])
    con.close()
    print(f"\nDone -> {args.db}")


if __name__ == "__main__":
    main()
