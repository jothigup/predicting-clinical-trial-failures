#!/usr/bin/env python3
"""Pull studies from the ClinicalTrials.gov API v2 into AACT-shaped tables in DuckDB.

Use this instead of the AACT zip. It writes the same aact_* tables that match_drugs.py reads.

Step 1 - fetch (resumable; raw pages are kept as a dated snapshot):
    python fetch_ctgov.py fetch --out data/ctgov_snapshots/2026-11-25

Step 2 - convert pages to tables:
    python fetch_ctgov.py build --pages data/ctgov_snapshots/2026-11-25 --db data/trials.duckdb

Then fetch ChEMBL (python fetch_chembl_api.py --db data/trials.duckdb) and run match_drugs.py.

By default only interventional studies are fetched. Use --since YYYY-MM-DD to fetch only
records updated since a date (for incremental monitoring later).
"""
import argparse
import gzip
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import duckdb
import pandas as pd

BASE_URL = "https://clinicaltrials.gov/api/v2/studies"
FIELDS = [
    "protocolSection.identificationModule",
    "protocolSection.statusModule",
    "protocolSection.sponsorCollaboratorsModule",
    "protocolSection.designModule",
    "protocolSection.armsInterventionsModule",
    "protocolSection.conditionsModule",
    "protocolSection.contactsLocationsModule",
    "protocolSection.eligibilityModule",
    "derivedSection.conditionBrowseModule",
]


# ------------------------------------------------------------------ fetch
def http_get_json(url: str, max_tries: int = 6) -> dict:
    for attempt in range(max_tries):
        try:
            req = urllib.request.Request(url, headers={"Accept": "application/json",
                                                       "User-Agent": "trial-pipeline/0.1"})
            with urllib.request.urlopen(req, timeout=120) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 400:
                raise  # bad request - retrying won't help
            if e.code not in (429, 500, 502, 503, 504):
                raise
            wait = 2 ** attempt * 5
            print(f"  HTTP {e.code}; retrying in {wait}s")
        except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
            wait = 2 ** attempt * 5
            print(f"  {type(e).__name__}: {e}; retrying in {wait}s")
        time.sleep(wait)
    sys.exit(f"Giving up after {max_tries} attempts: {url}")


def fetch(out: Path, base_url: str, page_size: int, interventional_only: bool, since: str | None,
          pause: float) -> None:
    out.mkdir(parents=True, exist_ok=True)
    state_path = out / "state.json"
    state = json.loads(state_path.read_text()) if state_path.exists() else {
        "next_token": None, "pages": 0, "studies": 0, "use_fields": True, "done": False}
    if state["done"]:
        print(f"Snapshot already complete: {state['studies']:,} studies in {state['pages']} pages")
        return

    filters = []
    if interventional_only:
        filters.append("AREA[StudyType]INTERVENTIONAL")
    if since:
        filters.append(f"AREA[LastUpdatePostDate]RANGE[{since},MAX]")

    while True:
        params = {"format": "json", "pageSize": page_size}
        if state["use_fields"]:
            params["fields"] = ",".join(FIELDS)
        if filters:
            params["filter.advanced"] = " AND ".join(filters)
        if state["next_token"]:
            params["pageToken"] = state["next_token"]
        else:
            params["countTotal"] = "true"
        url = f"{base_url}?{urllib.parse.urlencode(params)}"

        try:
            data = http_get_json(url)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            if state["use_fields"] and state["pages"] == 0:
                print(f"  HTTP 400 with field selection ({body}); retrying with full records")
                state["use_fields"] = False
                continue
            if state["next_token"]:
                sys.exit(f"HTTP {e.code} on resume ({body}). The page token may have expired: "
                         f"delete {out} and start again.")
            sys.exit(f"HTTP {e.code}: {body}")

        if "totalCount" in data:
            print(f"Total matching studies: {data['totalCount']:,}")
        studies = data.get("studies", [])
        state["pages"] += 1
        page_file = out / f"page_{state['pages']:05d}.json.gz"
        with gzip.open(page_file, "wt", encoding="utf-8") as f:
            json.dump(studies, f)
        state["studies"] += len(studies)
        state["next_token"] = data.get("nextPageToken")
        state["done"] = not state["next_token"]
        state_path.write_text(json.dumps(state))
        print(f"\r  page {state['pages']}: {state['studies']:,} studies", end="", flush=True)
        if state["done"]:
            break
        time.sleep(pause)
    print(f"\nDone: {state['studies']:,} studies in {state['pages']} pages -> {out}")


# ------------------------------------------------------------------ build tables
COLUMNS = {
    "studies": ["nct_id", "study_type", "phase", "overall_status", "start_date", "primary_completion_date",
                "completion_date", "why_stopped", "brief_title", "official_title", "enrollment",
                "enrollment_type", "study_first_posted_date", "last_update_posted_date"],
    "sponsors": ["id", "nct_id", "agency_class", "lead_or_collaborator", "name"],
    "design_groups": ["id", "nct_id", "group_type", "title", "description"],
    "interventions": ["id", "nct_id", "intervention_type", "name", "description"],
    "intervention_other_names": ["id", "nct_id", "intervention_id", "name"],
    "design_group_interventions": ["id", "nct_id", "design_group_id", "intervention_id"],
    "conditions": ["id", "nct_id", "name", "downcase_name"],
    "browse_conditions": ["id", "nct_id", "mesh_id", "mesh_term", "downcase_mesh_term", "mesh_type"],
    "designs": ["nct_id", "allocation", "intervention_model", "primary_purpose", "masking"],
    "eligibilities": ["nct_id", "gender", "minimum_age", "maximum_age", "healthy_volunteers", "criteria"],
    "overall_officials": ["id", "nct_id", "role", "name", "affiliation"],
    "facilities": ["id", "nct_id", "name", "city", "state", "zip", "country", "status"],
}


def g(d, *path):
    for p in path:
        if not isinstance(d, dict):
            return None
        d = d.get(p)
    return d


def study_rows(s: dict) -> dict[str, list]:
    ps = s.get("protocolSection", {})
    nct = g(ps, "identificationModule", "nctId")
    rows = {t: [] for t in COLUMNS}
    if not nct:
        return rows
    st, de, ai = ps.get("statusModule", {}), ps.get("designModule", {}), ps.get("armsInterventionsModule", {})
    rows["studies"].append([
        nct, de.get("studyType"), "/".join(de.get("phases") or []), st.get("overallStatus"),
        g(st, "startDateStruct", "date"), g(st, "primaryCompletionDateStruct", "date"),
        g(st, "completionDateStruct", "date"), st.get("whyStopped"),
        g(ps, "identificationModule", "briefTitle"), g(ps, "identificationModule", "officialTitle"),
        g(de, "enrollmentInfo", "count"), g(de, "enrollmentInfo", "type"),
        g(st, "studyFirstPostDateStruct", "date"), g(st, "lastUpdatePostDateStruct", "date"),
    ])

    sc = ps.get("sponsorCollaboratorsModule", {})
    sponsors = ([("lead", sc["leadSponsor"])] if sc.get("leadSponsor") else []) + \
               [("collaborator", c) for c in sc.get("collaborators") or []]
    for k, (role, sp) in enumerate(sponsors):
        rows["sponsors"].append([f"{nct}:{k}", nct, sp.get("class"), role, sp.get("name")])

    groups = ai.get("armGroups") or []
    label_to_gid = {}
    for k, a in enumerate(groups):
        gid = f"{nct}:g{k}"
        label_to_gid[(a.get("label") or "").strip().lower()] = gid
        rows["design_groups"].append([gid, nct, a.get("type"), a.get("label"), a.get("description")])

    links = set()
    name_to_iid = {}
    for k, iv in enumerate(ai.get("interventions") or []):
        iid = f"{nct}:i{k}"
        rows["interventions"].append([iid, nct, iv.get("type"), iv.get("name"), iv.get("description")])
        name_to_iid[f"{iv.get('type', '')}: {iv.get('name', '')}".strip().lower()] = iid
        name_to_iid.setdefault((iv.get("name") or "").strip().lower(), iid)
        for j, on in enumerate(iv.get("otherNames") or []):
            rows["intervention_other_names"].append([f"{iid}:o{j}", nct, iid, on])
        for lab in iv.get("armGroupLabels") or []:
            gid = label_to_gid.get(lab.strip().lower())
            if gid:
                links.add((gid, iid))
    # Also link from the arm side ("Drug: X" names), in case armGroupLabels is missing
    for k, a in enumerate(groups):
        gid = f"{nct}:g{k}"
        for nm in a.get("interventionNames") or []:
            key = nm.strip().lower()
            iid = name_to_iid.get(key) or name_to_iid.get(key.split(":", 1)[-1].strip())
            if iid:
                links.add((gid, iid))
    for k, (gid, iid) in enumerate(sorted(links)):
        rows["design_group_interventions"].append([f"{nct}:l{k}", nct, gid, iid])

    for k, c in enumerate(g(ps, "conditionsModule", "conditions") or []):
        rows["conditions"].append([f"{nct}:c{k}", nct, c, c.lower()])
    for k, m in enumerate(g(s, "derivedSection", "conditionBrowseModule", "meshes") or []):
        term = m.get("term")
        rows["browse_conditions"].append([f"{nct}:m{k}", nct, m.get("id"), term,
                                          term.lower() if term else None, "mesh-list"])

    di = de.get("designInfo") or {}
    rows["designs"].append([nct, di.get("allocation"), di.get("interventionModel"),
                            di.get("primaryPurpose"), g(di, "maskingInfo", "masking")])
    el = ps.get("eligibilityModule", {})
    if el:
        rows["eligibilities"].append([nct, el.get("sex"), el.get("minimumAge"), el.get("maximumAge"),
                                      el.get("healthyVolunteers"), el.get("eligibilityCriteria")])
    cl = ps.get("contactsLocationsModule", {})
    for k, o in enumerate(cl.get("overallOfficials") or []):
        rows["overall_officials"].append([f"{nct}:p{k}", nct, o.get("role"), o.get("name"), o.get("affiliation")])
    for k, loc in enumerate(cl.get("locations") or []):
        rows["facilities"].append([f"{nct}:f{k}", nct, loc.get("facility"), loc.get("city"), loc.get("state"),
                                   loc.get("zip"), loc.get("country"), loc.get("status")])
    return rows


def flush(con, buf: dict, created: set) -> None:
    for table, rows in buf.items():
        if not rows:
            continue
        df = pd.DataFrame(rows, columns=COLUMNS[table]).astype("string")  # noqa: F841 - DuckDB reads it by name
        if table in created:
            con.execute(f"INSERT INTO aact_{table} SELECT * FROM df")
        else:
            con.execute(f"CREATE OR REPLACE TABLE aact_{table} AS SELECT * FROM df")
            created.add(table)
        rows.clear()


def build(pages: Path, db: Path, batch_pages: int = 25) -> None:
    files = sorted(pages.glob("page_*.json.gz"))
    if not files:
        sys.exit(f"No page_*.json.gz files in {pages}")
    state_path = pages / "state.json"
    if state_path.exists() and not json.loads(state_path.read_text()).get("done"):
        print("WARNING: this snapshot is incomplete (fetch didn't finish). Building anyway.")
    db.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(db))
    created: set = set()
    buf = {t: [] for t in COLUMNS}
    seen = set()
    for i, f in enumerate(files, 1):
        with gzip.open(f, "rt", encoding="utf-8") as fh:
            for s in json.load(fh):
                nct = g(s, "protocolSection", "identificationModule", "nctId")
                if not nct or nct in seen:
                    continue
                seen.add(nct)
                for t, r in study_rows(s).items():
                    buf[t].extend(r)
        if i % batch_pages == 0:
            flush(con, buf, created)
            print(f"\r  {i}/{len(files)} pages, {len(seen):,} studies", end="", flush=True)
    flush(con, buf, created)
    for t in COLUMNS:  # make sure every table exists even if empty
        if t not in created:
            cols = ", ".join(f"{c} VARCHAR" for c in COLUMNS[t])
            con.execute(f"CREATE OR REPLACE TABLE aact_{t} ({cols})")
    print()
    for t in COLUMNS:
        n = con.execute(f"SELECT count(*) FROM aact_{t}").fetchone()[0]
        print(f"  aact_{t}: {n:,} rows")
    con.execute("CREATE OR REPLACE TABLE ctgov_snapshot_info AS SELECT ? AS pages_dir, ? AS n_studies, now() AS built_at",
                [str(pages), len(seen)])
    con.close()
    print(f"Done -> {db}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch", help="download pages from the API (resumable)")
    f.add_argument("--out", required=True, type=Path, help="snapshot folder, e.g. data/ctgov_snapshots/2026-11-25")
    f.add_argument("--page-size", type=int, default=1000)
    f.add_argument("--all-study-types", action="store_true", help="include observational studies")
    f.add_argument("--since", help="only records updated on/after YYYY-MM-DD")
    f.add_argument("--pause", type=float, default=1.5, help="seconds between requests (stay under ~50/min)")
    f.add_argument("--base-url", default=BASE_URL, help=argparse.SUPPRESS)
    b = sub.add_parser("build", help="convert fetched pages into aact_* tables")
    b.add_argument("--pages", required=True, type=Path)
    b.add_argument("--db", default="data/trials.duckdb", type=Path)
    args = ap.parse_args()

    if args.cmd == "fetch":
        fetch(args.out, args.base_url, args.page_size, not args.all_study_types, args.since, args.pause)
    else:
        build(args.pages, args.db)


if __name__ == "__main__":
    main()
