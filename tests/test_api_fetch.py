#!/usr/bin/env python3
"""End-to-end test of the API path against a fake local ClinicalTrials.gov v2 server.

    python tests/test_api_fetch.py

Exercises: pagination via nextPageToken, a 429 retry, fallback when `fields` is rejected,
arm links via armGroupLabels AND via armGroups[].interventionNames, then build -> ChEMBL load -> match.
"""
import json
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import duckdb

HERE = Path(__file__).resolve().parent
# Scripts live either in the folder above tests/ or in a sibling scripts/ folder - use whichever has them.
ROOT = next((d for d in (HERE.parent, HERE.parent / "scripts") if (d / "match_drugs.py").exists()), HERE.parent)


def study(nct, stype, phases, status, start, title, interventions, arms=(), sponsor=("Acme Bio", "INDUSTRY"),
          other_names=None, link_from_arms_only=False):
    ivs = []
    for typ, name, labels in interventions:
        iv = {"type": typ, "name": name}
        if labels and not link_from_arms_only:
            iv["armGroupLabels"] = labels
        if other_names and name in other_names:
            iv["otherNames"] = other_names[name]
        ivs.append(iv)
    return {"protocolSection": {
        "identificationModule": {"nctId": nct, "briefTitle": title},
        "statusModule": {"overallStatus": status, "startDateStruct": {"date": start}},
        "sponsorCollaboratorsModule": {"leadSponsor": {"name": sponsor[0], "class": sponsor[1]}},
        "designModule": {"studyType": stype, "phases": phases},
        "armsInterventionsModule": {"armGroups": [
            {"label": lab, "type": t, "interventionNames": names} for lab, t, names in arms],
            "interventions": ivs},
    }}


STUDIES = [
    study("NCT00000001", "INTERVENTIONAL", ["PHASE2"], "TERMINATED", "2012-03-01", "ABC-123",
          [("DRUG", "ABC-123 10 mg tablets", ["ABC-123"]), ("DRUG", "Placebo to match ABC-123", ["Placebo"])],
          arms=[("ABC-123", "EXPERIMENTAL", []), ("Placebo", "PLACEBO_COMPARATOR", [])]),
    study("NCT00000002", "INTERVENTIONAL", ["PHASE2", "PHASE3"], "COMPLETED", "2014-01", "Pembro",
          [("BIOLOGICAL", "Pembrolizumab (MK-3475)", ["x"]), ("DRUG", "Docetaxel", ["x"])],
          arms=[("Pembro + doce", "EXPERIMENTAL", ["Biological: Pembrolizumab (MK-3475)", "Drug: Docetaxel"]),
                ("Doce", "ACTIVE_COMPARATOR", ["Drug: Docetaxel"])],
          sponsor=("Big Pharma", "INDUSTRY"), other_names={"Pembrolizumab (MK-3475)": ["Keytruda"]},
          link_from_arms_only=True),
    study("NCT00000003", "INTERVENTIONAL", ["PHASE1"], "COMPLETED", "2010-05-01", "FIH",
          [("DRUG", "ABC 123", ["Esc"])], arms=[("Esc", "EXPERIMENTAL", [])]),
    study("NCT00000004", "INTERVENTIONAL", ["PHASE3"], "RECRUITING", "2015-09-01", "Pivotal",
          [("DRUG", "abc123", ["A"])], arms=[("A", "EXPERIMENTAL", [])]),
    study("NCT00000005", "INTERVENTIONAL", ["PHASE2"], "COMPLETED", "2005-02-01", "Imatinib",
          [("DRUG", "Imatinib Mesylate 400mg", [])], sponsor=("University Hospital", "OTHER")),
    study("NCT00000006", "INTERVENTIONAL", ["PHASE2"], "WITHDRAWN", "2018-01-01", "Mystery",
          [("DRUG", "Mystery-999", ["M"])], arms=[("M", "EXPERIMENTAL", [])], sponsor=("Small Lab", "OTHER")),
    study("NCT00000007", "INTERVENTIONAL", ["PHASE2"], "COMPLETED", "2011-01-01", "Q",
          [("DRUG", "Codename Q", ["Q"])], arms=[("Q", "EXPERIMENTAL", [])], sponsor=("Q Corp", "INDUSTRY")),
    study("NCT00000008", "OBSERVATIONAL", [], "COMPLETED", "2011-01-01", "Registry",
          [("DRUG", "ABC-123", [])]),
    study("NCT00000009", "INTERVENTIONAL", ["PHASE2"], "COMPLETED", "2013-01-01", "Zeta",
          [("DRUG", "Zeta", ["Z"])], arms=[("Z", "EXPERIMENTAL", [])], sponsor=("Uni", "OTHER")),
]
PAGES = [STUDIES[:5], STUDIES[5:]]


class FakeAPI(BaseHTTPRequestHandler):
    calls = 0

    def do_GET(self):
        FakeAPI.calls += 1
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        if "fields" in q:                      # pretend module-level field paths are rejected
            return self._send(400, {"error": "unknown field"})
        if FakeAPI.calls == 3:                 # one transient rate-limit
            return self._send(429, {"error": "slow down"})
        page = int(q.get("pageToken", ["0"])[0])
        body = {"studies": PAGES[page]}
        if page + 1 < len(PAGES):
            body["nextPageToken"] = str(page + 1)
        if page == 0:
            body["totalCount"] = len(STUDIES)
        self._send(200, body)

    def _send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def run(*args):
    print("$", " ".join(str(a) for a in args))
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def main():
    srv = HTTPServer(("127.0.0.1", 0), FakeAPI)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{srv.server_port}/api/v2/studies"

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        run("fetch_ctgov.py", "fetch", "--out", tmp / "snap", "--base-url", base, "--pause", "0")
        run("fetch_ctgov.py", "build", "--pages", tmp / "snap", "--db", tmp / "t.duckdb")
        run(HERE / "make_fixture.py", "--out", tmp / "fx")
        run("load_data.py", "--chembl-db", tmp / "fx" / "chembl_fixture.db", "--db", tmp / "t.duckdb")
        run("match_drugs.py", "--db", tmp / "t.duckdb", "--out", tmp / "out")

        con = duckdb.connect(str(tmp / "t.duckdb"))
        mols = sorted(r[0] for r in con.execute("SELECT pref_name FROM phase2_molecules").fetchall())
        roles = dict(con.execute("SELECT name, arm_role FROM drug_interventions").fetchall())
        abc = con.execute("""SELECT first_p1_start, first_p2_start, first_p3_start
                             FROM phase2_molecules WHERE pref_name = 'ABC-123'""").fetchone()
        imat = con.execute("""SELECT mw_freebase, canonical_smiles IS NOT NULL
                              FROM phase2_molecules WHERE pref_name = 'IMATINIB'""").fetchone()
        con.close()

    assert mols == ["ABC-123", "IMATINIB", "PEMBROLIZUMAB", "XYZ-77"], mols
    assert roles["Docetaxel"] == "background", roles
    assert roles["Pembrolizumab (MK-3475)"] == "experimental", roles
    assert roles["Placebo to match ABC-123"] == "placebo", roles
    assert roles["Imatinib Mesylate 400mg"] == "unlinked", roles
    assert [str(d) for d in abc] == ["2010-05-01", "2012-03-01", "2015-09-01"], abc
    assert imat == (493.6, True), imat   # properties come from the parent molecule (SQLite route)
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
