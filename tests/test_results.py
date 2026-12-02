#!/usr/bin/env python3
"""Tests for fetch_results.py: p-value parsing, endpoint classification, and a fetch against a fake API.

    python tests/test_results.py

The fake ClinicalTrials.gov server rejects the first `fields` selection (HTTP 400) to exercise the fallback,
answers `filter.ids` requests, and leaves one requested trial out (it should come back as no_results).
"""
import gzip
import json
import subprocess
import sys
import tempfile
import threading
import urllib.parse
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
# Scripts live either in the folder above tests/ or in a sibling scripts/ folder - use whichever has them.
ROOT = next((d for d in (HERE.parent, HERE.parent / "scripts") if (d / "match_drugs.py").exists()), HERE.parent)
sys.path.insert(0, str(ROOT))
from fetch_results import FIELD_OPTIONS, parse_p, significant, trial_rows  # noqa: E402


def study(nct, outcomes=None):
    s = {"protocolSection": {"identificationModule": {"nctId": nct}}, "hasResults": outcomes is not None}
    if outcomes is not None:
        s["resultsSection"] = {"outcomeMeasuresModule": {"outcomeMeasures": [
            {"type": typ, "title": f"{typ} outcome", "analyses": [{"pValue": p, "statisticalMethod": "ANCOVA"}
                                                                  for p in ps]}
            for typ, ps in outcomes]}}
    return s


STUDIES = {
    "NCT00000001": study("NCT00000001", [("PRIMARY", ["<0.001"]), ("SECONDARY", ["0.40"])]),   # met
    "NCT00000002": study("NCT00000002", [("PRIMARY", ["0.21", ">0.05"]), ("SECONDARY", ["0.01"])]),  # not met
    "NCT00000003": study("NCT00000003", [("PRIMARY", [])]),                     # results, no test
    "NCT00000004": study("NCT00000004"),                                       # no results
    # NCT00000005 is requested but the fake API doesn't return it
}


class Fake(BaseHTTPRequestHandler):
    requests = []

    def do_GET(self):
        q = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        Fake.requests.append(q)
        if q.get("fields", [None])[0] == FIELD_OPTIONS[0]:
            self.send_response(400)
            self.end_headers()
            return
        ids = q["filter.ids"][0].split(",")
        body = json.dumps({"studies": [STUDIES[i] for i in ids if i in STUDIES]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


def make_db(path):
    con = duckdb.connect(str(path))
    con.execute("""
        CREATE TABLE phase2_molecules AS SELECT * FROM (VALUES (1::BIGINT, DATE '2012-01-01'))
            t(parent_molregno, first_p2_start);
        CREATE TABLE trials AS SELECT * FROM (VALUES
            ('NCT00000001', 'COMPLETED', TRUE, FALSE), ('NCT00000002', 'COMPLETED', FALSE, TRUE),
            ('NCT00000003', 'TERMINATED', TRUE, FALSE), ('NCT00000004', 'COMPLETED', TRUE, FALSE),
            ('NCT00000005', 'COMPLETED', TRUE, FALSE), ('NCT00000006', 'RECRUITING', TRUE, FALSE),
            ('NCT00000007', 'COMPLETED', FALSE, FALSE))
            t(nct_id, overall_status, has_p2, has_p3);
        CREATE TABLE trial_molecule AS SELECT nct_id, 1::BIGINT AS parent_molregno, TRUE AS is_study_drug
            FROM trials;
    """)
    con.close()


def main():
    # p-values
    assert parse_p("<0.001") == ("<", 0.001)
    assert parse_p("0.034") == ("=", 0.034)
    assert parse_p("≤ 0.05") == ("<=", 0.05)
    assert parse_p("0,02") == ("=", 0.02)
    assert parse_p("1.2E-4") == ("=", 1.2e-4)
    assert parse_p("NA") == (None, None) and parse_p(None) == (None, None)
    assert significant("<", 0.05) is True and significant("=", 0.05) is False
    assert significant(">", 0.05) is False and significant(None, None) is None
    # endpoint classification: secondary outcomes are ignored
    expect = {"NCT00000001": "met", "NCT00000002": "not_met", "NCT00000003": "no_test",
              "NCT00000004": "no_results"}
    for nct, want in expect.items():
        got = trial_rows(STUDIES[nct])[0][4]
        assert got == want, (nct, got, want)
    t, a = trial_rows(STUDIES["NCT00000002"])
    assert t[2] == 1 and t[3] == 2 and t[5] == 0.05, t          # 1 primary outcome, 2 analyses, min p

    srv = HTTPServer(("127.0.0.1", 0), Fake)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        db = tmp / "t.duckdb"
        make_db(db)
        cmd = [sys.executable, str(ROOT / "fetch_results.py"), "--db", str(db), "--out", str(tmp / "snap"),
               "--report", str(tmp / "rep"), "--batch", "2", "--pause", "0",
               "--base-url", f"http://127.0.0.1:{srv.server_port}/api/v2/studies"]
        r = subprocess.run(cmd, capture_output=True, text=True)
        print(r.stdout[-1500:], r.stderr[-1500:])
        assert r.returncode == 0
        # only finished Phase 2/3 trials requested: not the recruiting one, not the non-Phase-2/3 one
        asked = {i for q in Fake.requests if "filter.ids" in q for i in q["filter.ids"][0].split(",")}
        assert asked == {f"NCT0000000{i}" for i in range(1, 6)}, asked
        assert any("fields" in q and q["fields"][0] == FIELD_OPTIONS[1] for q in Fake.requests)  # fell back
        con = duckdb.connect(str(db))
        res = dict(con.execute("SELECT nct_id, primary_result FROM trial_results").fetchall())
        assert res == {**expect, "NCT00000005": "no_results"}, res
        n = con.execute("SELECT count(*) FROM trial_primary_analyses").fetchall()[0][0]
        assert n == 3, n
        types = dict(con.execute("SELECT column_name, data_type FROM information_schema.columns "
                                 "WHERE table_name = 'trial_results'").fetchall())
        assert types["has_results"] == "BOOLEAN" and types["primary_result"] == "VARCHAR", types
        con.close()
        assert (tmp / "rep" / "results_summary.txt").exists()

        # resumable: a rerun makes no new requests
        before = len(Fake.requests)
        assert subprocess.run(cmd, capture_output=True, text=True).returncode == 0
        assert len(Fake.requests) == before
        with gzip.open(next((tmp / "snap").glob("batch_*.json.gz")), "rt") as f:
            assert isinstance(json.load(f), list)
    srv.shutdown()
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
