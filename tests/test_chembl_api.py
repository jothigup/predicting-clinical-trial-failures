#!/usr/bin/env python3
"""End-to-end test of the no-download path: ClinicalTrials.gov API + ChEMBL via chembl_webresource_client,
both against fake local servers.

    python tests/test_chembl_api.py

The fake ChEMBL server speaks the protocol the real client uses: it serves the /spore schema, answers
list queries sent as POST (JSON list of [param, value] pairs, X-HTTP-Method-Override: GET), and
/set/ID1;ID2 batch lookups. Exercises: chunked paging, a 503 mid-query (which the client itself does
not retry), 'only' field selection being rejected, a parent molecule with no max phase fetched by ID,
resume from cache, and the guard that stops if the phase filter is ignored.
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
sys.path.insert(0, str(HERE))
from test_api_fetch import FakeAPI as FakeCtgov  # noqa: E402


def mol(cid, name, mtype, phase, approval=None, parent=None, syns=()):
    return {"molecule_chembl_id": cid, "pref_name": name, "molecule_type": mtype,
            "max_phase": None if phase is None else f"{phase}.0", "first_approval": approval,
            "molecule_hierarchy": {"molecule_chembl_id": cid, "parent_chembl_id": parent or cid,
                                   "active_chembl_id": parent or cid},
            "molecule_synonyms": [{"molecule_synonym": s.title(), "syn_type": t, "synonyms": s} for s, t in syns],
            "molecule_structures": {"canonical_smiles": f"SMILES_{cid}", "standard_inchi_key": f"KEY_{cid}",
                                    "molfile": "M" * 3000},   # bulky - must not be cached
            "molecule_properties": {"mw_freebase": "412.50", "alogp": "3.10", "num_ro5_violations": "0",
                                    "molecular_species": "NEUTRAL", "qed_weighted": "0.71",
                                    "unused_prop": "x"},
            "cross_references": [{"xref_src": "Wikipedia", "xref_id": "x" * 500}]}  # unused - must not be cached


MOLECULES = [
    mol("CHEMBL001", "ABC-123", "Small molecule", 3, syns=[("ABC 123", "RESEARCH_CODE")]),
    mol("CHEMBL002", "PEMBROLIZUMAB", "Antibody", 4, 2014, syns=[("MK-3475", "RESEARCH_CODE"),
                                                                 ("KEYTRUDA", "TRADE_NAME")]),
    # parent has NO max phase -> must be fetched via __in because the salt points to it
    mol("CHEMBL003", "IMATINIB", "Small molecule", None, 2001),
    mol("CHEMBL004", "IMATINIB MESYLATE", "Small molecule", 4, 2001, parent="CHEMBL003",
        syns=[("GLEEVEC", "TRADE_NAME")]),
    mol("CHEMBL005", "DOCETAXEL", "Small molecule", 4, 1996),
    mol("CHEMBL006", "XYZ-77", "Small molecule", 2, syns=[("XYZ77", "RESEARCH_CODE")]),
    mol("CHEMBL007", "ALPHA-1", "Small molecule", 1, syns=[("ZETA", "OTHER")]),
    mol("CHEMBL008", "BETA-2", "Small molecule", 1, syns=[("ZETA", "OTHER")]),
]
# ~5,000 preclinical compounds (no max phase) with bulky structures, like the real database
PRECLINICAL = [mol(f"CHEMBL9{i:06d}", None, "Small molecule", None) for i in range(5000)]
for m in PRECLINICAL:
    m["molecule_structures"] = {"molfile": "X" * 2000}
INDICATIONS = [
    {"drugind_id": 1, "molecule_chembl_id": "CHEMBL006", "parent_molecule_chembl_id": "CHEMBL006",
     "max_phase_for_ind": "2.0", "mesh_id": "D000001", "mesh_heading": "Some Disease",
     "efo_id": "EFO_1", "efo_term": "some disease",
     "indication_refs": [{"ref_type": "ClinicalTrials", "ref_id": "NCT00000007",
                          "ref_url": "https://clinicaltrials.gov/search?id=%22NCT00000007%22"}]},
    {"drugind_id": 2, "molecule_chembl_id": "CHEMBL002", "parent_molecule_chembl_id": "CHEMBL002",
     "max_phase_for_ind": "4.0", "mesh_id": "D000002", "mesh_heading": "Lung Neoplasms",
     "efo_id": "EFO_2", "efo_term": "lung cancer",
     "indication_refs": [{"ref_type": "ClinicalTrials", "ref_id": "NCT00000002,NCT99999999", "ref_url": None},
                         {"ref_type": "FDA", "ref_id": "label", "ref_url": None}]},
]
MECHANISMS = [{"mec_id": 1, "molecule_chembl_id": "CHEMBL002", "mechanism_of_action": "PD-1 inhibitor",
               "target_chembl_id": "CHEMBL3307223", "action_type": "INHIBITOR"}]
TARGETS = [{"target_chembl_id": "CHEMBL3307223", "pref_name": "Programmed cell death protein 1",
            "target_type": "SINGLE PROTEIN", "organism": "Homo sapiens"}]


RESOURCES = {"molecule": ("molecules", "molecule_chembl_id"),
             "drug_indication": ("drug_indications", "drugind_id"),
             "mechanism": ("mechanisms", "mec_id"),
             "target": ("targets", "target_chembl_id"),
             "status": (None, None)}
SPORE = {"methods": {f"GET_{r}_dispatch_detail": {"resource_name": r, "collection_name": c,
                                                   "formats": ["json"], "default_format": "application/json"}
                     for r, (c, _) in RESOURCES.items() if c}}


class FakeChembl(BaseHTTPRequestHandler):
    calls = 0
    list_queries = 0
    fail_on_list_query = 5       # one 503 mid-run (the client does not retry POSTs itself)
    reject_only = True           # 'only' field selection -> 400, exercising the fallback
    ignore_phase_filter = False  # scenario 2
    bytes_sent = 0

    def _path(self):
        return urllib.parse.urlparse(self.path).path.split("/data/", 1)[-1]

    def do_GET(self):
        FakeChembl.calls += 1
        path = self._path()
        if path == "spore":
            return self._send(200, SPORE)
        if path.startswith("status"):
            return self._send(200, {"chembl_db_version": "ChEMBL_99", "status": "UP"})
        parts = path.removesuffix(".json").split("/")
        coll, idf = RESOURCES[parts[0]]
        src = self._source(parts[0])
        if len(parts) == 3 and parts[1] == "set":            # /molecule/set/ID1;ID2
            want = set(urllib.parse.unquote(parts[2]).split(";"))
            return self._send(200, {coll: [r for r in src if str(r[idf]) in want]})
        hit = [r for r in src if str(r[idf]) == parts[1]]     # /molecule/ID
        return self._send(200, hit[0]) if hit else self._send(404, {"error": "not found"})

    def do_POST(self):
        FakeChembl.calls += 1
        n = int(self.headers.get("Content-Length", 0))
        pairs = json.loads(self.rfile.read(n) or b"[]")
        assert self.headers.get("X-HTTP-Method-Override") == "GET"
        name = self._path().removesuffix(".json")
        coll, _ = RESOURCES[name]
        params = {}
        for k, v in pairs:
            params.setdefault(k, []).append(v)
        if "only" in params and FakeChembl.reject_only:
            return self._send(400, {"error": "only not supported"})
        FakeChembl.list_queries += 1
        if FakeChembl.list_queries == FakeChembl.fail_on_list_query:
            return self._send(503, {"error": "busy"})
        recs = self._source(name)
        if "max_phase" in params and not FakeChembl.ignore_phase_filter:
            ph = float(urllib.parse.unquote(str(params["max_phase"][0])))
            recs = [r for r in recs if r.get("max_phase") is not None and float(r["max_phase"]) == ph]
        lim, off = int(params.get("limit", [20])[0]), int(params.get("offset", [0])[0])
        self._send(200, {coll: recs[off:off + lim],
                         "page_meta": {"total_count": len(recs), "limit": lim, "offset": off}})

    @staticmethod
    def _source(name):
        return {"molecule": MOLECULES + PRECLINICAL, "drug_indication": INDICATIONS,
                "mechanism": MECHANISMS, "target": TARGETS}[name]

    def _send(self, code, body):
        data = json.dumps(body).encode()
        FakeChembl.bytes_sent += len(data)
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


def serve(handler):
    srv = HTTPServer(("127.0.0.1", 0), handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv.server_port


def run(*args):
    print("$", " ".join(str(a) for a in args))
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def main():
    ct_port, ch_port = serve(FakeCtgov), serve(FakeChembl)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        db = tmp / "t.duckdb"
        run("fetch_ctgov.py", "fetch", "--out", tmp / "snap", "--pause", "0",
            "--base-url", f"http://127.0.0.1:{ct_port}/api/v2/studies")
        run("fetch_ctgov.py", "build", "--pages", tmp / "snap", "--db", db)
        run("fetch_chembl_api.py", "--db", db, "--cache", tmp / "chembl_cache", "--retries", "2", "--backoff", "0", "--page-size", "2",
            "--base-url", f"http://127.0.0.1:{ch_port}/chembl/api/data")
        run("match_drugs.py", "--db", db, "--out", tmp / "out")
        # second run must resume entirely from cache (no new data requests)
        before = FakeChembl.calls
        run("fetch_chembl_api.py", "--db", db, "--cache", tmp / "chembl_cache", "--retries", "2", "--backoff", "0", "--page-size", "2",
            "--base-url", f"http://127.0.0.1:{ch_port}/chembl/api/data")
        cached_calls = FakeChembl.calls - before

        sent_scenario1 = FakeChembl.bytes_sent

        # Scenario 2: the API ignores even the max_phase filter -> script must stop early, not page everything
        FakeChembl.ignore_phase_filter, FakeChembl.bytes_sent = True, 0
        r = subprocess.run([sys.executable, "fetch_chembl_api.py", "--db", str(tmp / "t2.duckdb"),
                            "--cache", str(tmp / "cache2"), "--retries", "2", "--backoff", "0",
                            "--max-per-phase", "1000",
                            "--base-url", f"http://127.0.0.1:{ch_port}/chembl/api/data"],
                           cwd=ROOT, capture_output=True, text=True)
        stop_msg, sent_scenario2 = r.stdout + r.stderr, FakeChembl.bytes_sent
        print(stop_msg.strip().splitlines()[-3:])

        con = duckdb.connect(str(db))
        mols = sorted(r[0] for r in con.execute("SELECT pref_name FROM phase2_molecules").fetchall())
        imat = con.execute("""SELECT approved_before_p2_entry FROM phase2_molecules
                              WHERE pref_name = 'IMATINIB'""").fetchone()
        tgt = con.execute("SELECT pref_name FROM chembl_target_dictionary").fetchall()
        abc_props = con.execute("""SELECT mw_freebase, alogp, num_ro5_violations, molecular_species,
                                          canonical_smiles, standard_inchi_key
                                   FROM phase2_molecules WHERE pref_name = 'ABC-123'""").fetchone()
        cache_text = b"".join(__import__("gzip").open(f).read() for f in (tmp / "chembl_cache").rglob("*.json.gz"))
        release = con.execute("SELECT release FROM chembl_release").fetchone()[0]
        con.close()

    assert mols == ["ABC-123", "IMATINIB", "PEMBROLIZUMAB", "XYZ-77"], mols
    assert imat == (True,), imat
    assert tgt == [("Programmed cell death protein 1",)], tgt
    assert abc_props == (412.5, 3.1, 0.0, "NEUTRAL", "SMILES_CHEMBL001", "KEY_CHEMBL001"), abc_props
    assert b"MMMMMMMMMM" not in cache_text and b"xref_src" not in cache_text and b"unused_prop" not in cache_text, \
        "molfile / unused fields leaked into the cache"
    assert release == "ChEMBL_99", release
    assert cached_calls == 1, f"expected only the status call on re-run, got {cached_calls}"
    preclinical_bytes = len(json.dumps(PRECLINICAL))
    assert sent_scenario1 < preclinical_bytes / 10, (sent_scenario1, preclinical_bytes)
    assert r.returncode != 0 and "Stopped" in stop_msg, stop_msg
    assert sent_scenario2 < preclinical_bytes / 100, (sent_scenario2, preclinical_bytes)
    print(f"\nScenario 1 transferred {sent_scenario1/1e3:,.0f} kB "
          f"(preclinical compounds alone would be {preclinical_bytes/1e6:,.1f} MB)")
    print(f"Scenario 2 stopped after {sent_scenario2/1e3:,.1f} kB")
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
