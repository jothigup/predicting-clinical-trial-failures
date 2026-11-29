#!/usr/bin/env python3
"""Fetch only the ChEMBL data this pipeline needs, using the official chembl_webresource_client.

Replaces the ~5 GB SQLite download. Pulls clinical-stage molecules (one exact max_phase at a time,
plus any parent/linked molecules they reference) with synonyms, parent links, physicochemical
properties and SMILES/InChIKey; all drug indications with their trial references; and drug
mechanisms + targets. Writes the same chembl_* tables as load_data.py, so match_drugs.py runs
unchanged.

Usage:
    pip install chembl_webresource_client
    python fetch_chembl_api.py --db data/trials.duckdb

Each query's (trimmed) results are cached under --cache/<ChEMBL release>/, so a re-run skips
finished queries and each release is kept. The client's own response cache is turned off: it
stores full responses (including bulky structure files) in your home folder.
ChEMBL data is CC BY-SA 3.0 - cite the release.
"""
import argparse
import gzip
import json
import sys
import time
from pathlib import Path

import duckdb
import pandas as pd
import requests

DEFAULT_URL = "https://www.ebi.ac.uk/chembl/api/data"

MOLECULE_FIELDS = ["molecule_chembl_id", "pref_name", "molecule_type", "max_phase", "first_approval",
                   "oral", "parenteral", "topical", "natural_product", "first_in_class",
                   "therapeutic_flag", "molecule_hierarchy", "molecule_synonyms"]
# Physicochemical properties kept per molecule (same column names as ChEMBL's compound_properties)
PROPERTIES = ["mw_freebase", "full_mwt", "alogp", "cx_logp", "cx_logd", "psa", "hba", "hbd", "rtb",
              "aromatic_rings", "heavy_atoms", "num_ro5_violations", "qed_weighted", "np_likeness_score",
              "molecular_species", "full_molformula"]
TEXT_PROPERTIES = {"molecular_species", "full_molformula"}
STRUCTURES = ["canonical_smiles", "standard_inchi_key"]   # the bulky molfile is dropped
MOLECULE_FIELDS = MOLECULE_FIELDS + ["molecule_properties", "molecule_structures"]


def slim(rec: dict, only: list[str]) -> dict:
    """Keep only the fields we use; inside molecule records, keep only the properties/structure
    strings we need. Applied before caching, so the cache stays small even if `only` is ignored."""
    out = {k: rec.get(k) for k in only}
    if isinstance(out.get("molecule_properties"), dict):
        out["molecule_properties"] = {k: out["molecule_properties"].get(k) for k in PROPERTIES}
    if isinstance(out.get("molecule_structures"), dict):
        out["molecule_structures"] = {k: out["molecule_structures"].get(k) for k in STRUCTURES}
    return out




class FilterIgnored(Exception):
    """The API reported far more records than the filter allows - it was silently ignored."""


def make_client(base_url: str, retries: int, backoff: float, page_size: int = 1000):
    """Configure and import chembl_webresource_client (settings must be set before import)."""
    try:
        from chembl_webresource_client.settings import Settings
    except ImportError:
        sys.exit("Missing package: run  pip install chembl_webresource_client")
    s = Settings.Instance()
    s.NEW_CLIENT_URL = base_url.rstrip("/")
    s.CACHING = False            # its cache keeps full responses (incl. molfiles) in ~/ - we cache trimmed results
    s.MAX_LIMIT = page_size      # default is 20 records per request
    s.TOTAL_RETRIES = retries
    s.BACKOFF_FACTOR = backoff
    s.NEW_CLIENT_TIMEOUT = 300
    from chembl_webresource_client.new_client import new_client
    return new_client


class Fetcher:
    """Runs client queries in 1,000-record chunks with retries and a per-chunk cache.

    The client's own retries don't cover list queries (they are sent as POST, which urllib3 doesn't
    retry by default), so one error mid-query would otherwise abort the run.
    """

    def __init__(self, client_factory, cache: Path, retries: int = 6, backoff: float = 2.0, page: int = 1000):
        self._factory, self._client, self.cache = client_factory, None, cache
        self.retries, self.backoff, self.page = retries, backoff, page
        self.flags_file = cache / "api_flags.json"
        flags = json.loads(self.flags_file.read_text()) if self.flags_file.exists() else {}
        self.use_only = flags.get("use_only", True)

    @property
    def client(self):
        """Created on first use: importing the client downloads ChEMBL's API schema."""
        if self._client is None:
            self._client = self._factory()
        return self._client

    def _cached(self, tag):
        f = self.cache / f"{tag}.json.gz"
        if f.exists():
            with gzip.open(f, "rt", encoding="utf-8") as fh:
                return json.load(fh)
        return None

    def _save(self, tag, recs):
        tmp = self.cache / f"{tag}.json.gz.part"
        with gzip.open(tmp, "wt", encoding="utf-8") as fh:
            json.dump(recs, fh)
        tmp.rename(self.cache / f"{tag}.json.gz")

    def _retry(self, fn, what: str):
        from chembl_webresource_client.http_errors import HttpBadRequest, HttpNotFound
        for attempt in range(self.retries + 1):
            try:
                return fn()
            except (HttpBadRequest, HttpNotFound):
                raise                                  # retrying won't help
            except Exception as e:
                if attempt == self.retries:
                    raise
                wait = self.backoff * 2 ** attempt
                print(f"\n  {what}: {type(e).__name__}: {str(e)[:120]} - retrying in {wait:.0f}s")
                time.sleep(wait)

    def _build(self, resource: str, filters: dict | None, only: list[str] | None, limit: int | None = None):
        """A client QuerySet with an explicit page size (the client otherwise fixes it at import)."""
        res = getattr(self.client, resource)
        qs = res.filter(**filters) if filters else res.all()
        if only and self.use_only:
            qs = qs.only(*only)
        qs.query.limit = limit or self.page
        return qs

    def query(self, resource: str, tag: str, filters: dict | None = None, only: list[str] | None = None,
              max_total: int | None = None) -> list[dict]:
        """All records of a filtered query, trimmed to `only` fields, fetched in cached chunks."""
        recs = self._cached(tag)
        if recs is not None:
            print(f"  {tag}: {len(recs):,} (cached)")
            return recs
        try:
            # Count with a 1-record request first, so a filter the server ignores costs ~nothing
            total = self._retry(lambda: len(self._build(resource, filters, only, limit=1)), tag)
        except Exception as e:
            if only and self.use_only:
                print(f"  field selection ('only') failed ({type(e).__name__}); retrying with full records")
                self.use_only = False
                self.flags_file.write_text(json.dumps({"use_only": False}))
                return self.query(resource, tag, filters, only, max_total)
            raise
        if max_total is not None and total > max_total:
            raise FilterIgnored(f"{resource} {filters}: API reports {total:,} records "
                                f"(expected at most {max_total:,})")
        qs = self._build(resource, filters, only)
        recs, chunk_tags = [], []
        for off in range(0, total, self.page):
            ct = f"{tag}__{off:08d}"
            chunk_tags.append(ct)
            chunk = self._cached(ct)
            if chunk is None:
                chunk = self._retry(
                    lambda: [slim(r, only) if only else dict(r) for r in qs[off:off + self.page]],
                    f"{tag} records {off:,}-{off + self.page:,}")
                self._save(ct, chunk)
            recs.extend(chunk)
            print(f"\r  {tag}: {len(recs):,} / {total:,}", end="", flush=True)
        print(f"\r  {tag}: {len(recs):,} / {total:,}")
        self._save(tag, recs)
        for ct in chunk_tags:                          # the combined file replaces the chunks
            (self.cache / f"{ct}.json.gz").unlink(missing_ok=True)
        return recs

    def by_ids(self, resource: str, ids: list[str], only: list[str] | None, tag: str, batch: int = 100):
        """Records for a list of IDs via the client's batch lookup (/set/ID1;ID2...)."""
        out = []
        for i in range(0, len(ids), batch):
            chunk = ids[i:i + batch]
            t = f"{tag}_{i:06d}_{len(chunk)}"
            recs = self._cached(t)
            if recs is None:
                res = getattr(self.client, resource)
                got = self._retry(lambda: res.get(chunk), f"{tag} batch {i:,}")
                got = got if isinstance(got, list) else [got]
                recs = [slim(r, only) if only else dict(r) for r in got if r]
                self._save(t, recs)
            out.extend(recs)
            print(f"\r  {tag}: {min(i + batch, len(ids)):,} / {len(ids):,}", end="", flush=True)
        print()
        return out


# Exact max_phase values ChEMBL uses for clinical-stage molecules (-1 = clinical, phase unknown).
# A single phase is a few thousand molecules at most; the cap stops a silently-ignored filter
# from paging through all ~2.4M ChEMBL compounds.
PHASES = ["4", "3", "2", "1", "0.5", "-1"]
MAX_PER_PHASE = 100_000


def fetch_molecules(f: Fetcher, max_per_phase: int = MAX_PER_PHASE) -> list[dict]:
    mols = []
    for ph in PHASES:
        try:
            recs = f.query("molecule", f"molecule_phase{ph}", {"max_phase": ph}, MOLECULE_FIELDS,
                           max_total=max_per_phase)
        except FilterIgnored as e:
            sys.exit(f"\nStopped: {e}.\nThe ChEMBL API seems to be ignoring the max_phase filter, so this "
                     "would download the whole database. Nothing large was downloaded. Please share this "
                     "message so the filter can be adjusted.")
        bad = [r for r in recs if num(r.get("max_phase")) != float(ph)]
        if bad:
            sys.exit(f"\nStopped: max_phase={ph} query returned {len(bad):,} records with other phases.")
        mols += recs
    return mols


def cache_size_mb(path: Path) -> float:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) / 1e6


def num(v):
    try:
        return float(v) if v is not None and v != "" else None
    except (TypeError, ValueError):
        return None


def to_int(v):
    f = num(v)
    return int(f) if f is not None else None


def build_tables(mols, inds, mechs, targets):
    ids = {}

    def mid(chembl_id):
        if chembl_id is None:
            return None
        return ids.setdefault(chembl_id, len(ids) + 1)

    md, syn, hier, props, structs = [], [], [], [], []
    for m in mols:
        cid = m.get("molecule_chembl_id")
        r = mid(cid)
        mp = m.get("molecule_properties") or {}
        if any(mp.get(k) is not None for k in PROPERTIES):
            props.append([r] + [mp.get(k) if k in TEXT_PROPERTIES else num(mp.get(k)) for k in PROPERTIES])
        ms = m.get("molecule_structures") or {}
        if any(ms.get(k) for k in STRUCTURES):
            structs.append([r] + [ms.get(k) for k in STRUCTURES])
        md.append([r, cid, m.get("pref_name"), m.get("molecule_type"), num(m.get("max_phase")),
                   to_int(m.get("first_approval")), m.get("oral"), m.get("parenteral"), m.get("topical"),
                   to_int(m.get("natural_product")), to_int(m.get("first_in_class")),
                   to_int(m.get("therapeutic_flag"))])
        for s in m.get("molecule_synonyms") or []:
            for name in {s.get("synonyms"), s.get("molecule_synonym")} - {None, ""}:
                syn.append([r, s.get("syn_type"), name])
        h = m.get("molecule_hierarchy") or {}
        if h.get("parent_chembl_id"):
            hier.append([r, mid(h["parent_chembl_id"]), mid(h.get("active_chembl_id"))])

    di, refs = [], []
    for k, d in enumerate(inds, 1):
        drugind = to_int(d.get("drugind_id")) or k
        di.append([drugind, mid(d.get("molecule_chembl_id")), num(d.get("max_phase_for_ind")),
                   d.get("mesh_id"), d.get("mesh_heading"), d.get("efo_id"), d.get("efo_term")])
        for j, ref in enumerate(d.get("indication_refs") or d.get("references") or []):
            refs.append([f"{drugind}:{j}", drugind, ref.get("ref_type") or ref.get("type"),
                         ref.get("ref_id") or ref.get("id"), ref.get("ref_url") or ref.get("url")])

    mech = [[to_int(x.get("mec_id")) or k, mid(x.get("molecule_chembl_id")), x.get("mechanism_of_action"),
             x.get("target_chembl_id"), x.get("action_type")] for k, x in enumerate(mechs, 1)]
    tgt = [[t.get("target_chembl_id"), t.get("target_chembl_id"), t.get("pref_name"), t.get("target_type"),
            t.get("organism")] for t in targets]

    return {
        "molecule_dictionary": pd.DataFrame(md, columns=[
            "molregno", "chembl_id", "pref_name", "molecule_type", "max_phase", "first_approval", "oral",
            "parenteral", "topical", "natural_product", "first_in_class", "therapeutic_flag"]),
        "molecule_synonyms": pd.DataFrame(syn, columns=["molregno", "syn_type", "synonyms"]),
        "molecule_hierarchy": pd.DataFrame(hier, columns=["molregno", "parent_molregno", "active_molregno"]),
        "drug_indication": pd.DataFrame(di, columns=["drugind_id", "molregno", "max_phase_for_ind", "mesh_id",
                                                     "mesh_heading", "efo_id", "efo_term"]),
        "indication_refs": pd.DataFrame(refs, columns=["indref_id", "drugind_id", "ref_type", "ref_id", "ref_url"]),
        "drug_mechanism": pd.DataFrame(mech, columns=["mec_id", "molregno", "mechanism_of_action", "tid",
                                                      "action_type"]),
        "target_dictionary": pd.DataFrame(tgt, columns=["tid", "chembl_id", "pref_name", "target_type", "organism"]),
        "compound_properties": pd.DataFrame(props, columns=["molregno"] + PROPERTIES),
        "compound_structures": pd.DataFrame(structs, columns=["molregno"] + STRUCTURES),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/trials.duckdb", type=Path)
    ap.add_argument("--cache", default="data/chembl_api_cache", type=Path)
    ap.add_argument("--base-url", default=DEFAULT_URL, help=argparse.SUPPRESS)
    ap.add_argument("--max-per-phase", type=int, default=MAX_PER_PHASE, help=argparse.SUPPRESS)
    ap.add_argument("--retries", type=int, default=6, help=argparse.SUPPRESS)
    ap.add_argument("--backoff", type=float, default=2.0, help=argparse.SUPPRESS)
    ap.add_argument("--page-size", type=int, default=1000, help=argparse.SUPPRESS)
    args = ap.parse_args()

    try:
        status = requests.get(f"{args.base_url.rstrip('/')}/status.json", timeout=60).json()
        release = status.get("chembl_db_version", "unknown_release")
    except Exception as e:
        sys.exit(f"Could not reach the ChEMBL API at {args.base_url} ({type(e).__name__}: {e})")
    print(f"ChEMBL release: {release}")
    cache = args.cache / release
    cache.mkdir(parents=True, exist_ok=True)

    f = Fetcher(lambda: make_client(args.base_url, args.retries, args.backoff, args.page_size),
                cache, args.retries, args.backoff, args.page_size)
    t0 = time.time()

    mols = fetch_molecules(f, args.max_per_phase)
    inds = f.query("drug_indication", "drug_indication")
    mechs = f.query("mechanism", "mechanism")

    # Pull in molecules referenced (parents, indication/mechanism drugs) that lack a max phase
    have = {m["molecule_chembl_id"] for m in mols}
    wanted = set()
    for m in mols:
        h = m.get("molecule_hierarchy") or {}
        wanted |= {h.get("parent_chembl_id"), h.get("active_chembl_id")}
    wanted |= {d.get("molecule_chembl_id") for d in inds} | {x.get("molecule_chembl_id") for x in mechs}
    missing = sorted(w for w in wanted - have if w)
    if missing:
        print(f"Fetching {len(missing):,} referenced molecules without a max phase")
        mols += f.by_ids("molecule", missing, MOLECULE_FIELDS, "molecule_extra")

    tids = sorted({x.get("target_chembl_id") for x in mechs} - {None})
    targets = f.by_ids("target", tids, ["target_chembl_id", "pref_name", "target_type", "organism"],
                       "target") if tids else []

    mols = list({m["molecule_chembl_id"]: m for m in mols if m.get("molecule_chembl_id")}.values())
    tables = build_tables(mols, inds, mechs, targets)
    args.db.parent.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(args.db))
    for name, df in tables.items():
        con.register("df", df)
        con.execute(f"CREATE OR REPLACE TABLE chembl_{name} AS SELECT * FROM df")
        con.unregister("df")
        print(f"  chembl_{name}: {len(df):,} rows")
    con.execute("CREATE OR REPLACE TABLE chembl_release AS SELECT ? AS release, 'api' AS source, now() AS fetched_at",
                [release])
    con.close()
    print(f"Took {time.time() - t0:,.0f}s. Cache for this release: {cache_size_mb(cache):,.1f} MB in {cache}")
    print(f"Done -> {args.db}")


if __name__ == "__main__":
    main()
