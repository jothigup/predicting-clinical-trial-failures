"""Merge ChEMBL entries that are the same drug, so each drug's trial history isn't split in two.

Used by match_drugs.py. ChEMBL sometimes has two parent molecules for one drug programme:
  - a salt/ester form kept as its own parent  (ABIRATERONE ACETATE vs ABIRATERONE)
  - the same name formatted differently       (LY-2940094 vs LY2940094)
  - a company code entry next to the named drug, which lists that code as a synonym
                                               (IMC-GP100 vs TEBENTAFUSP, AMG-888 vs PATRITUMAB)
Left split, a drug whose Phase 2 was registered under its code and Phase 3 under its name would look
like a Phase 2 failure.

Automatic merges follow the FDA "active moiety" idea (salts and esters of a drug are the same drug).
Never merged automatically: antibody-drug conjugates vs the bare antibody, radiolabelled vs
unlabelled versions, and enantiomers (esketamine vs ketamine) - these are developed as separate drugs.

Manual overrides: a CSV with columns  action, chembl_id, other_chembl_id, note
    action = merge     -> treat the two as one drug
    action = separate  -> never merge these two (removes an automatic merge between them)
"""
import re
from pathlib import Path

import pandas as pd

CONJUGATE = re.compile(
    r"\b(vedotin|emtansine|mertansine|ravtansine|soravtansine|tesirine|talirine|deruxtecan|ozogamicin|"
    r"govitecan|mafodotin|pasudotox|sudotox|aritox|monatox|duocarmazine|tiuxetan|tetraxetan|pegol|"
    r"biotin|conjugate)\b")
RADIOLABEL = re.compile(
    r"\b(\d{1,3}m?\s?(in|lu|y|i|tc|ga|cu|zr|re|f|ac|pb|sm|sr|ra|at|ho|bi)|"
    r"(in|lu|y|i|tc|ga|cu|zr|re|ac|pb|sm|sr|ra|at|ho|bi)[ -]?\d{2,3}m?)\b|"
    r"technetium|iodine i|yttrium|lutetium|indium|gallium|copper cu|zirconium|radium|actinium|fluorine f")
ENANTIOMER_PREFIX = ("es", "lev", "levo", "dex", "dextro", "ar", "(r)-", "(s)-", "(+)-", "(-)-",
                     "r-", "s-", "l-", "d-")
MAX_PARENTS_PER_KEY = 6   # names shared by more molecules than this are too generic to be evidence


def _code_like(name: str) -> bool:
    """Company/research code: one token, contains a digit, short (IMC-GP100, LY2940094, GLP-1)."""
    return bool(name) and " " not in name and any(ch.isdigit() for ch in name) and len(name) <= 15


def _squash(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", (s or "").lower())


def _code_key(s: str) -> str:
    """Squashed code with zero-padding after letters ignored: INCB-40093 == INCB040093."""
    return re.sub(r"(?<=[a-z])0+(?=\d)", "", _squash(s))


def _blocked(a: str, b: str) -> str | None:
    """Reason two names must not be merged automatically, or None."""
    if bool(CONJUGATE.search(a)) != bool(CONJUGATE.search(b)):
        return "conjugate vs unconjugated"
    if bool(RADIOLABEL.search(a)) != bool(RADIOLABEL.search(b)):
        return "radiolabelled vs unlabelled"
    for x, y in ((a, b), (b, a)):
        if any(x.replace(" ", "") == (p + y).replace(" ", "") for p in ENANTIOMER_PREFIX):
            return "enantiomer / stereo form"
    if "(+/-)" in a or "(+/-)" in b or "racem" in a or "racem" in b:
        return "racemate vs single form"
    return None


class _UnionFind:
    def __init__(self):
        self.p = {}

    def find(self, x):
        self.p.setdefault(x, x)
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def build_drug_merges(con, salt_forms_regex: str, manual_path: Path | None = None) -> dict:
    """Create tables drug_merge_map (parent_molregno -> drug_molregno), drug_merge_pairs (every pair
    considered, with decision) and chembl_drug_groups. Expects chembl_parent_raw and chembl_names_raw."""
    salt_rx = re.compile(salt_forms_regex)
    parents = con.execute("""
        SELECT DISTINCT p.parent_molregno AS id, m.chembl_id, lower(trim(coalesce(m.pref_name, ''))) AS pname,
               m.pref_name, try_cast(m.max_phase AS DOUBLE) AS max_phase,
               try_cast(m.first_approval AS INTEGER) AS first_approval
        FROM chembl_parent_raw p JOIN chembl_molecule_dictionary m ON m.molregno = p.parent_molregno
    """).df().set_index("id")
    has_ik = con.execute("SELECT count(*) FROM information_schema.tables "
                         "WHERE table_name = 'intervention_keys'").fetchone()[0]
    hits_sql = ("(SELECT name_key, count(DISTINCT intervention_id) AS n FROM intervention_keys GROUP BY 1)"
                if has_ik else "(SELECT NULL::VARCHAR AS name_key, 0 AS n WHERE FALSE)")

    # 1) pairs sharing a lookup name
    shared = con.execute(f"""
        WITH k AS (SELECT DISTINCT regexp_replace(lower(n.s), '[^a-z0-9]', '', 'g') AS name_key,
                          p.parent_molregno
                   FROM chembl_names_raw n JOIN chembl_parent_raw p USING (molregno)
                   WHERE n.s IS NOT NULL),
             kk AS (SELECT * FROM k WHERE length(name_key) >= 4 AND name_key IN
                        (SELECT name_key FROM k GROUP BY 1
                         HAVING count(*) BETWEEN 2 AND {MAX_PARENTS_PER_KEY})),
             hits AS {hits_sql}
        SELECT a.parent_molregno AS a, b.parent_molregno AS b,
               list(DISTINCT a.name_key) AS shared_keys,
               coalesce(sum(hits.n), 0) AS interventions_using_names
        FROM kk a JOIN kk b ON a.name_key = b.name_key AND a.parent_molregno < b.parent_molregno
        LEFT JOIN hits ON hits.name_key = a.name_key
        GROUP BY 1, 2
    """).df()

    # 2) salt/ester pairs by name, even without a shared synonym ("abiraterone acetate" -> "abiraterone")
    salt_cands = con.execute("""
        WITH p AS (SELECT DISTINCT p.parent_molregno AS id, lower(trim(m.pref_name)) AS pname
                   FROM chembl_parent_raw p JOIN chembl_molecule_dictionary m ON m.molregno = p.parent_molregno
                   WHERE m.pref_name IS NOT NULL AND trim(m.pref_name) <> '')
        SELECT a.id AS base, b.id AS form, a.pname AS base_name, b.pname AS form_name
        FROM p a JOIN p b ON split_part(a.pname, ' ', 1) = split_part(b.pname, ' ', 1)
                         AND a.id <> b.id AND starts_with(b.pname, a.pname || ' ')
    """).df()

    decisions = []   # (a, b, decision, rule_or_reason, shared_keys, interventions)
    uf = _UnionFind()
    for r in salt_cands.itertuples():
        suffix = r.form_name[len(r.base_name) + 1:]
        if salt_rx.fullmatch(suffix) and not _blocked(r.base_name, r.form_name):
            decisions.append((min(r.base, r.form), max(r.base, r.form), "merged", "salt/ester form", "", 0))
    for r in shared.itertuples():
        a, b = parents.loc[r.a], parents.loc[r.b]
        keys = list(r.shared_keys)
        rule, reason = None, _blocked(a.pname, b.pname)
        if not reason:
            if a.pname and _squash(a.pname) == _squash(b.pname):
                rule = "same name, different formatting"
            else:
                for code, other in ((a, b), (b, a)):
                    if (_code_like(code.pname) and not _code_like(other.pname) and other.pname
                            and _code_key(code.pname) in {_code_key(k) for k in keys}):
                        rule = f"code {code.pref_name} is a synonym of {other.pref_name}"
                        break
        decisions.append((r.a, r.b, "merged" if rule else "not merged", rule or reason or "shares a name only",
                          ", ".join(keys[:5]), int(r.interventions_using_names)))

    pairs = pd.DataFrame(decisions, columns=["a", "b", "decision", "why", "shared_names", "interventions_using_names"])
    pairs = pairs.sort_values("decision").drop_duplicates(["a", "b"], keep="first")   # 'merged' sorts first

    # 3) manual overrides
    by_chembl = {cid: i for i, cid in parents["chembl_id"].items()}
    separate = set()
    if manual_path and Path(manual_path).exists():
        man = pd.read_csv(manual_path, comment="#").fillna("")
        for r in man.itertuples():
            ia, ib = by_chembl.get(str(r.chembl_id).strip()), by_chembl.get(str(r.other_chembl_id).strip())
            if ia is None or ib is None:
                print(f"  [manual merges] unknown ChEMBL id in: {r.chembl_id}, {r.other_chembl_id} - skipped")
                continue
            a, b = min(ia, ib), max(ia, ib)
            act = str(r.action).strip().lower()
            if act == "separate":
                separate.add((a, b))
            elif act == "merge":
                pairs = pd.concat([pairs[~((pairs.a == a) & (pairs.b == b))],
                                   pd.DataFrame([(a, b, "merged", f"manual: {r.note}".strip(), "", 0)],
                                                columns=pairs.columns)])
        for a, b in separate:
            m = ((pairs.a == min(a, b)) & (pairs.b == max(a, b)))
            pairs.loc[m, ["decision", "why"]] = ["not merged", "manual: keep separate"]

    for r in pairs[pairs.decision == "merged"].itertuples():
        uf.union(r.a, r.b)
    for a, b in separate:
        if uf.find(a) == uf.find(b):
            print(f"  [manual merges] {parents.loc[a].chembl_id} and {parents.loc[b].chembl_id} are still "
                  "linked through other merges - add 'separate' rows for those links too")

    # 4) canonical entry per group: a real drug name over a code, base over salt, highest phase, shortest
    def rank(i):
        p = parents.loc[i]
        pn = p.pname or ""
        salty = bool(re.search(r" (" + salt_forms_regex + r")$", pn))
        return (_code_like(pn), salty, -(p.max_phase if pd.notna(p.max_phase) else -9), len(pn) or 99, i)

    groups = {}
    for i in parents.index:
        groups.setdefault(uf.find(i), []).append(i)
    mapping, group_rows = [], []
    for members in groups.values():
        canon = min(members, key=rank)
        for m in members:
            mapping.append((m, canon))
        if len(members) > 1:
            ps = parents.loc[members]
            group_rows.append((canon, parents.loc[canon].chembl_id, parents.loc[canon].pref_name, len(members),
                               "; ".join(ps.chembl_id), "; ".join(ps.pref_name.fillna("")),
                               ps.max_phase.max(), ps.first_approval.min()))

    con.register("map_df", pd.DataFrame(mapping, columns=["parent_molregno", "drug_molregno"]))
    con.execute("CREATE OR REPLACE TABLE drug_merge_map AS SELECT * FROM map_df")
    con.unregister("map_df")
    pairs = pairs.assign(a_chembl=pairs.a.map(parents.chembl_id), a_name=pairs.a.map(parents.pref_name),
                         b_chembl=pairs.b.map(parents.chembl_id), b_name=pairs.b.map(parents.pref_name))
    con.register("pairs_df", pairs)
    con.execute("CREATE OR REPLACE TABLE drug_merge_pairs AS SELECT * FROM pairs_df")
    con.unregister("pairs_df")
    gdf = pd.DataFrame(group_rows, columns=["drug_molregno", "drug_chembl_id", "drug_name", "n_entries",
                                            "member_chembl_ids", "member_names", "group_max_phase",
                                            "group_first_approval"])
    gdf["group_max_phase"] = pd.to_numeric(gdf["group_max_phase"], errors="coerce").astype("float64")
    gdf["group_first_approval"] = pd.to_numeric(gdf["group_first_approval"], errors="coerce").astype("float64")
    con.register("g_df", gdf)
    con.execute("CREATE OR REPLACE TABLE chembl_drug_groups AS SELECT * FROM g_df")
    con.unregister("g_df")
    n_merged = int((pairs.decision == "merged").sum())
    return {"groups": len(group_rows), "entries_merged": int(gdf.n_entries.sum()) if len(gdf) else 0,
            "pairs_merged": n_merged,
            "by_rule": pairs[pairs.decision == "merged"].why.str.replace(r"^code .*", "code is a synonym of a named drug",
                                                                       regex=True)
                       .str.replace(r"^manual.*", "manual", regex=True).value_counts().to_dict()}
