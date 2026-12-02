#!/usr/bin/env python3
"""Collect regulator approvals and link them to the drugs in your database.

Run after match_drugs.py, then run build_labels.py (which picks these approvals up automatically):

    # download what can be downloaded automatically (FDA Drugs@FDA, FDA Purple Book, EMA):
    python build_approvals.py --db data/trials.duckdb --download

    # and/or give files you downloaded yourself (any combination):
    python build_approvals.py --db data/trials.duckdb \
        --drugsatfda drugsatfda.zip --purplebook purplebook-...-data-download.csv \
        --ema medicines-output-medicines-report_en.xlsx --health-canada nocfiles.zip

Sources (regulator recorded per approval):
  FDA      Drugs@FDA zip       original NDA / BLA / ANDA approvals with dates
  FDA      Purple Book CSV     all FDA-licensed biologics (incl. vaccines, cell & gene therapies),
                               biosimilars flagged
  EMA      medicines xlsx      EU centrally authorised medicines; also refusals and withdrawn applications
  Health Canada  NOC zip       Notices of Compliance since 1994 (manual download: search "NOC data extract")
  PMDA     KEGG br08328 page   Japanese new drug approval dates, from KEGG's "New Drug Approvals in the USA,
                               Europe and Japan" (https://www.kegg.jp/kegg/drug/br08328.html; free for
                               academic use, see KEGG's licence). --download tries it; or save the page as HTML
  manual   approvals_manual.csv  hand-entered approvals for other regulators (China, Korea, Russia, ...)
  ChEMBL   already loaded      approval year (used for comparison)
Japan's PMDA publishes its list only as PDF and is not included yet.

Each approval is linked to a drug through its active-ingredient name, using the same name matching as
match_drugs.py (salts map to the parent drug; biosimilar suffixes like "-anns" are removed).

Writes tables drug_approval_events and drug_approvals, and to --out:
  drug_approvals.csv       one row per drug: first approval per regulator, regulators, agreement with ChEMBL
  approvals_unmatched.csv  approved ingredient names that matched no drug (most frequent first)
  approvals_summary.txt
"""
import argparse
import csv
import io
import re
import sys
import zipfile
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from match_drugs import candidate_keys  # noqa: E402

APPROVALS_VERSION = "v4"
EVENT_COLS = ["regulator", "source", "event", "approval_date", "product_name", "ingredient",
              "application_id", "kind", "is_combination", "current_status", "conditional"]
MARKETED, OFF_MARKET = "marketed", "withdrawn or discontinued"
CAUSE_SAFETY = "safety or effectiveness (US withdrawn list)"
CAUSE_AA = "accelerated approval withdrawn (confirmatory trial)"
FDA_AA_URLS = {   # FDA accelerated-approval status pages (status, url)
    "ongoing": "https://www.fda.gov/drugs/resources-information-approved-drugs/ongoing-cancer-accelerated-approvals",
    "verified": "https://www.fda.gov/drugs/resources-information-approved-drugs/verified-clinical-benefit-cancer-accelerated-approvals",
    "withdrawn": "https://www.fda.gov/drugs/resources-information-approved-drugs/withdrawn-cancer-accelerated-approvals",
    "other": "https://www.fda.gov/drugs/resources-information-approved-drugs/other-cancer-accelerated-approvals",
    "withdrawn-noncancer": "https://www.fda.gov/drugs/accelerated-approval-program/withdrawn-non-malignant-hematological-neurological-and-other-disorder-indications-accelerated",
}
WITHDRAWN_LIST_URLS = [
    "https://www.ecfr.gov/api/renderer/v1/content/enhanced/current/title-21?part=216&section=216.24",
    "https://www.ecfr.gov/current/title-21/chapter-I/subchapter-C/part-216/subpart-B/section-216.24",
]
BROWSER_UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
              "(KHTML, like Gecko) Chrome/124.0 Safari/537.36")


# ------------------------------------------------------------------ helpers
def _norm(s):
    return re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip()


def pick(columns, *patterns, required=True, what=""):
    """Find a column whose normalised name matches any of the regex patterns (in order of preference)."""
    norm = {c: _norm(c) for c in columns}
    for p in patterns:
        for c, n in norm.items():
            if re.search(p, n):
                return c
    if required:
        raise SystemExit(f"Could not find the {what or patterns[0]} column. Columns are:\n  "
                         + "\n  ".join(map(str, columns)) + "\nPlease send this message so the parser can be updated.")
    return None


def to_date(s):
    return pd.to_datetime(s, errors="coerce", format="mixed")


def events_frame(rows):
    rows = [tuple(r) + (None,) * (len(EVENT_COLS) - len(r)) for r in rows]
    df = pd.DataFrame(rows, columns=EVENT_COLS)
    df["approval_date"] = to_date(df["approval_date"])
    # explicit types: a column that is empty for every record must not be guessed as a number
    df["is_combination"] = df["is_combination"].astype("boolean")
    df["conditional"] = df["conditional"].astype("boolean")
    df["current_status"] = df["current_status"].astype("string")
    return df


# ------------------------------------------------------------------ parsers
def parse_drugsatfda(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as zf:
        names = {Path(n).name.lower(): n for n in zf.namelist()}

        def read(name):
            if name.lower() not in names:
                raise SystemExit(f"{path} has no {name} - is this the Drugs@FDA data zip?")
            raw = zf.read(names[name.lower()]).decode("latin-1")
            return pd.read_csv(io.StringIO(raw), sep="\t", dtype=str, quoting=csv.QUOTE_NONE,
                               on_bad_lines="skip").rename(columns=str.strip)
        apps, prods, subs = read("Applications.txt"), read("Products.txt"), read("Submissions.txt")
        mstat = read("MarketingStatus.txt") if "marketingstatus.txt" in names else None
        mlook = read("MarketingStatus_Lookup.txt") if "marketingstatus_lookup.txt" in names else None
    orig = subs[(subs["SubmissionType"].str.strip() == "ORIG") & (subs["SubmissionStatus"].str.strip() == "AP")]
    orig = orig.groupby("ApplNo", as_index=False)["SubmissionStatusDate"].min()
    # Marketing status per product: 1 Prescription, 2 Over-the-counter, 3 Discontinued, 4 None (tentative)
    status_of = {}
    if mstat is not None:
        desc = ({str(k).strip(): str(v).lower() for k, v in
                 zip(mlook["MarketingStatusID"], mlook["MarketingStatusDescription"])} if mlook is not None
                else {"1": "prescription", "2": "over-the-counter", "3": "discontinued", "4": "none (tentative approval)"})
        mstat["desc"] = mstat["MarketingStatusID"].str.strip().map(desc)
        for (appl, ingr), g in (mstat.merge(prods[["ApplNo", "ProductNo", "ActiveIngredient"]],
                                            on=["ApplNo", "ProductNo"]).groupby(["ApplNo", "ActiveIngredient"])):
            d = set(g["desc"].dropna())
            status_of[(appl, ingr)] = (MARKETED if d & {"prescription", "over-the-counter"}
                                       else OFF_MARKET if "discontinued" in d else None)
    df = (prods[["ApplNo", "DrugName", "ActiveIngredient"]].drop_duplicates()
          .merge(apps[["ApplNo", "ApplType"]], on="ApplNo").merge(orig, on="ApplNo"))
    rows = []
    for r in df.itertuples():
        kind = {"NDA": "NDA", "BLA": "BLA", "ANDA": "generic (ANDA)"}.get(str(r.ApplType).strip(), str(r.ApplType))
        ingr = str(r.ActiveIngredient or "")
        rows.append(("FDA", "Drugs@FDA", "approved", r.SubmissionStatusDate, r.DrugName, ingr,
                     f"{str(r.ApplType).strip()} {r.ApplNo}", kind, ";" in ingr,
                     status_of.get((r.ApplNo, r.ActiveIngredient)), None))
    return events_frame(rows)


def parse_purplebook(path: Path) -> pd.DataFrame:
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    lines = list(csv.reader(io.StringIO(text)))
    # The file has a "changes this month" section, then the full product list; use the LAST header row.
    header_idx = [i for i, row in enumerate(lines)
                  if any(re.search(r"proper name", _norm(c)) for c in row)]
    if not header_idx:
        raise SystemExit(f"No header row with 'Proper Name' found in {path}. First lines:\n"
                         + "\n".join(",".join(r) for r in lines[:5]))
    h = header_idx[-1]
    body = [r for r in lines[h + 1:] if any(c.strip() for c in r)]
    df = pd.DataFrame([r + [""] * (len(lines[h]) - len(r)) for r in body], columns=lines[h])
    proper = pick(df.columns, r"^proper name", what="Proper Name")
    brand = pick(df.columns, r"proprietary name", required=False)
    when = pick(df.columns, r"approval date", r"licensure date", r"date of (approval|licensure)", r"\bdate\b",
                what="approval date")
    appl = pick(df.columns, r"bla number", r"application number", r"\bbla\b", required=False)
    btype = pick(df.columns, r"bla type", r"351", required=False)
    mkt = pick(df.columns, r"marketing status", required=False)
    lic = pick(df.columns, r"licensure", r"license status", required=False)
    rows = []
    for r in df.to_dict("records"):
        t = str(r.get(btype, "")) if btype else ""
        kind = "biosimilar (351(k))" if "351(k)" in t or "k" == t.strip().lower() else "biologic (351(a))"
        m = (str(r.get(mkt) or "") + " " + str(r.get(lic) or "")).lower()
        mkt_status = (OFF_MARKET if re.search(r"disc|revok|withdr", m)
                      else MARKETED if re.search(r"rx|otc|licensed|market", m) else None)
        rows.append(("FDA", "Purple Book", "approved", r[when], r.get(brand) if brand else None, r[proper],
                     f"BLA {r[appl]}" if appl else None, kind, False, mkt_status, None))
    return events_frame(rows)


def parse_ema(path: Path) -> pd.DataFrame:
    raw = pd.read_excel(path, header=None, dtype=str)
    hdr = next((i for i in range(min(len(raw), 40))
                if any(re.search(r"(medicine name|name of medicine|active substance)", _norm(v))
                       for v in raw.iloc[i].dropna())), None)
    if hdr is None:
        raise SystemExit(f"Could not find the header row in {path}. First rows:\n{raw.head(12).to_string()}")
    df = raw.iloc[hdr + 1:].copy()
    df.columns = [str(c).strip() for c in raw.iloc[hdr]]
    df = df.dropna(how="all")
    cat = pick(df.columns, r"^category", required=False)
    if cat:
        df = df[df[cat].fillna("").str.lower().str.contains("human")]
    name = pick(df.columns, r"medicine name", r"name of medicine", r"^name", what="medicine name")
    inn = pick(df.columns, r"inn", r"common name", required=False)
    subst = pick(df.columns, r"active substance", required=False)
    if not inn and not subst:
        raise SystemExit(f"No INN / active substance column in {path}: {list(df.columns)}")
    status = pick(df.columns, r"medicine status", r"authorisation status", r"^status", what="status")
    when = pick(df.columns, r"marketing authorisation date", r"european commission decision date",
                r"authorisation date", r"decision date", required=False)
    generic = pick(df.columns, r"^generic", required=False)
    biosim = pick(df.columns, r"^biosimilar", required=False)
    cond = pick(df.columns, r"conditional", required=False)
    yes = lambda v: str(v).strip().lower() in ("yes", "true", "1", "y")
    rows = []
    for r in df.to_dict("records"):
        st = str(r.get(status) or "").lower()
        d = r.get(when) if when else None
        has_date = d is not None and str(d).strip() not in ("", "nan", "NaT")
        if "refus" in st or "not authori" in st:
            event = "refused"
        elif has_date:
            event = "approved"          # includes later withdrawn / suspended / lapsed authorisations
        elif "withdraw" in st:
            event = "application withdrawn"
        else:
            event = "approved" if "authori" in st else "other"
        kind = ("biosimilar" if biosim and str(r.get(biosim)).strip().lower() in ("yes", "true", "1")
                else "generic" if generic and str(r.get(generic)).strip().lower() in ("yes", "true", "1")
                else "centralised authorisation")
        ingr = str(r.get(inn) or r.get(subst) or "")
        if subst and inn and str(r.get(subst) or "").strip() and _norm(r.get(subst)) != _norm(r.get(inn)):
            ingr = f"{r.get(inn)} ({r.get(subst)})"      # parentheses: both forms become match candidates
        mkt_status = (MARKETED if st.strip() == "authorised"
                      else OFF_MARKET if re.search(r"withdrawn|suspend|expire|lapse|revok|not renewed", st) else None)
        rows.append(("EMA", "EMA medicines", event, d if event == "approved" else None, r.get(name), ingr,
                     None, kind, bool(re.search(r"[,/;+]| and ", str(r.get(inn) or r.get(subst) or ""))),
                     mkt_status if event == "approved" else None, yes(r.get(cond)) if cond else None))
    return events_frame(rows)


def parse_health_canada(path: Path) -> pd.DataFrame:
    main_cols = ["NOC_NUMBER", "NOC_DATE", "NOC_MANUFACTURER_NAME", "NOC_STATUS_WITH_CONDITIONS",
                 "NOC_ENG_SUBMISSION_TYPE", "NOC_FR_SUBMISSION_TYPE", "NOC_IS_SUPPLEMENT",
                 "NOC_ENG_SUBMISSION_CLASS", "NOC_FR_SUBMISSION_CLASS", "NOC_ENG_PRODUCT_TYPE",
                 "NOC_FR_PRODUCT_TYPE", "NOC_CRP_PRODUCT_NAME", "NOC_CRP_COMPANY_NAME", "NOC_CRP_COUNTRY_ENG_NAME",
                 "NOC_CRP_COUNTRY_FR_NAME", "NOC_ACTIVE_STATUS", "NOC_ENG_REASON_SUPPLEMENT",
                 "NOC_FR_REASON_SUPPLEMENT", "NOC_ENG_THERAPEUTIC_CLASS", "NOC_FR_THERAPEUTIC_CLASS",
                 "NOC_ENG_REASON_SUBMISSION", "NOC_FR_REASON_SUBMISSION"]
    ingr_cols = ["NOC_NUMBER", "NOC_PI_DIN_PRODUCT_ID", "NOC_PI_MEDIC_INGR_ENG_NAME", "NOC_PI_MEDIC_INGR_FR_NAME",
                 "NOC_PI_STRENGTH", "NOC_PI_UNIT", "NOC_PI_BASIC_UNIT"]
    brand_cols = ["NOC_NUMBER", "NOC_BR_BRAND_ID", "NOC_BR_BRANDNAME"]

    def read(zf, names, fname, cols):
        key = next((n for n in names if Path(n).name.lower() == fname), None)
        if key is None:
            raise SystemExit(f"{path} has no {fname} - is this the Health Canada NOC data extract?")
        raw = zf.read(key).decode("latin-1")
        df = pd.read_csv(io.StringIO(raw), header=None, dtype=str, quotechar='"', on_bad_lines="skip")
        if str(df.iloc[0, 0]).strip().upper() == "NOC_NUMBER":       # file has its own header
            df.columns = [str(c).strip().upper() for c in df.iloc[0]]
            return df.iloc[1:]
        df = df.iloc[:, :len(cols)]
        df.columns = cols[:df.shape[1]]
        return df

    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        m = read(zf, names, "noc_main.txt", main_cols)
        ing = read(zf, names, "noc_ingredient.txt", ingr_cols)
        try:
            br = read(zf, names, "noc_brand.txt", brand_cols)
        except SystemExit:
            br = pd.DataFrame(columns=brand_cols)
    m = m[~m["NOC_ENG_PRODUCT_TYPE"].fillna("").str.lower().str.contains("veterin")]
    supp = m["NOC_IS_SUPPLEMENT"].fillna("").str.strip().str.upper()
    m = m[~supp.isin(["Y", "YES", "TRUE", "1"])]                      # original submissions only
    n_ingr = ing.groupby(["NOC_NUMBER", "NOC_PI_DIN_PRODUCT_ID"])["NOC_PI_MEDIC_INGR_ENG_NAME"].transform("nunique")
    ing = ing.assign(combo=n_ingr > 1)
    brand = br.groupby("NOC_NUMBER")["NOC_BR_BRANDNAME"].first()
    df = ing.merge(m[["NOC_NUMBER", "NOC_DATE", "NOC_ENG_SUBMISSION_CLASS", "NOC_STATUS_WITH_CONDITIONS"]],
                   on="NOC_NUMBER")
    rows = []
    for r in df.drop_duplicates(["NOC_NUMBER", "NOC_PI_MEDIC_INGR_ENG_NAME"]).itertuples():
        kind = str(r.NOC_ENG_SUBMISSION_CLASS or "").strip() or "NOC"
        with_cond = str(r.NOC_STATUS_WITH_CONDITIONS or "").strip().upper() in ("Y", "YES")
        if with_cond:
            kind += " (with conditions)"
        rows.append(("Health Canada", "NOC database", "approved", r.NOC_DATE, brand.get(r.NOC_NUMBER),
                     r.NOC_PI_MEDIC_INGR_ENG_NAME, f"NOC {r.NOC_NUMBER}", kind, bool(r.combo), None, with_cond))
    return events_frame(rows)


def parse_fda_aa_page(path: Path, status_hint: str | None = None) -> pd.DataFrame:
    """One FDA accelerated-approval status page (ongoing / verified / withdrawn / other) -> AA records."""
    html = Path(path).read_text(encoding="utf-8", errors="replace")
    status = status_hint or next((k for k in ("withdrawn", "verified", "ongoing", "other")
                                  if k in Path(path).name.lower() or k in html[:5000].lower()), "unknown")
    status = status.split("-")[0]
    try:
        tables = pd.read_html(io.StringIO(html))
    except ValueError:
        return pd.DataFrame(columns=["ingredient", "product_name", "aa_date", "aa_status", "status_date"])
    rows = []
    for t in tables:
        t.columns = [" ".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in t.columns]
        dn = pick(t.columns, r"drug name", required=False)
        if not dn:
            continue
        aad = pick(t.columns, r"accelerated approval date", r"aa date", required=False)
        sd = pick(t.columns, r"withdrawal date", r"full approval", r"traditional approval", r"conversion",
                  r"verif", required=False)
        cur = pick(t.columns, r"current status", required=False)
        for r in t.to_dict("records"):
            name = str(r[dn])
            m = re.match(r"^(.*?)\s*\((.+)\)\s*$", name)
            generic, brand = (m.group(2), m.group(1)) if m else (name, None)
            st = status
            if cur and isinstance(r.get(cur), str):
                c = r[cur].lower()
                st = "withdrawn" if "withdraw" in c else "verified" if ("verif" in c or "convert" in c) else "ongoing"
            rows.append((generic, brand, r.get(aad) if aad else None, st, r.get(sd) if sd else None))
    df = pd.DataFrame(rows, columns=["ingredient", "product_name", "aa_date", "aa_status", "status_date"])
    df["aa_date"], df["status_date"] = to_date(df["aa_date"]), to_date(df["status_date"])
    return df


def parse_withdrawn_list(path: Path) -> list[str]:
    """21 CFR 216.24 - drug products withdrawn or removed from the market for safety or effectiveness."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    text = re.sub(r"<[^>]+>", "\n", text).replace("&nbsp;", " ")
    names = re.findall(r"([A-Z][^:\n<>]{1,120}?):\s*(?:All|Any)\b[^.\n]*?(?:product|drug)", text)
    names = [n.strip() for n in names if not re.search(r"^(Sec|§|Authority|Source)", n.strip())]
    if len(names) < 10:
        raise SystemExit(f"Found only {len(names)} entries in {path} - is this the 21 CFR 216.24 list?")
    return sorted(set(names))


# ------------------------------------------------------------------ downloads
KEGG_URL = "https://www.kegg.jp/kegg/drug/br08328.html"
# Japanese (JAN) salt / hydrate words to strip so "Imeglimin hydrochloride" or "X mesilate hydrate" match
JAN_SALT_WORDS = {"hydrate", "hydrochloride", "dihydrochloride", "mesilate", "mesylate", "besilate", "tosilate",
                  "tosylate", "maleate", "fumarate", "tartrate", "citrate", "sulfate", "acetate", "phosphate",
                  "sodium", "potassium", "calcium", "magnesium", "hydrobromide", "succinate", "lactate",
                  "anhydrous", "monohydrate", "sesquihydrate", "hemihydrate", "trihydrate", "dihydrate"}
DATE_RX = re.compile(r"^(\d{4})/(\d{1,2})/(\d{1,2})$")


def jan_base(name: str) -> str:
    words = name.split()
    while len(words) > 1 and words[-1].lower() in JAN_SALT_WORDS:
        words = words[:-1]
    return " ".join(words)


def parse_kegg(path: Path) -> pd.DataFrame:
    """KEGG 'New Drug Approvals in the USA, Europe and Japan' (br08328) saved as HTML -> PMDA approvals.

    Each table row: FDA date, EMA date, PMDA date, KEGG ID (Dnnnnn), ATC, active ingredient, brand names.
    Only the PMDA date is used (FDA and EMA come from their own, fuller sources)."""
    from lxml import html as lh
    doc = lh.fromstring(Path(path).read_bytes())
    rows, unaligned, bad_date = [], 0, 0
    for tr in doc.iter("tr"):
        cells = [" ".join(td.text_content().split()) for td in tr.findall("td")]
        idx = next((i for i, c in enumerate(cells) if re.fullmatch(r"\[?D\d{5}\]?", c)), None)
        if idx is None:
            continue
        if idx != 3:                 # date columns not where expected: can't tell which date is Japan's
            unaligned += 1
            continue
        pmda = cells[2]
        if not pmda:
            continue
        m = DATE_RX.match(pmda)
        try:
            d = date(int(m.group(1)), int(m.group(2)), int(m.group(3))) if m else None
        except ValueError:
            d = None
        if d is None or d.year < 1950:
            bad_date += 1            # KEGG has a few typos ("202/3/20")
            continue
        rest = cells[idx + 1:]
        if rest and (rest[0] == "" or re.fullmatch(r"[\[(]?[A-Z]\d{2}[A-Z]{0,2}\d{0,2}[\])]?", rest[0])):
            rest = rest[1:]          # ATC code (or empty ATC cell)
        name = rest[0] if rest else ""
        if not name:
            continue
        base = jan_base(name)
        ingredient = name if base == name else f"{name}; {base}"
        brand_jp = rest[3] if len(rest) > 3 and rest[3] else None
        rows.append(("PMDA", "KEGG br08328", "approved", d, brand_jp, ingredient, cells[idx].strip("[]"),
                     "new drug (KEGG)", " and " in name.lower(), None, None))
    if unaligned:
        print(f"  KEGG: {unaligned} rows skipped - their date columns weren't in the expected place")
    if bad_date:
        print(f"  KEGG: {bad_date} rows skipped - unreadable PMDA date")
    if not rows:
        sys.exit(f"{path}: no PMDA approvals found - is this the saved KEGG br08328 page ({KEGG_URL})?")
    return events_frame(rows)


def download_sources(dest: Path) -> dict:
    import requests
    dest.mkdir(parents=True, exist_ok=True)
    got = {}
    sess = requests.Session()
    sess.headers["User-Agent"] = BROWSER_UA

    def fetch(label, urls, fname):
        target = dest / fname
        if target.exists() and target.stat().st_size > 0:
            print(f"  {label}: already downloaded ({target})")
            return target
        for url in urls:
            try:
                r = sess.get(url, timeout=180)
                if r.status_code == 200 and len(r.content) > 1000:
                    target.write_bytes(r.content)
                    print(f"  {label}: downloaded {len(r.content) / 1e6:.1f} MB from {url}")
                    return target
            except Exception as e:  # noqa: BLE001
                print(f"  {label}: {type(e).__name__} for {url}")
        print(f"  {label}: could not download automatically - download it yourself and pass it with the "
              f"matching option (see --help)")
        return None

    got["drugsatfda"] = fetch("FDA Drugs@FDA", ["https://www.fda.gov/media/89850/download"], "drugsatfda.zip")
    this_month = pd.Timestamp(date.today()).to_period("M")
    months = [(this_month - k).to_timestamp() for k in range(6)]        # this month and the 5 before
    pb_urls = [f"https://www.accessdata.fda.gov/drugsatfda_docs/PurpleBook/{m.year}/"
               f"purplebook-search-{m.strftime('%B')}-data-download.csv" for m in months]
    got["purplebook"] = fetch("FDA Purple Book", pb_urls, "purplebook.csv")
    got["ema"] = fetch("EMA medicines",
                       ["https://www.ema.europa.eu/en/documents/report/medicines-output-medicines-report_en.xlsx"],
                       "ema_medicines.xlsx")
    got["kegg"] = fetch("KEGG new drug approvals (PMDA dates)", [KEGG_URL], "kegg_br08328.html")
    got["fda_aa"] = [p for k, u in FDA_AA_URLS.items() if (p := fetch(f"FDA accelerated approvals ({k})", [u],
                                                                      f"fda_aa_{k}.html"))]
    got["withdrawn_list"] = fetch("US withdrawn-for-safety/effectiveness list", WITHDRAWN_LIST_URLS,
                                  "cfr_216_24.html")
    return got


# ------------------------------------------------------------------ linking + summaries
BIOSIMILAR_SUFFIX = re.compile(r"-[a-z]{4}$", re.I)


def parse_manual(path: Path) -> pd.DataFrame:
    """Hand-entered approvals for regulators we don't load (Japan, China, Korea, ...).

    Columns: drug_name (name or ChEMBL ID), regulator, approval_date (YYYY-MM-DD; YYYY-MM or YYYY also
    accepted, read as the first day), source, note; optional event (approved / refused, default approved).
    Rows starting with # in drug_name are ignored."""
    m = pd.read_csv(path, dtype=str, comment=None).fillna("")
    m.columns = [c.strip().lower() for c in m.columns]
    missing = {"drug_name", "regulator", "approval_date"} - set(m.columns)
    if missing:
        sys.exit(f"{path} is missing column(s): {', '.join(sorted(missing))}")
    m = m[(m.drug_name.str.strip() != "") & ~m.drug_name.str.strip().str.startswith("#")]
    rows = []
    for _, r in m.iterrows():
        event = (r.get("event") or "approved").strip().lower() or "approved"
        d = r.approval_date.strip()
        d = d + "-01-01" if re.fullmatch(r"\d{4}", d) else d + "-01" if re.fullmatch(r"\d{4}-\d{2}", d) else d
        if event == "approved" and not re.fullmatch(r"\d{4}-\d{2}-\d{2}", d):
            sys.exit(f"{path}: approval_date for {r.drug_name} must be YYYY-MM-DD, YYYY-MM or YYYY (got {r.approval_date!r})")
        rows.append((f"{r.regulator.strip()} (manual)", f"manual: {r.get('source', '').strip()}", event,
                     d if event == "approved" else None, r.drug_name.strip(), r.drug_name.strip(),
                     None, "manual", None, MARKETED if event == "approved" else None, None))
    return events_frame(rows)


def link_to_drugs(con, events: pd.DataFrame) -> pd.DataFrame:
    names = events["ingredient"].fillna("").drop_duplicates()
    rows = []
    for n in names:
        cleaned = BIOSIMILAR_SUFFIX.sub("", n.strip())
        parts = [p for p in re.split(r"\s*;\s*", cleaned) if p] or [cleaned]
        for p in parts:
            for k in candidate_keys(p) | candidate_keys(BIOSIMILAR_SUFFIX.sub("", p)):
                rows.append((n, k))
    keys = pd.DataFrame(rows, columns=["ingredient", "name_key"]).drop_duplicates()
    con.register("ak", keys)
    links = con.execute("""
        SELECT DISTINCT ak.ingredient, k.parent_molregno AS drug_molregno
        FROM ak JOIN chembl_name_keys k USING (name_key)
    """).df()
    con.unregister("ak")
    return events.merge(links, on="ingredient", how="left")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", default="data/trials.duckdb", type=Path)
    ap.add_argument("--out", default="output/approvals", type=Path)
    ap.add_argument("--download", action="store_true", help="download FDA and EMA files automatically")
    ap.add_argument("--download-dir", type=Path, default=Path("data/approvals") / date.today().isoformat())
    ap.add_argument("--drugsatfda", type=Path, help="Drugs@FDA data zip (drugsatfda.zip)")
    ap.add_argument("--purplebook", type=Path, help="Purple Book monthly data-download CSV")
    ap.add_argument("--ema", type=Path, help="EMA medicines-output-medicines-report_en.xlsx")
    ap.add_argument("--health-canada", type=Path, help="Health Canada NOC data extract zip")
    ap.add_argument("--kegg", type=Path, help="KEGG br08328 page saved as HTML (Japan / PMDA approval dates)")
    ap.add_argument("--manual", type=Path, default=Path("approvals_manual.csv"),
                    help="hand-entered approvals for other regulators (default approvals_manual.csv, used if present)")
    ap.add_argument("--fda-accelerated", type=Path, nargs="+",
                    help="saved FDA accelerated-approval pages (ongoing / verified / withdrawn / other .html)")
    ap.add_argument("--withdrawn-list", type=Path,
                    help="saved 21 CFR 216.24 page (US list of drugs withdrawn for safety or effectiveness)")
    args = ap.parse_args()

    print(f"build_approvals.py {APPROVALS_VERSION}")
    files = {"drugsatfda": args.drugsatfda, "purplebook": args.purplebook, "ema": args.ema,
             "health_canada": args.health_canada, "kegg": args.kegg}
    aa_files, withdrawn_file = list(args.fda_accelerated or []), args.withdrawn_list
    if args.download:
        print(f"Downloading to {args.download_dir}")
        got = download_sources(args.download_dir)
        aa_files = aa_files or got.pop("fda_aa", [])
        withdrawn_file = withdrawn_file or got.pop("withdrawn_list", None)
        for k, v in got.items():
            files[k] = files[k] or v
    parsers = {"drugsatfda": parse_drugsatfda, "purplebook": parse_purplebook, "ema": parse_ema,
               "health_canada": parse_health_canada, "kegg": parse_kegg}
    frames, used = [], []
    for k, p in files.items():
        if p is None:
            continue
        if not Path(p).exists():
            sys.exit(f"Not found: {p}")
        df = parsers[k](Path(p))
        print(f"  {k}: {len(df):,} approval records from {p}")
        frames.append(df)
        used.append(f"{k}: {p}")
    if not frames:
        sys.exit("No approval sources given. Use --download and/or the file options (see --help).")
    if args.manual and Path(args.manual).exists():
        man = parse_manual(Path(args.manual))
        print(f"  manual: {len(man):,} hand-entered records from {args.manual}")
        frames.append(man)
        used.append(f"manual: {args.manual}")
    events = pd.concat(frames, ignore_index=True)

    con = duckdb.connect(str(args.db))
    if not con.execute("SELECT count(*) FROM information_schema.tables WHERE table_name = 'chembl_name_keys'"
                       ).fetchall()[0][0]:
        sys.exit("Table chembl_name_keys not found - run match_drugs.py first.")
    linked = link_to_drugs(con, events)
    man_unlinked = linked[(linked.kind == "manual") & linked.drug_molregno.isna()].ingredient.unique()
    for n in man_unlinked:
        print(f"  WARNING: manual approval for {n!r} matched no drug - check the spelling or use its ChEMBL ID")

    # FDA accelerated approvals (per indication) and the US withdrawn-for-safety/effectiveness list
    aa = pd.concat([parse_fda_aa_page(Path(f)) for f in aa_files], ignore_index=True) if aa_files else None
    if aa is not None:
        print(f"  FDA accelerated approvals: {len(aa):,} indication records from {len(aa_files)} page(s)")
        used.append(f"fda_accelerated: {', '.join(map(str, aa_files))}")
        aa = link_to_drugs(con, aa)
    withdrawn_names = parse_withdrawn_list(Path(withdrawn_file)) if withdrawn_file else None
    if withdrawn_names is not None:
        print(f"  US withdrawn list: {len(withdrawn_names):,} entries")
        used.append(f"withdrawn_list: {withdrawn_file}")
        wl = link_to_drugs(con, pd.DataFrame({"ingredient": withdrawn_names}))

    con.register("ev", linked)
    con.execute("""
        CREATE OR REPLACE TABLE approval_events_raw AS SELECT * FROM ev;
        CREATE OR REPLACE TABLE drug_approval_events AS
        SELECT DISTINCT drug_molregno::BIGINT AS drug_molregno, regulator, source, event,
               approval_date::DATE AS approval_date, product_name, ingredient, application_id, kind,
               is_combination::BOOLEAN AS is_combination, current_status::VARCHAR AS current_status,
               conditional::BOOLEAN AS conditional
        FROM ev WHERE drug_molregno IS NOT NULL;
    """)
    con.unregister("ev")
    empty_aa = pd.DataFrame({"drug_molregno": pd.Series(dtype="Int64"), "aa_status": pd.Series(dtype=str),
                             "aa_date": pd.Series(dtype="datetime64[ns]"),
                             "status_date": pd.Series(dtype="datetime64[ns]"),
                             "ingredient": pd.Series(dtype=str), "product_name": pd.Series(dtype=str)})
    aa_t = aa[aa.drug_molregno.notna()] if aa is not None else empty_aa
    con.register("aa_df", aa_t[["drug_molregno", "aa_status", "aa_date", "status_date", "ingredient", "product_name"]])
    con.execute("CREATE OR REPLACE TABLE drug_fda_accelerated AS SELECT DISTINCT drug_molregno::BIGINT AS drug_molregno,"
                " aa_status, aa_date::DATE AS aa_date, status_date::DATE AS status_date, ingredient, product_name"
                " FROM aa_df")
    con.unregister("aa_df")
    wl_ids = (pd.DataFrame({"drug_molregno": wl.drug_molregno.dropna().astype("int64").unique()})
              if withdrawn_names is not None else pd.DataFrame({"drug_molregno": pd.Series(dtype="int64")}))
    con.register("wl_df", wl_ids)
    con.execute("CREATE OR REPLACE TABLE drug_us_withdrawn_list AS SELECT DISTINCT drug_molregno FROM wl_df")
    con.unregister("wl_df")
    con.execute("""
        CREATE OR REPLACE TABLE drug_approvals AS
        WITH a AS (SELECT * FROM drug_approval_events WHERE event = 'approved' AND approval_date IS NOT NULL),
        firsts AS (
            SELECT drug_molregno,
                   min(approval_date) AS first_approval_date,
                   min(approval_date) FILTER (WHERE NOT is_combination) AS first_single_agent_approval_date,
                   min(approval_date) FILTER (WHERE regulator = 'FDA') AS fda_first_approval,
                   min(approval_date) FILTER (WHERE regulator = 'EMA') AS ema_first_approval,
                   min(approval_date) FILTER (WHERE regulator = 'Health Canada') AS health_canada_first_approval,
                   string_agg(DISTINCT regulator, '; ' ORDER BY regulator) AS regulators,
                   count(DISTINCT regulator) AS n_regulators,
                   arg_min(regulator, approval_date) AS first_regulator,
                   arg_min(kind, approval_date) AS first_approval_kind
            FROM a GROUP BY 1),
        refused AS (SELECT drug_molregno, string_agg(DISTINCT regulator, '; ') AS refused_by
                    FROM drug_approval_events WHERE event = 'refused' GROUP BY 1),
        -- marketing status per regulator: marketed if any product is, off-market if all known ones are
        reg_status AS (
            SELECT drug_molregno, regulator,
                   CASE WHEN bool_or(current_status = 'marketed') THEN 'marketed'
                        WHEN bool_or(current_status = 'withdrawn or discontinued') THEN 'withdrawn or discontinued'
                   END AS status
            FROM a GROUP BY 1, 2),
        status AS (
            SELECT drug_molregno,
                   max(status) FILTER (WHERE regulator = 'FDA') AS fda_status,
                   max(status) FILTER (WHERE regulator = 'EMA') AS ema_status,
                   CASE WHEN bool_or(status = 'marketed') THEN 'marketed'
                        WHEN bool_or(status = 'withdrawn or discontinued') THEN 'withdrawn or discontinued'
                        ELSE 'unknown' END AS current_status
            FROM reg_status GROUP BY 1),
        -- was each regulator's FIRST approval conditional / accelerated?
        first_rows AS (
            SELECT drug_molregno, regulator, approval_date, conditional,
                   row_number() OVER (PARTITION BY drug_molregno, regulator ORDER BY approval_date) AS rn
            FROM a),
        aa AS (
            SELECT drug_molregno,
                   count(*) AS fda_aa_indications,
                   count(*) FILTER (WHERE aa_status = 'withdrawn') AS fda_aa_withdrawn,
                   count(*) FILTER (WHERE aa_status = 'verified') AS fda_aa_verified,
                   count(*) FILTER (WHERE aa_status = 'ongoing') AS fda_aa_ongoing,
                   min(aa_date) AS fda_first_aa_date
            FROM drug_fda_accelerated GROUP BY 1),
        cond AS (
            SELECT fr.drug_molregno,
                   bool_or(CASE WHEN fr.regulator = 'FDA'
                                THEN aa.fda_first_aa_date IS NOT NULL
                                     AND abs(datediff('day', aa.fda_first_aa_date, fr.approval_date)) <= 60
                                     AND aa.fda_aa_verified = 0
                                ELSE coalesce(fr.conditional::BOOLEAN, FALSE) END) AS any_conditional,
                   bool_and(CASE WHEN fr.regulator = 'FDA'
                                 THEN aa.fda_first_aa_date IS NOT NULL
                                      AND abs(datediff('day', aa.fda_first_aa_date, fr.approval_date)) <= 60
                                      AND aa.fda_aa_verified = 0
                                 ELSE coalesce(fr.conditional::BOOLEAN, FALSE) END) AS all_conditional,
                   string_agg(fr.regulator, '; ' ORDER BY fr.regulator) FILTER (
                       WHERE CASE WHEN fr.regulator = 'FDA'
                                  THEN aa.fda_first_aa_date IS NOT NULL
                                       AND abs(datediff('day', aa.fda_first_aa_date, fr.approval_date)) <= 60
                                       AND aa.fda_aa_verified = 0
                                  ELSE coalesce(fr.conditional::BOOLEAN, FALSE) END) AS conditional_by
            FROM first_rows fr LEFT JOIN aa USING (drug_molregno)
            WHERE fr.rn = 1 GROUP BY 1)
        SELECT m.chembl_id, m.pref_name, f.*, r.refused_by,
               CASE WHEN c.all_conditional THEN 'conditional or accelerated only'
                    WHEN c.any_conditional THEN 'full (conditional or accelerated elsewhere)'
                    ELSE 'full' END AS approval_type,
               c.conditional_by,
               s.fda_status, s.ema_status, coalesce(s.current_status, 'unknown') AS current_status,
               coalesce(aa.fda_aa_indications, 0) AS fda_aa_indications,
               coalesce(aa.fda_aa_withdrawn, 0) AS fda_aa_withdrawn,
               coalesce(aa.fda_aa_verified, 0) AS fda_aa_verified,
               w.drug_molregno IS NOT NULL AS on_us_withdrawn_list,
               CASE WHEN w.drug_molregno IS NOT NULL THEN '{CAUSE_SAFETY}'
                    WHEN coalesce(aa.fda_aa_withdrawn, 0) > 0 AND coalesce(s.fda_status, '') <> 'marketed'
                         THEN '{CAUSE_AA}'
                    WHEN s.current_status = 'withdrawn or discontinued' THEN 'reason unknown'
               END AS withdrawal_reason,
               -- durable: the approval still stands somewhere, or it ended for a non-clinical reason
               NOT ((w.drug_molregno IS NOT NULL
                     OR (coalesce(aa.fda_aa_withdrawn, 0) > 0 AND coalesce(s.fda_status, '') <> 'marketed'))
                    AND coalesce(s.current_status, 'unknown') <> 'marketed') AS durable_approval,
               try_cast(m.max_phase AS DOUBLE) AS chembl_max_phase,
               try_cast(m.first_approval AS INTEGER) AS chembl_first_approval_year
        FROM firsts f
        JOIN chembl_molecule_dictionary m ON m.molregno = f.drug_molregno
        LEFT JOIN refused r USING (drug_molregno)
        LEFT JOIN status s USING (drug_molregno)
        LEFT JOIN cond c USING (drug_molregno)
        LEFT JOIN aa USING (drug_molregno)
        LEFT JOIN drug_us_withdrawn_list w USING (drug_molregno)
    """.replace("{CAUSE_SAFETY}", CAUSE_SAFETY).replace("{CAUSE_AA}", CAUSE_AA))

    args.out.mkdir(parents=True, exist_ok=True)
    con.execute("SELECT * EXCLUDE (drug_molregno) FROM drug_approvals ORDER BY first_approval_date"
                ).df().to_csv(args.out / "drug_approvals.csv", index=False)
    unmatched = (linked[linked.drug_molregno.isna() & (linked.event == "approved")]
                 .groupby(["ingredient"]).agg(n_records=("regulator", "size"),
                                              regulators=("regulator", lambda s: "; ".join(sorted(set(s)))),
                                              example_product=("product_name", "first"),
                                              kinds=("kind", lambda s: "; ".join(sorted(set(map(str, s))))))
                 .sort_values("n_records", ascending=False))
    unmatched.to_csv(args.out / "approvals_unmatched.csv")

    q = lambda sql: con.execute(sql).fetchall()[0][0]
    by_reg = (linked[linked.event == "approved"].assign(matched=linked.drug_molregno.notna())
              .groupby("regulator").agg(records=("matched", "size"), linked_to_a_drug=("matched", "mean")))
    by_reg["linked_to_a_drug"] = by_reg["linked_to_a_drug"].map("{:.1%}".format)
    events_by = linked.groupby(["regulator", "event"]).size().unstack(fill_value=0)
    cohort_tbl = q("SELECT count(*) FROM information_schema.tables WHERE table_name = 'phase2_molecules'")
    agree = con.execute(f"""
        WITH c AS (SELECT p.parent_molregno,
                          (try_cast(p.chembl_max_phase AS DOUBLE) = 4) AS chembl_approved,
                          da.drug_molregno IS NOT NULL AS regulator_approved
                   FROM {'phase2_molecules' if cohort_tbl else 'drug_approvals'} p
                   LEFT JOIN drug_approvals da ON da.drug_molregno = p.parent_molregno)
        SELECT CASE WHEN chembl_approved AND regulator_approved THEN 'both say approved'
                    WHEN regulator_approved THEN 'regulators only'
                    WHEN chembl_approved THEN 'ChEMBL only'
                    ELSE 'neither' END AS agreement, count(*) AS phase2_drugs
        FROM c GROUP BY 1 ORDER BY 2 DESC
    """).df() if cohort_tbl else None
    lines = [f"Regulator approvals summary  (build_approvals.py {APPROVALS_VERSION})", "=" * 50,
             "Sources used:", *[f"  {u}" for u in used], "",
             "Records by regulator and event:", events_by.to_string(), "",
             "Approval records linked to a ChEMBL drug:", by_reg.to_string(), "",
             f"Drugs with at least one regulator approval: {q('SELECT count(*) FROM drug_approvals'):,}",
             "Number of regulators per approved drug:",
             con.execute("SELECT n_regulators, count(*) AS drugs FROM drug_approvals GROUP BY 1 ORDER BY 1"
                         ).df().to_string(index=False), ""]
    lines += ["Approved drugs - approval type, current status and durability:",
              con.execute("SELECT approval_type, count(*) AS drugs FROM drug_approvals GROUP BY 1 ORDER BY 2 DESC"
                          ).df().to_string(index=False), "",
              con.execute("SELECT current_status, count(*) AS drugs FROM drug_approvals GROUP BY 1 ORDER BY 2 DESC"
                          ).df().to_string(index=False), "",
              con.execute("SELECT coalesce(withdrawal_reason, '(not withdrawn)') AS withdrawal_reason, "
                          "count(*) AS drugs FROM drug_approvals GROUP BY 1 ORDER BY 2 DESC").df().to_string(index=False),
              f"Durable approvals: {q('SELECT count(*) FROM drug_approvals WHERE durable_approval'):,} of "
              f"{q('SELECT count(*) FROM drug_approvals'):,}", ""]
    if aa is None:
        lines += ["  (FDA accelerated-approval pages not loaded: accelerated approvals and their withdrawals are not "
                  "flagged)"]
    if withdrawn_names is None:
        lines += ["  (US withdrawn list not loaded: safety/effectiveness withdrawals are not identified)"]
    lines += [""]
    if agree is not None:
        lines += ["Phase 2 cohort - regulators vs ChEMBL 'approved' (max phase 4):", agree.to_string(index=False),
                  "  'ChEMBL only' = approved somewhere ChEMBL knows of but not by the regulators loaded here",
                  "  (e.g. Japan, China, national-only EU approvals) - or a name that didn't link.", ""]
    lines += ["Next: run build_labels.py (it uses these approvals), and look at approvals_unmatched.csv."]
    text = "\n".join(lines)
    (args.out / "approvals_summary.txt").write_text(text + "\n")
    print(text)
    con.close()


if __name__ == "__main__":
    main()
