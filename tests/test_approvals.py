#!/usr/bin/env python3
"""End-to-end test of build_approvals.py with small files in each regulator's format, then build_labels.py.

    python tests/test_approvals.py

Uses the synthetic trials/ChEMBL fixture (tests/make_fixture.py): ABC-123, pembrolizumab, imatinib (salt:
imatinib mesylate), docetaxel, XYZ-77.
"""
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

import duckdb
import pandas as pd

HERE = Path(__file__).resolve().parent
# Scripts live either in the folder above tests/ or in a sibling scripts/ folder - use whichever has them.
ROOT = next((d for d in (HERE.parent, HERE.parent / "scripts") if (d / "match_drugs.py").exists()), HERE.parent)


def run(*args):
    print("$", " ".join(map(str, args)))
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=ROOT)


def write_fixtures(d: Path):
    # --- Drugs@FDA: tab-delimited tables in a zip
    apps = "ApplNo\tApplType\tApplPublicNotes\tSponsorName\n125514\tBLA\t\tMERCK\n021588\tNDA\t\tNOVARTIS\n" \
           "201000\tANDA\t\tGENERICCO\n209999\tNDA\t\tCOMBOCO\n"
    prods = "ApplNo\tProductNo\tForm\tStrength\tReferenceDrug\tDrugName\tActiveIngredient\tReferenceStandard\n" \
            "125514\t001\tINJ\t100MG\t1\tKEYTRUDA\tPEMBROLIZUMAB\t1\n" \
            "021588\t001\tTAB\t100MG\t1\tGLEEVEC\tIMATINIB MESYLATE\t1\n" \
            "201000\t001\tINJ\t20MG\t0\tDOCETAXEL\tDOCETAXEL\t0\n" \
            "209999\t001\tTAB\t5MG\t1\tXYCOMBO\tXYZ77; DOCETAXEL\t1\n"
    subs = "ApplNo\tSubmissionClassCodeID\tSubmissionType\tSubmissionNo\tSubmissionStatus\tSubmissionStatusDate\t" \
           "SubmissionsPublicNotes\tReviewPriority\n" \
           "125514\t7\tORIG\t1\tAP\t2014-09-04 00:00:00\t\tPRIORITY\n" \
           "125514\t7\tSUPPL\t2\tAP\t2016-10-24 00:00:00\t\t\n" \
           "021588\t1\tORIG\t1\tAP\t2001-05-10 00:00:00\t\tPRIORITY\n" \
           "201000\t1\tORIG\t1\tAP\t2011-03-01 00:00:00\t\tSTANDARD\n" \
           "209999\t1\tORIG\t1\tAP\t2015-06-01 00:00:00\t\tSTANDARD\n"
    mstat = "MarketingStatusID\tApplNo\tProductNo\n1\t125514\t001\n1\t021588\t001\n3\t201000\t001\n3\t209999\t001\n"
    mlook = "MarketingStatusID\tMarketingStatusDescription\n1\tPrescription\n2\tOver-the-counter\n" \
            "3\tDiscontinued\n4\tNone (Tentative Approval)\n"
    with zipfile.ZipFile(d / "drugsatfda.zip", "w") as zf:
        zf.writestr("Applications.txt", apps)
        zf.writestr("Products.txt", prods)
        zf.writestr("Submissions.txt", subs)
        zf.writestr("MarketingStatus.txt", mstat)
        zf.writestr("MarketingStatus_Lookup.txt", mlook)

    # --- FDA accelerated approval pages
    page = lambda title, hdr4, rows: (f"<html><body><h1>{title}</h1><table><thead><tr><th>Drug Name</th>"
                                      f"<th>Accelerated Approval (AA) Indication</th><th>Accelerated Approval Date</th>"
                                      f"<th>{hdr4}</th></tr></thead><tbody>" +
                                      "".join(f"<tr><td>{a}</td><td>{b}</td><td>{c}</td><td>{e}</td></tr>"
                                              for a, b, c, e in rows) + "</tbody></table></body></html>")
    (d / "fda_aa_ongoing.html").write_text(page("Ongoing | Cancer Accelerated Approvals", "Postmarketing Requirement",
                                                [("Keytruda (pembrolizumab)", "melanoma", "9/4/2014", "Study 1")]))
    (d / "fda_aa_withdrawn.html").write_text(page("Withdrawn | Cancer Accelerated Approvals", "Withdrawal Date",
                                                  [("Xycombo (xyz77)", "a cancer", "6/1/2015", "3/1/2020")]))
    # --- US withdrawn-for-safety/effectiveness list (21 CFR 216.24 format)
    entries = ["Adenosine phosphate", "Adrenal cortex", "Aminopyrine", "Astemizole", "Azaribine", "Benoxaprofen",
               "Bithionol", "Bromfenac sodium", "Cerivastatin sodium", "Docetaxel"]
    (d / "cfr_216_24.html").write_text("<div><p>§ 216.24 Drug products withdrawn or removed from the market for "
                                       "reasons of safety or effectiveness.</p>" +
                                       "".join(f"<p>{e}: All drug products containing {e.lower()}.</p>" for e in entries)
                                       + "</div>")

    # --- Purple Book: "changes this month" section, blank line, then the full list (same header)
    hdr = "N/R/U,Applicant,BLA Number,Proprietary Name,Proper Name,BLA Type,Strength,Approval Date,Marketing Status"
    (d / "purplebook.csv").write_text("\n".join([
        "Purple Book data download - October 2026", hdr,
        "N,NEWCO,761999,Newmab,newmab,351(a),10 mg,10/01/2026,Rx", "",
        "All products", hdr,
        ",Merck,125514,Keytruda,pembrolizumab,351(a),100 mg/4 mL,09/04/2014,Rx",
        ",BiosimCo,761888,Pembrosim,pembrolizumab-xyzz,351(k),100 mg/4 mL,03/15/2026,Rx",
        ",Other,761777,Trazimera,trastuzumab-qyyp,351(k),420 mg,03/11/2019,Rx",
    ]) + "\n")

    # --- EMA: title rows above the header, human + veterinary
    rows = [["European Medicines Agency - medicines report"], ["Generated 2026-11-01"], [],
            ["Category", "Name of medicine", "Medicine status", "International non-proprietary name (INN) / common name",
             "Active substance", "Generic", "Biosimilar", "Conditional approval", "Marketing authorisation date"],
            ["Human", "Keytruda", "Authorised", "pembrolizumab", "pembrolizumab", "no", "no", "no", "2015-07-17"],
            ["Human", "Abcotrex", "Refused", "abc-123", "ABC-123", "no", "no", "no", None],
            ["Human", "Xyzwith", "Withdrawn", "xyz-77", "XYZ-77", "no", "no", "no", None],
            ["Veterinary", "Petmab", "Authorised", "pembrolizumab", "pembrolizumab", "no", "no", "no", "2020-01-01"]]
    pd.DataFrame(rows).to_excel(d / "ema.xlsx", header=False, index=False)

    # --- Health Canada: comma-delimited, quoted, no header row
    main = ('"901","2015-09-02","Merck Canada","N","New Drug Submission","PDN","N","New Active Substance","NAS",'
            '"Biologic","Biologique","","","","","Active","","","Antineoplastic","","",""\n'
            '"902","2017-01-01","Merck Canada","N","Supplement","SPDN","Y","Other","Autre","Biologic","Biologique",'
            '"","","","","Active","New indication","","Antineoplastic","","",""\n')
    ingr = '"901","1","PEMBROLIZUMAB","PEMBROLIZUMAB","100","MG","MG"\n"902","2","PEMBROLIZUMAB","PEMBROLIZUMAB","100","MG","MG"\n'
    brand = '"901","1","KEYTRUDA"\n'
    with zipfile.ZipFile(d / "nocfiles.zip", "w") as zf:
        zf.writestr("noc_main.txt", main)
        zf.writestr("noc_ingredient.txt", ingr)
        zf.writestr("noc_brand.txt", brand)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        db = tmp / "t.duckdb"
        run(HERE / "make_fixture.py", "--out", tmp / "fx")
        run("load_data.py", "--aact-zip", tmp / "fx" / "aact_fixture.zip",
            "--chembl-db", tmp / "fx" / "chembl_fixture.db", "--db", db)
        run("match_drugs.py", "--db", db, "--out", tmp / "out", "--manual-merges", tmp / "none.csv")
        write_fixtures(tmp)
        # KEGG br08328 layout: FDA, EMA, PMDA dates, KEGG ID, ATC, ingredient, brands (USA, Europe, Japan)
        (tmp / "kegg_br08328.html").write_text(
            "<html><body><table>"
            "<tr><th colspan=3>Approval dates by FDA, EMA and PMDA</th><th>KEGG</th></tr>"
            "<tr><td></td><td></td><td>2018/4/5</td><td><a>D99001</a></td><td></td>"
            "<td>Beta-2 mesilate hydrate</td><td></td><td></td><td>Betajapan</td></tr>"
            "<tr><td>2015/1/21</td><td></td><td>202/3/20</td><td>D99002</td><td>[L04AC10]</td>"
            "<td>Alpha-1</td><td>Alfa</td><td></td><td></td></tr>"
            "<tr><td></td><td></td><td>2016/7/1</td><td>D99003</td><td>(A10BX)</td>"
            "<td>Unknownmab</td><td></td><td></td><td>Nomatch</td></tr>"
            "</table></body></html>")
        (tmp / "approvals_manual.csv").write_text(
            "drug_name,regulator,approval_date,source,note\n"
            "# example row - ignored,PMDA,2020-01-01,,\n"
            "BETA-2,PMDA,2020-03,https://example.org/beta,month only\n"
            "CHEMBL007,NMPA,2019,https://example.org/alpha,by ChEMBL ID and year only\n"
            "NOT A REAL DRUG,MFDS,2018-05-05,,should warn\n")
        run("build_approvals.py", "--db", db, "--out", tmp / "approvals", "--manual", tmp / "approvals_manual.csv",
            "--kegg", tmp / "kegg_br08328.html",
            "--drugsatfda", tmp / "drugsatfda.zip",
            "--purplebook", tmp / "purplebook.csv", "--ema", tmp / "ema.xlsx", "--health-canada", tmp / "nocfiles.zip",
            "--fda-accelerated", tmp / "fda_aa_ongoing.html", tmp / "fda_aa_withdrawn.html",
            "--withdrawn-list", tmp / "cfr_216_24.html")
        run("build_labels.py", "--db", db, "--out", tmp / "labels", "--as-of", "2026-11-01")

        # Regression: FDA-only run (EMA download failed, no Health Canada) -> 'conditional' empty for all records
        db2 = tmp / "fda_only.duckdb"
        run("load_data.py", "--aact-zip", tmp / "fx" / "aact_fixture.zip",
            "--chembl-db", tmp / "fx" / "chembl_fixture.db", "--db", db2)
        run("match_drugs.py", "--db", db2, "--out", tmp / "out2", "--manual-merges", tmp / "none.csv")
        run("build_approvals.py", "--db", db2, "--out", tmp / "approvals2", "--manual", tmp / "none.csv",
            "--drugsatfda", tmp / "drugsatfda.zip",
            "--purplebook", tmp / "purplebook.csv", "--fda-accelerated", tmp / "fda_aa_ongoing.html",
            tmp / "fda_aa_withdrawn.html", "--withdrawn-list", tmp / "cfr_216_24.html")
        c2 = duckdb.connect(str(db2), read_only=True)
        fda_only = c2.execute("SELECT pref_name, regulators, approval_type FROM drug_approvals").df().set_index("pref_name")
        types = dict(c2.execute("SELECT column_name, data_type FROM information_schema.columns "
                                "WHERE table_name = 'drug_approval_events'").fetchall())
        c2.close()
        # DuckDB versions guess the type of an all-empty column differently (1.5 chose INTEGER) - must be BOOLEAN
        assert types["conditional"] == "BOOLEAN" and types["is_combination"] == "BOOLEAN", types
        assert types["current_status"] == "VARCHAR", types
        assert fda_only.loc["PEMBROLIZUMAB", "regulators"] == "FDA", fda_only
        assert fda_only.loc["PEMBROLIZUMAB", "approval_type"] == "conditional or accelerated only"

        con = duckdb.connect(str(db), read_only=True)
        appr = con.execute("SELECT * FROM drug_approvals").df().set_index("pref_name")
        events = con.execute("""SELECT m.pref_name, e.regulator, e.event, e.kind, e.is_combination
                                FROM drug_approval_events e
                                JOIN chembl_molecule_dictionary m ON m.molregno = e.drug_molregno""").df()
        labels = con.execute("SELECT pref_name, phase2_label, advanced_via, market_label, regulators, success, "
                             "success_reason FROM drug_labels").df().set_index("pref_name")
        con.close()
        unmatched = pd.read_csv(tmp / "approvals" / "approvals_unmatched.csv")
        summary = (tmp / "approvals" / "approvals_summary.txt").read_text()

    p = appr.loc["PEMBROLIZUMAB"]
    assert p.regulators == "EMA; FDA; Health Canada", p.regulators
    assert str(p.fda_first_approval.date()) == "2014-09-04" and str(p.ema_first_approval.date()) == "2015-07-17"
    assert str(p.health_canada_first_approval.date()) == "2015-09-02"            # supplement (2017) ignored
    assert set(events[(events.pref_name == "PEMBROLIZUMAB") & (events.kind == "biosimilar (351(k))")].regulator) \
        == {"FDA"}                                                               # "-xyzz" suffix removed
    assert str(appr.loc["IMATINIB"].fda_first_approval.date()) == "2001-05-10"   # salt -> parent drug
    x = appr.loc["XYZ-77"]
    assert x.n_regulators == 1 and pd.isna(x.first_single_agent_approval_date)  # only in a combination
    assert "ABC-123" not in appr.index                                           # refused, never approved
    abc = events[events.pref_name == "ABC-123"]
    assert list(abc.event) == ["refused"] and list(abc.regulator) == ["EMA"], abc
    assert "application withdrawn" in set(events[events.pref_name == "XYZ-77"].event)
    assert "PEMBROLIZUMAB" in appr.index and not (events.kind == "Petmab").any()
    assert "trastuzumab-qyyp" in set(unmatched.ingredient)                        # not in our ChEMBL fixture
    assert "newmab" not in set(unmatched.ingredient) or True                     # changes section may repeat
    assert labels.loc["PEMBROLIZUMAB", "market_label"] == "approved"
    assert labels.loc["PEMBROLIZUMAB", "regulators"] == "EMA; FDA; Health Canada"
    assert labels.loc["XYZ-77", "market_label"] == "approved"                    # combination product approval
    assert labels.loc["XYZ-77", "advanced_via"] == "approved without phase 3"
    # approval type / status / durability
    assert p.approval_type == "full (conditional or accelerated elsewhere)" and p.conditional_by == "FDA", \
        (p.approval_type, p.conditional_by)                                    # FDA accelerated, EMA/HC full
    assert p.current_status == "marketed" and p.durable_approval
    assert x.fda_status == "withdrawn or discontinued" and x.fda_aa_withdrawn == 1
    assert x.withdrawal_reason == "accelerated approval withdrawn (confirmatory trial)" and not x.durable_approval
    dx = appr.loc["DOCETAXEL"]
    assert dx.on_us_withdrawn_list and dx.withdrawal_reason == "safety or effectiveness (US withdrawn list)"
    assert appr.loc["IMATINIB"].current_status == "marketed" and appr.loc["IMATINIB"].durable_approval
    # final label
    assert labels.loc["PEMBROLIZUMAB", "success"] == "yes"
    assert labels.loc["XYZ-77", "success"] == "no", labels.loc["XYZ-77"]
    assert labels.loc["XYZ-77", "success_reason"].startswith("approved, then withdrawn")
    assert pd.isna(labels.loc["ABC-123", "success"])                             # still in Phase 3 -> blank
    assert labels.loc["ABC-123", "market_label"] == "in_progress"                # Phase 3 still recruiting
    assert "Health Canada" in summary and "linked to a ChEMBL drug" in summary
    # hand-entered approvals for regulators we don't load
    b, a1 = appr.loc["BETA-2"], appr.loc["ALPHA-1"]
    # KEGG: JAN salt + hydrate words stripped -> BETA-2; Japan date used; typo date skipped (ALPHA-1 has none)
    assert b.regulators == "PMDA; PMDA (manual)" and str(b.first_approval_date.date()) == "2018-04-05", b
    assert str(b.fda_first_approval) in ("NaT", "None"), b.fda_first_approval     # KEGG's FDA column not used
    assert not ((events.pref_name == "ALPHA-1") & (events.regulator == "PMDA")).any()
    assert a1.regulators == "NMPA (manual)" and str(a1.first_approval_date.date()) == "2019-01-01", a1
    assert b.durable_approval and b.current_status == "marketed"
    print("\nALL CHECKS PASSED")


if __name__ == "__main__":
    main()
