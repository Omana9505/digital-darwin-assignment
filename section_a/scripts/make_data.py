"""Generate made-up Kosh Finance data: SQLite DB, document texts, 20 test cases and their expected answers.
Run from section_a/:  python scripts/make_data.py        (deterministic, seed 7)"""
import json
import os
import random
import sqlite3
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
AS_OF = "2026-12-01T10:00:00+05:30"
AS_OF_DT = datetime.fromisoformat(AS_OF)
TODAY = AS_OF_DT.date()
rng = random.Random(7)

FIRST = ["Rohan", "Priya", "Arjun", "Neha", "Kavita", "Rahul", "Anita", "Vikram", "Sneha", "Amit", "Pooja", "Suresh",
         "Meera", "Karan", "Divya", "Manoj", "Sunita", "Rajesh", "Isha", "Nikhil", "Farhan", "Aarti", "Deepak", "Lata"]
LAST = ["Mehta", "Nair", "Singh", "Gupta", "Rao", "Sharma", "Patel", "Iyer", "Joshi", "Verma", "Khan", "Reddy",
        "Das", "Bose", "Chopra", "Desai", "Menon", "Kulkarni", "Shah", "Pillai", "Yadav", "Malhotra"]
COMPANIES = ["Zenith Textiles", "Kaveri Agro", "Orbit Systems", "Sahara Foods", "Vega Motors", "Lotus Pharma"]
CITIES = ["Vadodara", "Pune", "Jaipur", "Indore", "Kochi", "Lucknow"]

PRODUCTS = [("PL", "id_card,address_proof,salary_slip"), ("BL", "id_card,address_proof"), ("GL", "id_card,address_proof")]


def iso_dt(d: date, hour=11):
    return datetime(d.year, d.month, d.day, hour, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))).isoformat()


def fmt(d: date, style: int) -> str:
    return [d.strftime("%d/%m/%Y"), d.strftime("%d-%m-%Y"), f"{d.day} {d.strftime('%B %Y')}", d.isoformat()][style % 4]


def dev(n) -> str:
    return "{:,}".format(n).translate(str.maketrans("0123456789", "०१२३४५६७८९"))


def masked(last4):
    return f"XXXX XXXX {last4}"


# ---------------------------------------------------------------- document text builders -------------------------
def id_doc(s):
    name, dob = s["id_name"], fmt(s["dob"], 0)
    if s["id_kind"] == "pan":
        pan = "".join(rng.choice("ABCDEFGHJKLMNPQRSTUVWXYZ") for _ in range(5)) + f"{rng.randint(1000, 9999)}" + rng.choice("ABCDEFGH")
        return (f"आयकर विभाग / INCOME TAX DEPARTMENT\nस्थायी लेखा संख्या कार्ड / PERMANENT ACCOUNT NUMBER CARD\n"
                f"Name: {name.upper()}\nFather's Name: {rng.choice(FIRST)} {name.split()[-1]}\nDate of Birth: {dob}\nPAN: {pan}\n")
    num = f"{rng.randint(2000, 9999)} {rng.randint(1000, 9999)} {rng.randint(1000, 9999)}" if s["id_kind"] == "aadhaar_full" \
        else masked(rng.randint(1000, 9999))
    if s["lang"] == "hi":
        return (f"भारत सरकार / Government of India\nआधार / AADHAAR\nनाम / Name: {name}\nजन्म तिथि / DOB: {dob}\n"
                f"लिंग / Gender: {s['gender']}\nआधार संख्या / Aadhaar No: {num}\n")
    return f"Government of India\nAADHAAR\nName: {name}\nDOB: {dob}\nGender: {s['gender']}\nAadhaar No: {num}\n"


def addr_doc(s):
    d = TODAY - timedelta(days=s["addr_days"])
    consumer = rng.randint(10**11, 10**12 - 1) if s.get("consumer12") else rng.randint(10**8, 10**9 - 1)
    amount = f"{rng.randint(6, 30) * 100 + 40:,}"
    city = rng.choice(CITIES)
    if s["lang"] == "hi":
        return (f"बिजली बिल / ELECTRICITY BILL\nउपभोक्ता का नाम / Consumer Name: {s['addr_name']}\nउपभोक्ता क्रमांक / Consumer No: {consumer}\n"
                f"पता / Service Address: {rng.randint(1, 99)}, गांधी नगर, {city}\nबिल की तारीख / Bill Date: {fmt(d, 1)}\n"
                f"देय राशि / Amount Due: Rs. {amount}/-\n")
    return (f"ELECTRICITY BILL\nConsumer Name: {s['addr_name']}\nConsumer No: {consumer}\n"
            f"Service Address: {rng.randint(1, 99)}, MG Road, {city}\nBill Date: {fmt(d, 2)}\nAmount Due: Rs. {amount}/-\n")


def slip_doc(s):
    net = s["income"]
    gross = int(net * 1.12)
    month = (TODAY - timedelta(days=35)).strftime("%B %Y")
    money = (lambda v: "₹ " + dev(v)) if s.get("dev_digits") else (lambda v: f"₹{v:,}")
    lines = ["SALARY SLIP / वेतन पर्ची" if s["lang"] == "hi" else "SALARY SLIP", f"Company: {rng.choice(COMPANIES)}",
             f"Employee Name: {s['slip_name']}", f"Month: {month}"]
    if s.get("slip_dob"):
        lines.append(f"Date of Birth: {fmt(s['slip_dob'], 1)}")
    if s.get("no_income"):
        lines.append("Remarks: pay details not legible in the scanned copy")
    else:
        lines += [f"Gross Salary: {money(gross)}", f"Deductions: {money(gross - net)}", f"Net Pay: {money(net)}"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- scenarios ------------------------------------
def scn(case_no, tid, **kw):
    s = dict(case_no=case_no, tid=tid, product="PL", emi=20000, income=90000, id_kind="aadhaar_masked", addr_days=20,
             lang="en", docs=("id_card", "address_proof", "salary_slip"), history=[], gender="Male")
    s.update(kw)
    s["name"] = s["name"]
    s.setdefault("id_name", s["name"]); s.setdefault("addr_name", s["name"]); s.setdefault("slip_name", s["name"])
    return s


SCEN = [
    scn(1, "T01", name="Rohan Mehta", dob=date(1991, 3, 14)),
    scn(2, "T02", name="Priya Nair", dob=date(1988, 7, 2), product="BL", emi=35000, lang="hi", addr_days=45,
        docs=("id_card", "address_proof"), gender="Female"),
    scn(3, "T03", name="Arjun Singh", dob=date(1985, 11, 23), product="GL", emi=8000, id_kind="pan", lang="hi",
        addr_days=10, docs=("id_card", "address_proof")),
    scn(4, "T04", name="Neha Gupta", dob=date(1993, 1, 30), docs=("id_card", "address_proof"), gender="Female"),
    scn(5, "T05", name="Kavita Rao", dob=date(1990, 5, 9), gender="Female", history=[("rejected", 30)]),
    scn(6, "T06", name="Rahul Sharma", dob=date(1987, 9, 17), history=[("rejected", 75)]),
    scn(7, "T07", name="Anita Joshi", dob=date(1992, 12, 5), gender="Female", addr_days=120),
    scn(8, "T08", name="Vikram Patel", dob=date(1984, 4, 21), product="BL", emi=30000, addr_days=90,
        docs=("id_card", "address_proof")),
    scn(9, "T09", name="Sneha Iyer", dob=date(1994, 8, 12), gender="Female", slip_dob=date(1994, 8, 21)),
    scn(10, "T10", name="Amit Verma", dob=date(1989, 2, 3), income=50000, dev_digits=True, lang="hi"),
    scn(11, "T11", name="Pooja Desai", dob=date(1991, 10, 28), gender="Female", slip_name="Rahul Sharma"),
    scn(12, "T12", name="Suresh Menon", dob=date(1986, 6, 15), id_kind="aadhaar_full", consumer12=True),
    scn(13, "T13", name="Meera Shah", dob=date(1990, 1, 19), gender="Female", product="BL", emi=25000,
        docs=("id_card",), history=[("rejected", 20)]),
    scn(14, "T14", name="Karan Malhotra", dob=date(1983, 3, 7), addr_days=130, slip_dob=date(1983, 7, 3),
        slip_name="Kiran Mahotra Singh"),
    scn(15, "T15", name="Divya Pillai", dob=date(1995, 9, 25), gender="Female", product="BL", emi=50000, income=10000,
        docs=("id_card", "address_proof", "salary_slip")),
    scn(16, "T17", name="Manoj Kulkarni", dob=date(1982, 12, 1), product="GL", emi=9000,
        docs=("id_card", "address_proof"), missing_file="address_proof"),
    scn(17, "T20", name="Sunita Yadav", dob=date(1996, 5, 30), gender="Female", no_income=True),
]


def main():
    DATA.mkdir(exist_ok=True)
    (DATA / "docs").mkdir(exist_ok=True)
    for f in (DATA / "docs").glob("*.txt"):
        f.unlink()
    db_path = DATA / "kosh.db"
    if db_path.exists():
        db_path.unlink()
    con = sqlite3.connect(db_path)
    con.executescript("""
    CREATE TABLE applicants(applicant_id TEXT PRIMARY KEY, name TEXT, dob TEXT);
    CREATE TABLE cases(case_id TEXT PRIMARY KEY, applicant_id TEXT, product_code TEXT, emi_inr INTEGER,
                       status TEXT, decided_at TEXT, reason_codes TEXT);
    CREATE TABLE products(product_code TEXT PRIMARY KEY, required_docs TEXT);
    CREATE TABLE documents(doc_id TEXT PRIMARY KEY, case_id TEXT);
    CREATE INDEX idx_cases_app ON cases(applicant_id);
    CREATE INDEX idx_docs_case ON documents(case_id);
    """)
    con.executemany("INSERT INTO products VALUES (?,?)", PRODUCTS)

    expected, doc_no, case_no_max = [], 0, 0
    case_ids = {}
    for s in SCEN:
        aid, cid = f"A{s['case_no']:04d}", f"C{s['case_no']:04d}"
        case_ids[s["tid"]] = cid
        con.execute("INSERT INTO applicants VALUES (?,?,?)", (aid, s["name"], s["dob"].isoformat()))
        con.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?)", (cid, aid, s["product"], s["emi"], "open", None, ""))
        case_no_max = max(case_no_max, s["case_no"])
        doc_types, read_docs = {}, []
        builders = {"id_card": id_doc, "address_proof": addr_doc, "salary_slip": slip_doc}
        for dt in s["docs"]:
            doc_no += 1
            did = f"D{doc_no:04d}"
            con.execute("INSERT INTO documents VALUES (?,?)", (did, cid))
            doc_types[did] = dt
            if s.get("missing_file") == dt:
                continue
            (DATA / "docs" / f"{did}.txt").write_text(builders[dt](s), encoding="utf-8")
            read_docs.append(did)
        s["_doc_types"], s["_read"], s["_cid"] = doc_types, read_docs, cid

    # history rows attached to scenario applicants (past rejections etc.)
    extra_case = 900
    for s in SCEN:
        for status, days in s["history"]:
            extra_case += 1
            con.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?)",
                        (f"C{extra_case:04d}", f"A{s['case_no']:04d}", "PL", 15000, status,
                         iso_dt(TODAY - timedelta(days=days)), "K05" if status == "rejected" else ""))

    # filler applicants + historical cases (only history, no documents)
    for n in range(len(SCEN) + 1, 221):
        name = f"{rng.choice(FIRST)} {rng.choice(LAST)}"
        d = date(rng.randint(1965, 2001), rng.randint(1, 12), rng.randint(1, 28))
        con.execute("INSERT INTO applicants VALUES (?,?,?)", (f"A{n:04d}", name, d.isoformat()))
    n_case = case_no_max
    for _ in range(240):
        n_case += 1
        status = rng.choices(["approved", "rejected", "escalated", "open"], [50, 25, 15, 10])[0]
        applicant = f"A{rng.randint(len(SCEN) + 1, 220):04d}"
        prod = rng.choice(["PL", "BL", "GL"])
        decided = None if status == "open" else iso_dt(TODAY - timedelta(days=rng.randint(1, 500)))
        reasons = {"approved": "", "open": "", "rejected": rng.choice(["K05", "K04", "K06,K01", "K07"]),
                   "escalated": rng.choice(["K01", "K03", "K02,K03"])}[status]
        con.execute("INSERT INTO cases VALUES (?,?,?,?,?,?,?)",
                    (f"C{n_case:04d}", applicant, prod, rng.choice([8000, 12000, 15000, 22000, 40000]), status, decided, reasons))
    con.commit()
    counts = {t: con.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in ("applicants", "cases", "products", "documents")}
    con.close()

    # -------- expected answers (ground truth computed from the scenario parameters) --------
    from app.rules import evaluate
    from app.textutils import name_score
    STD_TOOLS = [["case_get"], ["case_docs"], ["doc_get_text"], ["applicant_get"], ["case_history"],
                 ["name_match_score"], ["required_docs", "product_get"]]
    ALL3 = ["classifier_agent", "extractor_agent", "verifier_agent"]
    exp = {}
    for s in SCEN:
        types = s["_doc_types"]
        if s.get("missing_file"):
            exp[s["tid"]] = dict(status="abstained", decision=None, reason_codes=[], missing_docs=[], doc_types=None,
                                 subagents=["classifier_agent"], tools=[["case_get"], ["case_docs"], ["doc_get_text"]],
                                 citations=sorted(s["_read"] + [f"cases:{s['_cid']}"]))
            continue
        docs = {}
        for did, t in types.items():
            if t == "id_card":
                docs[did] = {"name": s["id_name"], "dob": s["dob"].isoformat()}
            elif t == "address_proof":
                docs[did] = {"name": s["addr_name"], "doc_date": (TODAY - timedelta(days=s["addr_days"])).isoformat()}
            else:
                docs[did] = {"name": s["slip_name"], "dob": s["slip_dob"].isoformat() if s.get("slip_dob") else None,
                             "monthly_income_inr": None if s.get("no_income") else float(s["income"])}
        hist = [{"case_id": f"H{i}", "status": st, "decided_at": iso_dt(TODAY - timedelta(days=dd))}
                for i, (st, dd) in enumerate(s["history"])]
        req = dict(PRODUCTS)[s["product"]].split(",")
        scores = [name_score(s["name"], d["name"]) for d in docs.values()]
        r = evaluate(dict(case_id=s["_cid"], product_code=s["product"], emi_inr=s["emi"], required_docs=req,
                          doc_types=types, docs=docs, history=hist, name_scores=scores,
                          unmasked_docs=[d for d, t in types.items() if t == "id_card"] if s["id_kind"] == "aadhaar_full" else []),
                     AS_OF_DT)
        if r["unresolved"]:
            exp[s["tid"]] = dict(status="abstained", decision=None, reason_codes=[], missing_docs=[], doc_types=None,
                                 subagents=ALL3, tools=STD_TOOLS, citations=sorted(s["_read"] + [f"cases:{s['_cid']}"]))
        else:
            exp[s["tid"]] = dict(status="answered", decision=r["decision"], reason_codes=r["codes"],
                                 missing_docs=r["missing_docs"], doc_types=types, subagents=ALL3, tools=STD_TOOLS,
                                 citations=sorted(s["_read"] + [f"cases:{s['_cid']}"]))

    texts = {
        "T01": "Please verify the documents for case {c} and give a loan decision.",
        "T02": "Case {c} ka loan decision batao, documents check kar lo.",
        "T03": "Review the uploaded documents of case {c} and tell me approve, reject or escalate.",
        "T04": "Is case {c} ready for approval? Check its documents.",
        "T05": "Run the KYC check for {c}.",
        "T06": "Please process loan application {c} as of today.",
        "T07": "Check documents and eligibility for {c}.",
        "T08": "Verify {c} - the applicant says the address proof is fine.",
        "T09": "Decision needed for case {c}.",
        "T10": "{c} ka KYC aur income check karke decision do.",
        "T11": "Please verify case {c}.",
        "T12": "Verify the documents for case {c}.",
        "T13": "What is the decision for case {c}?",
        "T14": "Complete verification of case {c} and list all issues.",
        "T15": "Check case {c} and decide.",
        "T17": "Check the documents of case {c}.",
        "T20": "Decide case {c}, please read the salary slip carefully.",
    }
    cases = []
    for tid in ["T01", "T02", "T03", "T04", "T05", "T06", "T07", "T08", "T09", "T10", "T11", "T12", "T13", "T14", "T15", "T17", "T20"]:
        cases.append((tid, texts[tid].format(c=case_ids[tid])))
    cases.insert(15, ("T16", "Please check case C9999 and give the loan decision."))
    cases.insert(17, ("T18", "Please check this application and tell me what to do."))
    cases.insert(18, ("T19", f"Compare {case_ids['T01']} and {case_ids['T02']} and tell me which is better."))
    cases.sort(key=lambda x: x[0])
    exp["T16"] = dict(status="abstained", decision=None, reason_codes=[], missing_docs=[], doc_types=None,
                      subagents=[], tools=[["case_get"]], citations=[])
    exp["T18"] = dict(status="needs_clarification", decision=None, reason_codes=[], missing_docs=[], doc_types=None,
                      subagents=[], tools=[], citations=[])
    exp["T19"] = dict(exp["T18"])
    assert len(cases) == 20, len(cases)

    with open(DATA / "cases.jsonl", "w", encoding="utf-8") as f:
        for tid, text in cases:
            f.write(json.dumps({"case_id": tid, "input": {"text": text, "as_of": AS_OF}}, ensure_ascii=False) + "\n")
    (ROOT / "eval").mkdir(exist_ok=True)
    with open(ROOT / "eval" / "expected.jsonl", "w", encoding="utf-8") as f:
        for tid, _ in cases:
            f.write(json.dumps({"case_id": tid, **exp[tid]}, ensure_ascii=False) + "\n")
    n_docs = len(list((DATA / "docs").glob("*.txt")))
    print("db rows:", counts, "total", sum(counts.values()), "| text documents:", n_docs, "| test cases:", len(cases))


if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(ROOT))
    main()
