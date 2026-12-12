"""Keyword/regex heuristics. Used (a) as the fallback when the LLM is unavailable or returns nothing usable,
(b) to fill a field the LLM left empty, (c) by the offline mock LLM."""
import re

from app.textutils import norm_digits, parse_date

STRONG = {
    "id_card": ["aadhaar", "aadhar", "आधार", "permanent account number", "स्थायी लेखा", "pan card", "voter id",
                "election commission", "driving licence", "driving license", "passport", "identity card"],
    "address_proof": ["electricity bill", "बिजली बिल", "water bill", "gas bill", "utility bill", "rent agreement",
                      "telephone bill", "broadband bill", "address proof", "पता प्रमाण"],
    "salary_slip": ["salary slip", "payslip", "pay slip", "वेतन पर्ची", "वेतन पत्रक", "net pay", "salary statement"],
}
WEAK = {
    "id_card": ["date of birth", "dob", "जन्म", "government of india", "भारत सरकार"],
    "address_proof": ["consumer", "bill date", "service address", "उपभोक्ता", "amount due", "billing"],
    "salary_slip": ["gross salary", "deductions", "basic", "earnings", "employee name", "वेतन", "net salary"],
}


def classify_text(text: str) -> str:
    t = text.lower()
    scores = {k: 3 * sum(w in t for w in STRONG[k]) + sum(w in t for w in WEAK[k]) for k in STRONG}
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"


_NAME_SKIP = ("father", "mother", "husband", "पिता", "माता", "company", "employer", "bank", "branch", "nominee",
              "कंपनी", "designation", "department")


def _label_value(line: str):
    if ":" not in line:
        return None, None
    label, value = line.split(":", 1)
    return label.strip().lower(), value.strip()


def _latin_part(value: str) -> str:
    parts = [p.strip() for p in re.split(r"[/|()]", value) if p.strip()]
    for p in parts:
        if re.search(r"[A-Za-z]", p):
            return p
    return parts[0] if parts else value


def _money(value: str):
    v = norm_digits(value)
    m = re.search(r"\d[\d,]*(?:\.\d+)?", v)
    if not m:
        return None
    try:
        return float(m.group().replace(",", ""))
    except ValueError:
        return None


def extract_fields(text: str) -> dict:
    """Best-effort regex extraction. Returns name, dob, doc_date, monthly_income_inr, id_type, id_number."""
    out = {"name": None, "dob": None, "doc_date": None, "monthly_income_inr": None,
           "id_type": None, "id_number": None}
    income_rank = None
    ranks = [("net pay", 0), ("net salary", 0), ("take home", 0), ("take-home", 0), ("monthly income", 1),
             ("monthly salary", 1), ("gross", 2), ("salary", 3), ("वेतन", 3)]
    for line in norm_digits(text).splitlines():
        label, value = _label_value(line)
        if label is None or not value:
            continue
        if out["name"] is None and ("name" in label or "नाम" in label) and not any(s in label for s in _NAME_SKIP):
            out["name"] = _latin_part(value).strip(" .")
        if out["dob"] is None and ("birth" in label or "dob" in label or "जन्म" in label):
            d = parse_date(value)
            out["dob"] = d.isoformat() if d else None
        elif out["doc_date"] is None and any(w in label for w in
                ("bill date", "issue", "statement date", "invoice date", "dated", "तारीख", "दिनांक", "date")):
            d = parse_date(value)
            out["doc_date"] = d.isoformat() if d else None
        for key, rank in ranks:
            if key in label and "deduction" not in label:
                amt = _money(value)
                if amt is not None and (income_rank is None or rank < income_rank):
                    out["monthly_income_inr"], income_rank = amt, rank
                break
        if "aadhaar" in label or "आधार" in label:
            out["id_type"], out["id_number"] = "aadhaar", value
        elif label.strip() == "pan" or "pan no" in label:
            out["id_type"], out["id_number"] = "pan", value
    return out
