"""Kosh Finance rules K01-K07 and the decision. Pure functions, all windows counted back from as_of."""
from datetime import timedelta

from app.textutils import parse_date, parse_iso_dt

NAME_THRESHOLD = 0.85
REASON_TEXT = {
    "K01": "a required document is missing",
    "K02": "applicant was rejected in the last 60 days",
    "K03": "address proof is older than 90 days",
    "K04": "date of birth does not match across documents",
    "K05": "monthly income is below 3 times the EMI",
    "K06": "name match score is below 0.85",
    "K07": "a document shows a full, unmasked Aadhaar number",
}


def evaluate(facts: dict, as_of) -> dict:
    """facts: case_id, product_code, emi_inr, required_docs[list], doc_types{doc_id:type},
    docs{doc_id:{name,dob,doc_date,monthly_income_inr}}, history[list of case rows],
    name_scores[list of float], unmasked_docs[list of doc_id].
    Returns codes (sorted), decision, missing_docs, unresolved (facts that were needed but unavailable)."""
    codes, unresolved = set(), []
    types = facts.get("doc_types", {})
    docs = facts.get("docs", {})

    # K01 - required document missing
    present = set(types.values())
    missing = [d for d in facts.get("required_docs", []) if d not in present]
    if missing:
        codes.add("K01")

    # K02 - rejected within the last 60 days (inclusive)
    for h in facts.get("history", []):
        if h.get("case_id") == facts.get("case_id") or h.get("status") != "rejected":
            continue
        dt = parse_iso_dt(h.get("decided_at"), as_of.tzinfo)
        if dt is not None and timedelta(0) <= as_of - dt <= timedelta(days=60):
            codes.add("K02")

    # K03 - newest address proof older than 90 days (strictly)
    dates = [parse_date(docs[d].get("doc_date")) for d, t in types.items() if t == "address_proof" and d in docs]
    dates = [d for d in dates if d]
    if dates and (as_of.date() - max(dates)).days > 90:
        codes.add("K03")

    # K04 - date of birth differs across documents
    dobs = {parse_date(v.get("dob")) for v in docs.values() if parse_date(v.get("dob"))}
    if len(dobs) > 1:
        codes.add("K04")

    # K05 - personal loan: income < 3 x EMI
    if facts.get("product_code") == "PL" and facts.get("emi_inr") is not None:
        incomes = [docs[d].get("monthly_income_inr") for d, t in types.items() if t == "salary_slip" and d in docs]
        incomes = [i for i in incomes if isinstance(i, (int, float))]
        if incomes:
            if min(incomes) < 3 * float(facts["emi_inr"]):
                codes.add("K05")
        elif "salary_slip" in present:
            unresolved.append("monthly income could not be read from the salary slip")

    # K06 - name match
    scores = facts.get("name_scores", [])
    if scores and min(scores) < NAME_THRESHOLD:
        codes.add("K06")

    # K07 - unmasked Aadhaar
    if facts.get("unmasked_docs"):
        codes.add("K07")

    codes = sorted(codes)
    if any(c in codes for c in ("K04", "K05", "K06", "K07")):
        decision = "reject"
    elif any(c in codes for c in ("K01", "K02", "K03")):
        decision = "escalate"
    else:
        decision = "approve"
    return {"codes": codes, "decision": decision, "missing_docs": missing, "unresolved": unresolved}
