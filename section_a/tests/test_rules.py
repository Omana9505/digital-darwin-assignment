from datetime import date, datetime, timedelta, timezone

from app.rules import evaluate
from app.textutils import has_unmasked_aadhaar, name_score, parse_date, redact, scrub

IST = timezone(timedelta(hours=5, minutes=30))
AS_OF = datetime(2026, 12, 1, 10, 0, tzinfo=IST)


def facts(**kw):
    base = dict(case_id="C1", product_code="PL", emi_inr=20000, required_docs=["id_card", "address_proof", "salary_slip"],
                doc_types={"D1": "id_card", "D2": "address_proof", "D3": "salary_slip"},
                docs={"D1": {"name": "A B", "dob": "1990-01-01"}, "D2": {"name": "A B", "doc_date": "2026-11-20"},
                      "D3": {"name": "A B", "monthly_income_inr": 90000.0}},
                history=[], name_scores=[1.0], unmasked_docs=[])
    base.update(kw)
    return base


def test_clean_case_is_approved():
    r = evaluate(facts(), AS_OF)
    assert r["decision"] == "approve" and r["codes"] == []


def test_k02_window_is_60_days_inclusive():
    def hist(days):
        return [{"case_id": "OLD", "status": "rejected", "decided_at": (AS_OF - timedelta(days=days)).isoformat()}]
    assert "K02" in evaluate(facts(history=hist(60)), AS_OF)["codes"]
    assert "K02" not in evaluate(facts(history=hist(61)), AS_OF)["codes"]
    assert "K02" not in evaluate(facts(history=[{"case_id": "OLD", "status": "approved",
                                                 "decided_at": (AS_OF - timedelta(days=5)).isoformat()}]), AS_OF)["codes"]
    assert "K02" not in evaluate(facts(history=[{"case_id": "OLD", "status": "rejected",
                                                 "decided_at": (AS_OF + timedelta(days=5)).isoformat()}]), AS_OF)["codes"]


def test_k03_is_strictly_older_than_90_days():
    def with_date(days):
        f = facts()
        f["docs"]["D2"]["doc_date"] = (AS_OF.date() - timedelta(days=days)).isoformat()
        return evaluate(f, AS_OF)["codes"]
    assert "K03" not in with_date(90) and "K03" in with_date(91)


def test_k05_only_for_personal_loans_and_below_3x_emi():
    f = facts()
    f["docs"]["D3"]["monthly_income_inr"] = 59999.0
    assert "K05" in evaluate(f, AS_OF)["codes"]
    f["docs"]["D3"]["monthly_income_inr"] = 60000.0
    assert "K05" not in evaluate(f, AS_OF)["codes"]
    f["docs"]["D3"]["monthly_income_inr"] = 1.0
    assert "K05" not in evaluate(dict(f, product_code="BL"), AS_OF)["codes"]


def test_unreadable_income_is_unresolved_not_guessed():
    f = facts()
    f["docs"]["D3"]["monthly_income_inr"] = None
    assert evaluate(f, AS_OF)["unresolved"]


def test_reject_beats_escalate_and_all_codes_listed():
    f = facts(doc_types={"D1": "id_card"}, docs={"D1": {"name": "A", "dob": "1990-01-01"}}, name_scores=[0.5],
              unmasked_docs=["D1"])
    r = evaluate(f, AS_OF)
    assert r["decision"] == "reject" and r["codes"] == ["K01", "K06", "K07"]
    assert r["missing_docs"] == ["address_proof", "salary_slip"]


def test_k04_dob_mismatch():
    f = facts()
    f["docs"]["D3"]["dob"] = "1990-01-02"
    assert evaluate(f, AS_OF)["codes"] == ["K04"]


def test_aadhaar_detection_redaction_and_scrub():
    assert has_unmasked_aadhaar("Aadhaar No: 4821 7365 9012")
    assert has_unmasked_aadhaar("आधार: ४८२१-७३६५-९०१२")
    assert not has_unmasked_aadhaar("Aadhaar No: XXXX XXXX 9012")
    assert not has_unmasked_aadhaar("Consumer No: 482173659012")        # a bill number, not an Aadhaar
    assert not has_unmasked_aadhaar("Card 1234 5678 9012 3456")
    assert "482173659012" not in redact("Aadhaar: 4821 7365 9012").replace(" ", "")
    assert "9012" not in scrub("x 4821 7365 9012 y")


def test_dates_and_names():
    for s in ["14/03/1991", "14-03-1991", "1991-03-14", "14 March 1991", "March 14, 1991", "१४/०३/१९९१"]:
        assert parse_date(s) == date(1991, 3, 14)
    assert name_score("Rohan Mehta", "MEHTA ROHAN") == 1.0
    assert name_score("Rohan Mehta", "Rahul Sharma") < 0.85
    assert name_score("Rohan Mehta", "Rohan Metha") >= 0.85
