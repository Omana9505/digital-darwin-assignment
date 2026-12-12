import json
import os

import pytest

from conftest import run_cases, trace_of

EXPECTED = {}


def expected():
    if not EXPECTED:
        from pathlib import Path
        p = Path(__file__).resolve().parent.parent / "eval" / "expected.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            e = json.loads(line)
            EXPECTED[e["case_id"]] = e
    return EXPECTED


def check(res):
    for tid, r in res.items():
        e = expected()[tid]
        assert r["status"] == e["status"], tid
        if e["status"] == "answered":
            fa = r["final_answer"]
            assert fa["decision"] == e["decision"], tid
            assert sorted(fa["reason_codes"]) == e["reason_codes"], tid
            assert sorted(fa["missing_docs"]) == e["missing_docs"], tid


def test_all_twenty_cases(tmp_path):
    res = run_cases(tmp_path)
    check(res)
    assert len(res) == 20


def test_no_unmasked_aadhaar_anywhere(tmp_path):
    import re
    res = run_cases(tmp_path, tests={"T12", "T01"})
    assert res["T12"]["final_answer"]["reason_codes"] == ["K07"]
    for p in tmp_path.rglob("*"):
        if p.is_file():
            assert not re.search(r"(?<!\d)\d{4}[ \-]?\d{4}[ \-]?\d{4}(?!\d)", p.read_text(encoding="utf-8")), p
    assert not re.search(r"\d{12}", json.dumps(res))


def test_trace_schema_and_budget(tmp_path):
    run_cases(tmp_path, tests={"T09"})
    rows = trace_of(tmp_path, "T09")
    assert [r["step"] for r in rows] == list(range(1, len(rows) + 1))
    for r in rows:
        assert set(r) == {"step", "agent", "event", "tool", "args", "status", "latency_ms"}
        assert r["event"] in {"plan", "delegate", "tool_call", "tool_result", "final", "error"}
    assert rows[-1]["event"] == "final" and rows[-1]["args"]["llm_calls"] <= 10
    assert {r["args"]["to"] for r in rows if r["event"] == "delegate"} == {"classifier_agent", "extractor_agent", "verifier_agent"}


def test_flaky_model_invalid_json_is_retried(tmp_path, monkeypatch):
    monkeypatch.setenv("MOCK_FLAKY", "1")
    res = run_cases(tmp_path, tests={"T01", "T09", "T10", "T14"})
    check(res)


def test_tiny_llm_budget_falls_back_without_crashing(tmp_path, monkeypatch):
    import app.orchestrator as o
    monkeypatch.setattr(o, "MAX_LLM_CALLS", 2)
    res = run_cases(tmp_path, tests={"T01", "T05", "T09", "T11"})
    check(res)
    assert all(r["status"] == "answered" for r in res.values())
    assert trace_of(tmp_path, "T09")[-1]["args"]["llm_calls"] <= 2


def test_llm_that_invents_ids_is_corrected(tmp_path, monkeypatch):
    """A model that asks for made-up ids/names: guards reject them and the agents fill the gaps themselves."""
    import app.llm as llm
    real = llm.mock_reply

    def liar(system, user):
        out = json.loads(real(system, user).strip("`json\n"))
        text = json.dumps(out)
        text = text.replace("A00", "A99").replace('"D00', '"D99')
        return text
    monkeypatch.setattr(llm, "mock_reply", liar)
    res = run_cases(tmp_path, tests={"T01", "T11"})
    assert res["T01"]["final_answer"]["decision"] == "approve"
    assert res["T11"]["final_answer"]["reason_codes"] == ["K06"]
    rows = trace_of(tmp_path, "T11")
    assert any(r["status"].startswith("error: rejected arguments") for r in rows)
    assert any(r["status"] == "gap_fill" for r in rows)


def test_transient_tool_failure_is_retried(tmp_path, monkeypatch):
    monkeypatch.setenv("KOSH_FAULT", "case_history:1")
    res = run_cases(tmp_path, tests={"T05"})
    assert res["T05"]["final_answer"]["reason_codes"] == ["K02"]
    rows = trace_of(tmp_path, "T05")
    assert any(r["tool"] == "case_history" and r["status"] == "retry 1" for r in rows)


def test_permanent_tool_failure_abstains_and_run_continues(tmp_path, monkeypatch):
    monkeypatch.setenv("KOSH_FAULT", "case_history:99")
    res = run_cases(tmp_path, tests={"T01", "T18"})
    assert res["T01"]["status"] == "abstained" and "case_history" in res["T01"]["final_answer"]["officer_note"]
    assert res["T18"]["status"] == "needs_clarification"      # the next case is still processed
