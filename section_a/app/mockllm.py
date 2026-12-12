"""Offline stand-in for an LLM, so the pipeline can be tested without a model or network.
It answers the same JSON protocol the real prompts ask for, using the regex heuristics.
MOCK_FLAKY=1 makes every 7th reply invalid JSON, to exercise the retry/parse path."""
import json
import os
import re

from app.heuristics import classify_text, extract_fields

_COUNT = {"n": 0}
CASE_RE = re.compile(r"\bC\d{3,6}\b", re.I)


def mock_reply(system: str, user: str) -> str:
    _COUNT["n"] += 1
    if os.environ.get("MOCK_FLAKY") == "1" and _COUNT["n"] % 7 == 0:
        return "Sure! Here is my answer: I think we should look at the case first."
    m = re.search(r"AGENT=(\w+)", system)
    agent = m.group(1) if m else ""
    state = json.loads(user.split("\n\nYour last reply")[0])
    fn = {"orchestrator": _orch, "classifier_agent": _classifier, "extractor_agent": _extractor,
          "verifier_agent": _verifier}.get(agent)
    out = fn(state) if fn else {"done": True}
    text = json.dumps(out, ensure_ascii=False)
    return f"```json\n{text}\n```" if _COUNT["n"] % 3 == 0 else text


def _results(state, tool):
    return [r for r in state.get("tool_results", []) if r.get("tool") == tool and "result" in r]


def _orch(state):
    text = state["inputs"]["request"]["text"]
    ids = sorted({x.upper() for x in CASE_RE.findall(text)})
    if len(ids) != 1:
        q = ("Which loan case should I check? Please give one case id such as C0042." if not ids
             else f"The request mentions several cases ({', '.join(ids)}). Which single case should I check?")
        return {"intent": "clarify", "case_id": None, "question": q, "plan": [], "lookups": []}
    return {"intent": "decide_case", "case_id": ids[0], "question": None,
            "plan": ["classifier_agent", "extractor_agent", "verifier_agent"],
            "lookups": [{"tool": "case_get", "args": {"case_id": ids[0]}}]}


def _classifier(state):
    case_id = state["inputs"]["case_id"]
    docs = _results(state, "case_docs")
    if not docs:
        return {"calls": [{"tool": "case_docs", "args": {"case_id": case_id}}]}
    ids = docs[0]["result"]["doc_ids"]
    texts = {r["args"]["doc_id"]: r["result"]["text"] for r in _results(state, "doc_get_text")}
    if len(texts) < len(ids) and not state.get("failed_docs"):
        return {"calls": [{"tool": "doc_get_text", "args": {"doc_id": d}} for d in ids if d not in texts]}
    return {"done": True, "doc_types": {d: classify_text(t) for d, t in texts.items()}}


def _extractor(state):
    out = {}
    for did, d in state["inputs"]["documents"].items():
        out[did] = extract_fields(d["text"])
    return {"done": True, "documents": out}


def _verifier(state):
    inp = state["inputs"]
    case = inp["case"]
    if not state.get("tool_results"):
        calls = [{"tool": "applicant_get", "args": {"applicant_id": case["applicant_id"]}},
                 {"tool": "case_history", "args": {"applicant_id": case["applicant_id"]}},
                 {"tool": "required_docs", "args": {"product_code": case["product_code"],
                                                    "present_doc_types": sorted(set(inp["doc_types"].values()))}}]
        for d in inp["extracted"].values():
            if d.get("id_type") and d.get("id_number") and "REDACTED" not in str(d["id_number"]):
                calls.append({"tool": "validate_id_format", "args": {"id_type": d["id_type"], "value": d["id_number"]}})
        return {"calls": calls}
    app = _results(state, "applicant_get")
    if app and app[0]["result"].get("found") and not _results(state, "name_match_score"):
        nm = app[0]["result"]["name"]
        return {"calls": [{"tool": "name_match_score", "args": {"name_a": nm, "name_b": d["name"]}}
                          for d in inp["extracted"].values() if d.get("name")]}
    return {"done": True}
