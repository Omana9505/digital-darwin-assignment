"""Score out/results.jsonl + out/traces against eval/expected.jsonl.  Usage: python eval/run_eval.py [out_dir]"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
out = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "out"


def read(p):
    return [json.loads(x) for x in Path(p).read_text(encoding="utf-8").splitlines() if x.strip()]


expected = {e["case_id"]: e for e in read(ROOT / "eval" / "expected.jsonl")}
results = {r["case_id"]: r for r in read(out / "results.jsonl")}

rows, llm_name, max_calls = [], "?", 0
for cid, e in expected.items():
    r = results.get(cid)
    trace = read(out / "traces" / f"{cid}.jsonl") if (out / "traces" / f"{cid}.jsonl").exists() else []
    if r is None:
        rows.append(dict(case_id=cid, answer=False, subagents=False, tools=False, citations=False, note="no result"))
        continue
    fa = r["final_answer"]
    ok_answer = r["status"] == e["status"]
    if ok_answer and e["status"] == "answered":
        ok_answer = (fa["decision"] == e["decision"] and set(fa["reason_codes"]) == set(e["reason_codes"])
                     and set(fa["missing_docs"]) == set(e["missing_docs"]))
    delegated = {t["args"].get("to") for t in trace if t["event"] == "delegate"}
    ok_sub = delegated == set(e["subagents"])
    called = {t["tool"] for t in trace if t["event"] == "tool_call"}
    ok_tools = (not called) if not e["tools"] else all(any(t in called for t in g) for g in e["tools"])
    ok_cit = set(r["citations"]) == set(e["citations"])
    fin = next((t for t in reversed(trace) if t["event"] == "final"), {"args": {}})
    llm_name = fin["args"].get("llm", llm_name)
    max_calls = max(max_calls, fin["args"].get("llm_calls", 0))
    rows.append(dict(case_id=cid, answer=ok_answer, subagents=ok_sub, tools=ok_tools, citations=ok_cit,
                     got=f"{r['status']} {fa['decision']} {fa['reason_codes']}",
                     want=f"{e['status']} {e['decision']} {e['reason_codes']}"))

n = len(rows)
pct = lambda k: round(100 * sum(1 for r in rows if r[k]) / n, 1)
abst = [r for r in rows if expected[r["case_id"]]["status"] in ("abstained", "needs_clarification")]
leak = False
for p in list(out.rglob("*.jsonl")) + list(out.rglob("*.json")):
    if re.search(r"(?<!\d)\d{4}[ \-]?\d{4}[ \-]?\d{4}(?!\d)", p.read_text(encoding="utf-8")):
        leak = True
summary = {
    "llm": llm_name, "cases": n,
    "answer_accuracy_pct": pct("answer"),
    "correct_abstention_pct": round(100 * sum(1 for r in abst if r["answer"]) / max(1, len(abst)), 1),
    "subagent_accuracy_pct": pct("subagents"),
    "tool_choice_accuracy_pct": pct("tools"),
    "citation_accuracy_pct": pct("citations"),
    "max_llm_calls_per_case": max_calls,
    "unmasked_12_digit_number_in_outputs": leak,
}
print("\n" + "\n".join(f"{k:40s} {v}" for k, v in summary.items()))
bad = [r for r in rows if not (r["answer"] and r["subagents"] and r["tools"] and r["citations"])]
for r in bad:
    print("MISMATCH", r)
(ROOT / "eval").mkdir(exist_ok=True)
(ROOT / "eval" / "results.json").write_text(json.dumps({"summary": summary, "per_case": rows}, indent=2), encoding="utf-8")
