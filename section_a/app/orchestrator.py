"""Orchestrator: reads the request, plans, delegates to the three sub-agents (JSON messages), applies the rules and
writes the answer. Never raises: every failure becomes an 'abstained' answer with a reason."""
import json
import os
import re

from app.agents import AgentFailure, Agent, Classifier, Ctx, Extractor, Verifier
from app.llm import LLM
from app.rules import REASON_TEXT, evaluate
from app.textutils import parse_as_of, redact, scrub, scrub_obj, words
from app.trace import Trace

CASE_RE = re.compile(r"\bC\d{3,6}\b", re.I)
MAX_LLM_CALLS = 10


class Orchestrator(Agent):
    name = "orchestrator"
    allowed = {"case_get"}
    role = ("You are the orchestrator of a loan-document verification system for Kosh Finance (India). "
            "You receive one request from a loan officer (it may mix Hindi and English).\n"
            "Decide what to do. Final answer fields:\n"
            '  "intent": "decide_case" if the request asks to check/verify/decide ONE loan case, otherwise "clarify",\n'
            '  "case_id": the loan case id written in the request (like C0042) or null. Never invent one,\n'
            '  "question": if intent is "clarify", one short question for the officer, else null,\n'
            '  "plan": sub-agents to run in order, from ["classifier_agent","extractor_agent","verifier_agent"],\n'
            '  "lookups": tool calls to make first, for example [{"tool":"case_get","args":{"case_id":"C0042"}}].\n'
            "Sub-agents: classifier_agent finds and classifies the case documents; extractor_agent reads name, date of birth "
            "and income from them; verifier_agent fetches the evidence for the KYC rules.\n"
            'Reply with the final JSON directly, e.g. {"intent":"decide_case","case_id":"C0042","question":null,'
            '"plan":["classifier_agent","extractor_agent","verifier_agent"],"lookups":[{"tool":"case_get","args":{"case_id":"C0042"}}]}')

    async def run(self):
        ctx = self.ctx
        plan = await self.ask("Read the request and make a plan.",
                              {"request": {"text": ctx.text, "as_of": ctx.as_of.isoformat()}}, [], 1) or {}
        ids = {m.upper() for m in CASE_RE.findall(ctx.text)}
        llm_id = plan.get("case_id")
        if isinstance(llm_id, str) and llm_id.strip() and llm_id.strip().lower() in ctx.text.lower():
            ids.add(llm_id.strip().upper())
        if len(ids) != 1:
            q = plan.get("question") if plan.get("intent") == "clarify" and isinstance(plan.get("question"), str) else None
            if not q:
                q = ("Which loan case should I check? Please give one case id such as C0042." if not ids else
                     "The request mentions several cases (" + ", ".join(sorted(ids)) + "). Which single case should I check?")
            return self.answer(None, "needs_clarification", q, question=q)
        ctx.case_id = next(iter(ids))

        # lookup of the case (the model's own lookups first; the orchestrator completes them if needed)
        results = await self.run_calls(plan.get("lookups") if isinstance(plan.get("lookups"), list) else [])
        if any("error" in r for r in results if r["tool"] == "case_get"):
            raise AgentFailure(f"case lookup failed for {ctx.case_id}")
        if ctx.case is None and not ctx.case_missing:
            await self.fill("case_get", {"case_id": ctx.case_id}, "the case was not looked up")
        if ctx.case_missing:
            return self.answer(None, "abstained", f"Case {ctx.case_id} was not found in the case database, so I cannot decide it.")
        case = ctx.case
        base = {"case_id": ctx.case_id, "applicant_id": case["applicant_id"], "product_code": case["product_code"],
                "emi_inr": case["emi_inr"]}

        await self.delegate("classifier_agent", "Find, read and classify the documents of the case.", base)
        await Classifier(ctx).run(base)

        if ctx.doc_ids:
            docs = {d: {"type": ctx.doc_types[d], "text": redact(ctx.raw[d])[:2500]} for d in ctx.doc_ids}
            await self.delegate("extractor_agent", "Extract name, date of birth, document date and income from each document.",
                                {"doc_types": ctx.doc_types})
            await Extractor(ctx).run({"documents": docs})

        v = Verifier(ctx)
        await self.delegate("verifier_agent", "Gather the evidence for rules K01-K07.",
                            {"case": base, "doc_types": ctx.doc_types})
        await v.run({"case": base, "doc_types": ctx.doc_types, "extracted": ctx.extracted})

        r = evaluate(v.facts(), ctx.as_of)
        if r["unresolved"]:
            return self.answer(None, "abstained", "Cannot decide: " + "; ".join(r["unresolved"]) + ".")
        return self.answer(r, "answered")

    async def delegate(self, to, goal, inputs):
        self.ctx.trace.emit(self.name, "delegate", None, {"from": self.name, "to": to, "goal": goal, "inputs": inputs})

    # ---------------------------------------------------------------- answer building
    def extracted_summary(self):
        c = self.ctx
        order = sorted(c.extracted, key=lambda d: 0 if c.doc_types.get(d) == "id_card" else 1)

        def first(key):
            return next((c.extracted[d][key] for d in order if c.extracted[d].get(key)), None)
        incomes = [c.extracted[d]["monthly_income_inr"] for d in order
                   if c.doc_types.get(d) == "salary_slip" and c.extracted[d].get("monthly_income_inr") is not None]
        return {"name": first("name"), "dob": first("dob"), "monthly_income_inr": min(incomes) if incomes else None}

    def answer(self, r, status, note=None, question=None):
        c = self.ctx
        cited = sorted(d for d in c.raw)
        citations = cited + ([f"cases:{c.case_id}"] if c.case else [])
        if r is None:
            fa = {"decision": None, "reason_codes": [], "doc_types": dict(c.doc_types),
                  "extracted": {"name": None, "dob": None, "monthly_income_inr": None}, "missing_docs": [],
                  "officer_note": words(scrub(note or ""), 100)}
            if question:
                fa["question"] = question
        else:
            fa = {"decision": r["decision"], "reason_codes": r["codes"], "doc_types": dict(c.doc_types),
                  "extracted": self.extracted_summary(), "missing_docs": r["missing_docs"],
                  "officer_note": words(scrub(self.note(r, cited)), 100)}
        return {"status": status, "final_answer": scrub_obj(fa), "citations": citations}

    def note(self, r, cited):
        cid = self.ctx.case_id
        s = f"{r['decision'].capitalize()} for case {cid}."
        if r["codes"]:
            s += " Issues: " + "; ".join(f"{k} ({REASON_TEXT[k]})" for k in r["codes"]) + "."
        else:
            s += " No rule issues found."
        if r["missing_docs"]:
            s += " Missing documents: " + ", ".join(r["missing_docs"]) + "."
        return s + " Based on documents " + ", ".join(cited) + "."


async def process(hub, case, out_dir):
    """Process one input line; always returns a result dict."""
    test_id = case.get("case_id", "unknown")
    inp = case.get("input") or {}
    trace, llm = Trace(), LLM(MAX_LLM_CALLS)
    ctx = Ctx(test_id, str(inp.get("text", "")), parse_as_of(inp.get("as_of")), llm, hub, trace)
    orch = Orchestrator(ctx)
    try:
        res = await orch.run()
    except AgentFailure as e:
        trace.emit("orchestrator", "error", None, {"reason": str(e)}, "error: abstaining")
        res = orch.answer(None, "abstained", f"Cannot decide: {e}.")
    except Exception as e:  # never crash the run
        trace.emit("orchestrator", "error", None, {"exception": f"{type(e).__name__}: {e}"[:300]}, "error: abstaining")
        res = orch.answer(None, "abstained", "Cannot decide: an internal error occurred while processing this case.")
    fa = res["final_answer"]
    trace.emit("orchestrator", "final", None, {"status": res["status"], "decision": fa["decision"],
                                               "reason_codes": fa["reason_codes"], "llm_calls": llm.calls,
                                               "llm": llm.name, "citations": res["citations"]}, "ok")
    os.makedirs(os.path.join(out_dir, "traces"), exist_ok=True)
    os.makedirs(os.path.join(out_dir, "notes"), exist_ok=True)
    trace.write(os.path.join(out_dir, "traces", f"{test_id}.jsonl"))
    notes = {"case_id": ctx.case_id, "doc_types": ctx.doc_types, "extracted": ctx.extracted,
             "unmasked_aadhaar_docs": sorted(ctx.unmasked), "name_scores": {" | ".join(sorted(k)): v for k, v in ctx.name_scores.items()},
             "id_format_checks": ctx.id_checks, "failed_docs": ctx.failed_docs, **ctx.notes}
    with open(os.path.join(out_dir, "notes", f"{test_id}.json"), "w", encoding="utf-8") as f:
        json.dump(scrub_obj(notes), f, ensure_ascii=False, indent=2)
    return {"case_id": test_id, **res}
