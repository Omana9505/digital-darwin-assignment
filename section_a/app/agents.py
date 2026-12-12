"""Sub-agents. Each agent asks the LLM (JSON in / JSON out) which tools to call, runs them through the MCP hub,
and finishes with its own result. Rules of the road:
  * the LLM reads and chooses; plain code validates tool arguments and decides (rules live in app/rules.py)
  * raw document text (may hold a full Aadhaar number) never goes to the LLM or to logs: only redact()-ed text does
  * if the model's plan leaves out evidence that a rule needs, the agent fills the gap itself and the trace says so
"""
import json

from app.heuristics import _money, classify_text, extract_fields
from app.hub import ToolError
from app.llm import LLMBudgetExceeded, LLMError, extract_json
from app.textutils import has_unmasked_aadhaar, name_tokens, norm_digits, parse_date, redact, scrub_obj

DOC_TYPES = ["id_card", "address_proof", "salary_slip", "other"]
_SYN = {"id": "id_card", "identity": "id_card", "id_proof": "id_card", "aadhaar": "id_card", "pan": "id_card",
        "address": "address_proof", "utility_bill": "address_proof", "salary": "salary_slip",
        "payslip": "salary_slip", "pay_slip": "salary_slip", "income_proof": "salary_slip"}


class AgentFailure(Exception):
    """The agent cannot continue; the orchestrator turns this into an 'abstained' answer."""


def canon_type(x):
    k = str(x).strip().lower().replace(" ", "_").replace("-", "_")
    k = _SYN.get(k, k)
    return k if k in DOC_TYPES else None


def nn(name):
    return " ".join(sorted(name_tokens(name or "")))


class Ctx:
    """Shared notes and state for one case (all agents read and write here)."""

    def __init__(self, test_id, text, as_of, llm, hub, trace):
        self.test_id, self.text, self.as_of, self.llm, self.hub, self.trace = test_id, text, as_of, llm, hub, trace
        self.case_id = None
        self.case = None
        self.case_missing = False
        self.doc_ids = None
        self.raw, self.failed_docs, self.unmasked = {}, {}, set()
        self.doc_types, self.extracted = {}, {}
        self.applicant = None
        self.history = None
        self.required = None
        self.product_missing = False
        self.name_scores, self.id_checks = {}, []
        self.notes = {}

    # -- tool results go into the shared notes
    def ingest(self, tool, args, res):
        if tool == "case_get":
            self.case, self.case_missing = (res, False) if res.get("found") else (None, True)
        elif tool == "case_docs":
            self.doc_ids = list(res.get("doc_ids", []))
        elif tool == "doc_get_text":
            self.raw[res["doc_id"]] = res["text"]
            if has_unmasked_aadhaar(res["text"]):
                self.unmasked.add(res["doc_id"])
        elif tool == "applicant_get":
            self.applicant = res if res.get("found") else None
        elif tool == "case_history":
            self.history = res.get("cases", [])
        elif tool in ("product_get", "required_docs"):
            if res.get("found"):
                self.required = res.get("required_docs", res.get("required", []))
            else:
                self.product_missing = True
        elif tool == "name_match_score":
            self.name_scores[frozenset((nn(args["name_a"]), nn(args["name_b"])))] = float(res["score"])
        elif tool == "validate_id_format":
            self.id_checks.append({"id_type": args.get("id_type"), "valid": res.get("valid")})

    def known_names(self):
        names = {nn(e["name"]) for e in self.extracted.values() if e.get("name")}
        if self.applicant:
            names.add(nn(self.applicant["name"]))
        return names

    def known_ids(self):
        return {e["id_number"] for e in self.extracted.values() if e.get("id_number")}

    def valid_args(self, tool, a):
        """Guard against invented ids/names. Returns (ok, reason, normalised_args)."""
        if not isinstance(a, dict):
            return False, "args is not an object", a
        a = dict(a)
        c = self
        if tool in ("case_get", "case_docs"):
            if str(a.get("case_id", "")).upper() != c.case_id:
                return False, "case_id is not the case being processed", a
            a["case_id"] = c.case_id
        elif tool == "doc_get_text":
            if c.doc_ids is None or a.get("doc_id") not in c.doc_ids:
                return False, "doc_id is not one of the case documents", a
        elif tool in ("applicant_get", "case_history"):
            if not c.case or a.get("applicant_id") != c.case["applicant_id"]:
                return False, "applicant_id is not the case applicant", a
        elif tool in ("product_get", "required_docs"):
            if not c.case or a.get("product_code") != c.case["product_code"]:
                return False, "product_code is not the case product", a
        elif tool == "name_match_score":
            known = c.known_names()
            if nn(a.get("name_a")) not in known or nn(a.get("name_b")) not in known:
                return False, "name is not the applicant name or a name read from the documents", a
        elif tool == "validate_id_format":
            if a.get("id_type") not in ("aadhaar", "pan") or a.get("value") not in c.known_ids() \
                    or "REDACTED" in str(a.get("value")):
                return False, "id value is not one read from the documents", a
        else:
            return False, "no argument check for this tool", a
        return True, "", a


def llm_view(results):
    """Tool results as the LLM sees them: Aadhaar redacted, long texts shortened."""
    out = []
    for r in results:
        item = {"tool": r["tool"], "args": scrub_obj(r["args"])}
        if "error" in r:
            item["error"] = r["error"][:200]
        else:
            res = json.loads(redact(json.dumps(r["result"], ensure_ascii=False)))
            if r["tool"] == "doc_get_text":
                res["text"] = redact(r["result"]["text"])[:2500]
            item["result"] = res
        out.append(item)
    return out


FORMAT = ("Reply with ONE JSON object and nothing else (no prose, no markdown).\n"
          'To call tools reply {"calls":[{"tool":"<name>","args":{...}}, ...]}  (several calls at once are fine).\n'
          "When you have what you need reply with the final JSON described in your role.")


class Agent:
    name = ""
    allowed = set()
    role = ""

    def __init__(self, ctx):
        self.ctx = ctx

    def system_prompt(self):
        tools = json.dumps(self.ctx.hub.describe(self.allowed), ensure_ascii=False)
        return f"AGENT={self.name}\n{self.role}\n\nTOOLS YOU MAY CALL: {tools}\n\n{FORMAT}"

    async def ask(self, goal, inputs, results, iteration, extra=None):
        ctx = self.ctx
        state = {"goal": goal, "inputs": inputs, "tool_results": llm_view(results), "iteration": iteration,
                 "as_of": ctx.as_of.isoformat(), **(extra or {})}
        user = json.dumps(state, ensure_ascii=False)
        for attempt in range(2):
            msg = user if attempt == 0 else user + "\n\nYour last reply was not valid JSON. Reply with exactly one JSON object and nothing else."
            try:
                reply = await ctx.llm.chat(self.system_prompt(), msg)
            except (LLMBudgetExceeded, LLMError) as e:
                ctx.trace.emit(self.name, "error", None, {"llm": str(e)}, "error: llm unavailable, using fallback")
                return None
            obj = extract_json(reply)
            if obj is not None:
                ctx.trace.emit(self.name, "plan", None, obj, "ok")
                return obj
            ctx.trace.emit(self.name, "error", None, {"llm": "reply was not valid JSON"},
                           "retry" if attempt == 0 else "error: giving up on the model")
        return None

    async def run_calls(self, calls):
        ctx, out = self.ctx, []
        if not isinstance(calls, list):
            return out
        for call in calls[:25]:
            tool = call.get("tool") if isinstance(call, dict) else None
            args = call.get("args", {}) if isinstance(call, dict) else {}
            if tool not in self.allowed:
                ctx.trace.emit(self.name, "error", tool, args, "error: tool not available to this agent")
                continue
            ok, why, args = ctx.valid_args(tool, args)
            if not ok:
                ctx.trace.emit(self.name, "error", tool, args, f"error: rejected arguments ({why})")
                continue
            out.append(await self._exec(tool, args))
        return out

    async def _exec(self, tool, args):
        try:
            res = await self.ctx.hub.call(self.ctx, self.name, tool, args)
            self.ctx.ingest(tool, args, res)
            return {"tool": tool, "args": args, "result": res}
        except ToolError as e:
            if tool == "doc_get_text":
                self.ctx.failed_docs[args["doc_id"]] = str(e)
            return {"tool": tool, "args": args, "error": str(e)}

    async def fill(self, tool, args, why):
        """Safety net: make a call the model should have asked for."""
        self.ctx.trace.emit(self.name, "plan", tool, {"gap_fill": why, "args": args}, "gap_fill")
        r = await self._exec(tool, args)
        if "error" in r:
            raise AgentFailure(f"{tool} failed: {r['error']}")
        return r


class Classifier(Agent):
    name = "classifier_agent"
    allowed = {"case_docs", "doc_get_text"}
    role = ("You are classifier_agent in a loan-document verification system for Kosh Finance (India).\n"
            "Goal: find the documents uploaded for the case (inputs.case_id), read them, and classify every document as one of:\n"
            '  "id_card" (Aadhaar, PAN, voter id, passport, driving licence), "address_proof" (utility bill, rent agreement, '
            'bank statement with address), "salary_slip" (payslip / salary slip), "other".\n'
            "Documents may mix Hindi and English. Full Aadhaar numbers appear as [REDACTED-AADHAAR].\n"
            "Work in steps: first list the case documents, then read their text, then answer.\n"
            'Final answer: {"done":true,"doc_types":{"<doc_id>":"<type>", ...}} covering every document of the case.')

    async def run(self, inputs):
        ctx, results = self.ctx, []
        for it in range(1, 4):
            d = await self.ask("List the case documents, read them and classify each one.", inputs, results, it,
                               {"failed_docs": sorted(ctx.failed_docs)})
            if d is None:
                break
            if d.get("calls"):
                results += await self.run_calls(d["calls"])
            if d.get("done") and ctx.doc_ids is not None:
                types = {k: canon_type(v) for k, v in (d.get("doc_types") or {}).items() if k in ctx.doc_ids}
                ctx.doc_types.update({k: v for k, v in types.items() if v})
                break
        # safety net: documents must have been listed and read
        if ctx.doc_ids is None:
            await self.fill("case_docs", {"case_id": ctx.case_id}, "documents of the case were not listed")
        for did in ctx.doc_ids or []:
            if did not in ctx.raw and did not in ctx.failed_docs:
                await self._gap_doc(did)
        if ctx.failed_docs:
            raise AgentFailure("document text not available for " + ", ".join(sorted(ctx.failed_docs)))
        fallback = [d for d in ctx.doc_ids if d not in ctx.doc_types]
        for d in fallback:
            ctx.doc_types[d] = classify_text(ctx.raw[d])
        if fallback:
            ctx.notes["classified_by_keywords"] = fallback
        return ctx.doc_types

    async def _gap_doc(self, did):
        self.ctx.trace.emit(self.name, "plan", "doc_get_text", {"gap_fill": "document text was not read", "args": {"doc_id": did}}, "gap_fill")
        await self._exec("doc_get_text", {"doc_id": did})


class Extractor(Agent):
    name = "extractor_agent"
    allowed = {"applicant_get", "case_get"}
    role = ("You are extractor_agent in a loan-document verification system for Kosh Finance (India).\n"
            "Goal: read each document in inputs.documents and extract, for each document id:\n"
            '  "name": the PERSON\'s full name as written in Latin letters (if the name appears in Hindi and English use the English one; '
            "not a father's name, not a company name),\n"
            '  "dob": date of birth as YYYY-MM-DD (numeric dates are day-first: 14/03/1991 is 1991-03-14),\n'
            '  "doc_date": the date of the document (bill date / issue date / statement date) as YYYY-MM-DD,\n'
            '  "monthly_income_inr": monthly income as a number in rupees: the NET pay / take-home if shown, else the gross monthly salary,\n'
            '  "id_type": "aadhaar" or "pan" or null, "id_number": the ID number exactly as shown (masked or [REDACTED-AADHAAR]) or null.\n'
            "Use null for anything that is not in the document. Never guess. Devanagari digits (०-९) are digits.\n"
            'Final answer: {"done":true,"documents":{"<doc_id>":{"name":..,"dob":..,"doc_date":..,"monthly_income_inr":..,"id_type":..,"id_number":..}, ...}}')

    async def run(self, inputs):
        ctx, results, llm_docs = self.ctx, [], None
        for it in range(1, 3):
            d = await self.ask("Extract the fields from every document.", inputs, results, it)
            if d is None:
                break
            if d.get("calls"):
                results += await self.run_calls(d["calls"])
            if d.get("done") and isinstance(d.get("documents"), dict):
                llm_docs = d["documents"]
                break
        filled = {}
        for did in ctx.doc_ids:
            heur = extract_fields(redact(ctx.raw[did]))
            got = llm_docs.get(did) if isinstance(llm_docs, dict) and isinstance(llm_docs.get(did), dict) else {}
            rec = {}
            for k in ("name", "dob", "doc_date", "monthly_income_inr", "id_type", "id_number"):
                v = self._norm(k, got.get(k))
                if v is None:
                    v = self._norm(k, heur.get(k))
                    if v is not None:
                        filled.setdefault(did, []).append(k)
                rec[k] = v
            ctx.extracted[did] = rec
        if llm_docs is None:
            ctx.notes["extracted_by_regex"] = True
        elif filled:
            ctx.notes["fields_filled_by_regex"] = filled
        return ctx.extracted

    @staticmethod
    def _norm(k, v):
        if v is None or (isinstance(v, str) and not v.strip()) or v == "null":
            return None
        if k in ("dob", "doc_date"):
            d = parse_date(v)
            return d.isoformat() if d else None
        if k == "monthly_income_inr":
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                return float(v) if v >= 0 else None
            amt = _money(str(v))
            return amt if amt is not None and amt >= 0 else None
        if k == "id_type":
            v = str(v).strip().lower()
            return v if v in ("aadhaar", "pan") else None
        return redact(norm_digits(str(v))).strip() if k == "id_number" else str(v).strip()


class Verifier(Agent):
    name = "verifier_agent"
    allowed = {"applicant_get", "case_history", "required_docs", "product_get", "name_match_score",
               "validate_id_format"}
    role = ("You are verifier_agent in a loan-document verification system for Kosh Finance (India).\n"
            "Goal: gather the evidence needed to check the case against the KYC rules:\n"
            "  K01 required document missing (needs the product's required documents),\n"
            "  K02 applicant rejected in the last 60 days (needs the applicant's case history),\n"
            "  K03 address proof older than 90 days, K04 date of birth differs between documents, K05 income below 3 x EMI (personal loans),\n"
            "  K06 name match score below 0.85 (compare the applicant's database name with the name on each document using name_match_score),\n"
            "  K07 full unmasked Aadhaar (checked by the system).\n"
            "You do not decide; you only call the tools that fetch the evidence. Use inputs.case (applicant_id, product_code) and inputs.extracted.\n"
            "Typical order: first fetch the applicant, history and required documents; then compare names.\n"
            'Final answer when you have everything: {"done":true}')

    def _pairs_missing(self):
        ctx = self.ctx
        if not ctx.applicant:
            return []
        ap, seen, out = ctx.applicant["name"], set(), []
        for e in ctx.extracted.values():
            if e.get("name") and nn(e["name"]) not in seen:
                seen.add(nn(e["name"]))
                if frozenset((nn(ap), nn(e["name"]))) not in ctx.name_scores:
                    out.append((ap, e["name"]))
        return out

    def _complete(self):
        c = self.ctx
        return c.applicant is not None and c.history is not None and c.required is not None and not self._pairs_missing()

    async def run(self, inputs):
        ctx, results = self.ctx, []
        for it in range(1, 4):
            d = await self.ask("Gather the evidence for the KYC rules.", inputs, results, it)
            if d is None:
                break
            if d.get("calls"):
                results += await self.run_calls(d["calls"])
            if self._complete() or (d.get("done") and not d.get("calls")):
                break
        c = ctx
        if c.applicant is None:
            await self.fill("applicant_get", {"applicant_id": c.case["applicant_id"]}, "applicant record was not fetched")
            if c.applicant is None:
                raise AgentFailure("applicant record not found for " + c.case["applicant_id"])
        if c.history is None:
            await self.fill("case_history", {"applicant_id": c.case["applicant_id"]}, "case history was not fetched")
        if c.required is None:
            await self.fill("required_docs", {"product_code": c.case["product_code"]}, "required documents were not fetched")
            if c.required is None:
                raise AgentFailure("product " + c.case["product_code"] + " not found")
        for a, b in self._pairs_missing():
            await self.fill("name_match_score", {"name_a": a, "name_b": b}, "name comparison with the applicant record missing")

    def facts(self):
        c = self.ctx
        ap = nn(c.applicant["name"])
        scores = [c.name_scores[frozenset((ap, nn(e["name"])))] for e in c.extracted.values()
                  if e.get("name") and frozenset((ap, nn(e["name"]))) in c.name_scores]
        return {"case_id": c.case_id, "product_code": c.case["product_code"], "emi_inr": c.case["emi_inr"],
                "required_docs": c.required, "doc_types": c.doc_types,
                "docs": {d: {k: e.get(k) for k in ("name", "dob", "doc_date", "monthly_income_inr")}
                         for d, e in c.extracted.items()},
                "history": c.history or [], "name_scores": scores, "unmasked_docs": sorted(c.unmasked)}
