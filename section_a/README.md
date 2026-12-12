# Section A – Multi-agent loan-document verification (Kosh Finance, made up)

An orchestrator plus three sub-agents check the documents of a loan case against rules K01–K07 and answer
`approve`, `reject` or `escalate` (or say it cannot / needs a question). Tools are three **MCP servers (stdio)** that I wrote.
The LLM reads and chooses; plain Python validates and decides.

## Quick start

```bash
pip install -r requirements.txt          # Python 3.11+ (tested on 3.12); mcp==2.3.0
cp .env.example .env                     # then fill LLM_BASE_URL / LLM_API_KEY / LLM_MODEL
make eval                                # runs the 20 test cases and prints the five metrics
make test                                # 17 unit + robustness tests (offline mock LLM)
python -m app.run --input data/cases.jsonl --output out/     # same as `make run`
```
No `make` (Windows)? Run `python scripts/make_data.py` (optional, data is committed), then
`python -m app.run --input data/cases.jsonl --output out` and `python eval/run_eval.py out`.

Any OpenAI-compatible endpoint works (OpenAI, Ollama `http://localhost:11434/v1`, vLLM, ...). With `LLM_BASE_URL` empty
or `mock`, an **offline mock LLM** is used. It exists only to test the pipeline without a model (see "Honest results").

`sample_out/` is a committed example run (made with the mock LLM). Outputs: `out/results.jsonl` (one line per case: `case_id, status, final_answer, citations`),
`out/traces/<case_id>.jsonl`, `out/notes/<case_id>.json` (the shared notes), `out/mcp_servers.log`.

## How it works

```
request ──► orchestrator ──► case_get ─┬─ not found ──► abstained
   (1 LLM call: plan)                  │
                                       ▼
        delegate(JSON {from,to,goal,inputs})
   classifier_agent ──► extractor_agent ──► verifier_agent ──► rules.py ──► answer
   case_docs, doc_get_text   (reads text)    applicant_get, case_history,      K01-K07
                                              required_docs, name_match_score
```
* **Orchestrator** reads the request (Hindi/English), finds the case id, asks for clarification if there is none or
  several, looks the case up, delegates, applies the rules and writes the answer.
* **classifier_agent** lists the case documents, reads them, labels each `id_card | address_proof | salary_slip | other`.
* **extractor_agent** reads name, date of birth, document date and income (normalised: dates → `YYYY-MM-DD`, Devanagari digits → digits).
* **verifier_agent** fetches the evidence (applicant record, history, required documents, name scores). It does not decide.
* **Agent protocol.** Each agent loop is: send the LLM a JSON state → get one JSON object back (`{"calls":[...]}` or a final
  answer) → run the calls through the MCP hub → repeat. Delegation messages are JSON `{from,to,goal,inputs}`.
  The shared notes are one `Ctx` object per case (saved to `out/notes/`).
* **LLM budget: at most 10 calls per case** (a counter that raises when exceeded). Normal case: orchestrator 1 + classifier 3
  (list, read, classify) + extractor 1 + verifier 2 = **7**. The other 3 pay for one retry after an invalid JSON reply.
  Out of calls or no usable reply → the agent falls back to keyword/regex code, and the trace says so.

### Safety nets (what "the LLM chooses" does *not* mean)
* **Argument guards.** A tool call is rejected (trace: `error: rejected arguments`) if it uses an id or name that is not the case's.
  This stops invented case/applicant/document ids and invented names reaching the tools.
* **Gap-fill.** If the model's plan leaves out evidence a rule needs, the agent makes that call itself; the trace marks it
  `status: "gap_fill"`. So a weak model can cost extra steps but not a silently wrong decision.
* **Regex fill.** A field the LLM returned as null is filled by regex only when the document has a labelled value.

## MCP servers (`servers/`, started over stdio by `app/hub.py`)

| Server | Tools |
|---|---|
| `doc_store` | `case_docs(case_id)`, `doc_get_text(doc_id)`, `product_get(product_code)` |
| `case_db` | `applicant_get(applicant_id)`, `case_get(case_id)`, `case_history(applicant_id)` |
| `kyc_rules` | `validate_id_format(id_type, value)`, `name_match_score(name_a, name_b)`, `required_docs(product_code, present_doc_types)` |

Env: `DATA_DB` (SQLite, opened read-only), `DOCS_DIR` (`<doc_id>.txt`). Tables: `applicants, cases, products, documents`.

## Rules (all windows counted back from `as_of`, `app/rules.py`)

| Code | Rule | Computed by |
|---|---|---|
| K01 | required document missing | `required_docs` tool + classified types |
| K02 | applicant rejected in the last 60 days (inclusive, other cases only) | `case_history` + `as_of` |
| K03 | newest address proof older than 90 days (strictly more) | extracted document date + `as_of` |
| K04 | date of birth differs between documents | extracted dates |
| K05 | personal loan (PL): income < 3 × EMI | extracted income + `case.emi_inr` |
| K06 | name match score < 0.85 (applicant record vs each document) | `name_match_score` tool |
| K07 | full unmasked 12-digit Aadhaar in a document | code scan of the raw text |

Decision: any of K04–K07 → `reject`; otherwise any of K01–K03 → `escalate`; otherwise `approve`. Every applicable code is listed.

**Choices I made where the text left room** (change in `app/rules.py` if the company means otherwise):
income = *net* pay if shown, else gross; "60 days" includes day 60 and "90 days" excludes day 90; a rejection dated after `as_of` is ignored;
K05 applies to `PL` only; if a PL salary slip exists but income cannot be read, the system **abstains** instead of guessing;
K06 compares the applicant record with each document; the `extracted` block takes name/dob from the ID card first.

## Statuses
`answered` (decision given), `abstained` (case not found, document text unavailable after 3 attempts, income unreadable,
a tool keeps failing), `needs_clarification` (no case id, or more than one). Abstained/clarification answers have `decision: null`
and the reason or question in `officer_note`.

## Failure handling
Every tool call: up to 3 attempts (1 + 2 retries), 30 s timeout, a connection problem restarts that MCP server.
Every attempt is in the trace. A failing case becomes `abstained`; an unexpected exception is caught per case, so the run always finishes.
Tested in `tests/test_pipeline.py`: flaky model output, a 2-call LLM budget, a model inventing ids, a transient and a permanent tool failure.

## Aadhaar privacy (K07)
Raw text is read by code only. Before any text goes to the LLM, full 12-digit Aadhaar numbers become `[REDACTED-AADHAAR]`;
traces, notes and results pass through `scrub()` which removes any 12-digit run. `make eval` and a test check no output contains one.
A 12-digit *consumer/account/UAN* number is not treated as Aadhaar (it sits on a line with such a word).

## Trace format (`out/traces/<case_id>.jsonl`)
`{"step","agent","event","tool","args","status","latency_ms"}` with event in `plan, delegate, tool_call, tool_result, final, error`.
Sub-agent `plan` events hold the tool calls the model chose; `tool_result.args` holds a short result summary; `final.args` holds
the status, decision, number of LLM calls and the model name.

## Data (`scripts/make_data.py`, seed 7, all made up)
SQLite `data/kosh.db`: 220 applicants, 260 cases, 3 products, 44 document rows (**527 rows**); **43** text documents in
`data/docs/` (English and Hindi/English, several date formats, one with Devanagari digits, one with a 12-digit bill number).
`data/cases.jsonl` = the 20 test cases; `eval/expected.jsonl` = the answers I computed from how the data was built.

## Honest results (`make eval`, `eval/results.json`)

| Metric | Value (offline mock LLM) |
|---|---|
| answer accuracy | 100 % |
| correct abstention / clarification | 100 % |
| sub-agent accuracy | 100 % |
| tool-choice accuracy | 100 % |
| citation accuracy | 100 % |
| max LLM calls per case | 7 |

**Read this carefully:** these numbers come from the *mock* LLM, which uses the same regex heuristics as the fallback code, and from
data I generated myself. They prove the pipeline, the MCP plumbing, the rules, the abstention logic and the failure handling work.
They do **not** show how a real model reads real documents. **TODO: run `make eval` with a real model and paste its numbers here.**

## Known limitations
* Document layouts of the company's own data are unknown; the LLM does the extraction and my regex is only a fallback for labelled
  `Label: value` lines.
* Case ids are recognised as `C` + 3–6 digits (like `C0042`) or as an id the model quotes verbatim from the request.
* The plan from the orchestrator is logged, but all three sub-agents always run (all are needed for a decision).
* Name matching is a string-similarity score; Hindi-script names are not transliterated.
