"""CLI:  python -m app.run --input data/cases.jsonl --output out/
Writes out/results.jsonl, out/traces/<case_id>.jsonl and out/notes/<case_id>.json."""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_env():
    """Read .env (KEY=VALUE lines) without overriding variables that are already set."""
    p = ROOT / ".env"
    if p.is_file():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


async def amain(args):
    from app.hub import Hub
    from app.orchestrator import process
    from app.textutils import scrub_obj
    os.environ.setdefault("DATA_DB", str(ROOT / "data" / "kosh.db"))
    os.environ.setdefault("DOCS_DIR", str(ROOT / "data" / "docs"))
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    os.environ["MCP_LOG"] = str(out / "mcp_servers.log")
    cases = []
    with open(args.input, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    cases.append(json.loads(line))
                except json.JSONDecodeError:
                    cases.append({"case_id": f"bad-line-{i}", "input": {"text": ""}})
    hub = Hub()
    await hub.start()
    n_ok = 0
    try:
        with open(out / "results.jsonl", "w", encoding="utf-8") as rf:
            for case in cases:
                try:
                    res = await process(hub, case, str(out))
                except Exception as e:  # last-resort guard: one case never stops the run
                    res = {"case_id": case.get("case_id", "unknown"), "status": "abstained",
                           "final_answer": {"decision": None, "reason_codes": [], "doc_types": {},
                                            "extracted": {"name": None, "dob": None, "monthly_income_inr": None},
                                            "missing_docs": [], "officer_note": f"Cannot decide: internal error ({type(e).__name__})."},
                           "citations": []}
                rf.write(json.dumps(scrub_obj(res), ensure_ascii=False) + "\n")
                rf.flush()
                n_ok += 1
                print(f"[{n_ok}/{len(cases)}] {res['case_id']}: {res['status']}"
                      + (f" -> {res['final_answer']['decision']} {res['final_answer']['reason_codes']}" if res["status"] == "answered" else ""),
                      flush=True)
    finally:
        await hub.stop()


def main():
    load_env()
    sys.path.insert(0, str(ROOT))
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    asyncio.run(amain(ap.parse_args()))


if __name__ == "__main__":
    main()
