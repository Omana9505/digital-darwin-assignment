import asyncio
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("DATA_DB", str(ROOT / "data" / "kosh.db"))
os.environ.setdefault("DOCS_DIR", str(ROOT / "data" / "docs"))
os.environ["LLM_BASE_URL"] = "mock"          # tests never call a real model


def run_cases(tmp_path, tests=None, mutate=None):
    """Run the committed test cases (optionally only some of them) and return {test_id: result}."""
    from app.hub import Hub
    from app.orchestrator import process
    cases = [json.loads(x) for x in (ROOT / "data" / "cases.jsonl").read_text(encoding="utf-8").splitlines()]
    if tests:
        cases = [c for c in cases if c["case_id"] in tests]

    async def go():
        hub = Hub()
        await hub.start()
        try:
            return {c["case_id"]: await process(hub, c, str(tmp_path)) for c in cases}
        finally:
            await hub.stop()
    return asyncio.run(go())


def trace_of(tmp_path, tid):
    p = Path(tmp_path) / "traces" / f"{tid}.jsonl"
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
