import os
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

_FAULTS = {}


def maybe_fail(tool: str):
    """Test hook: KOSH_FAULT='tool:N' makes the first N calls of `tool` raise (to test retries)."""
    spec = os.environ.get("KOSH_FAULT", "")
    for part in filter(None, spec.split(",")):
        name, _, n = part.partition(":")
        if name == tool:
            _FAULTS[tool] = _FAULTS.get(tool, 0) + 1
            if _FAULTS[tool] <= int(n or 1):
                raise RuntimeError(f"injected fault in {tool}")


def db():
    path = os.environ.get("DATA_DB") or str(ROOT / "data" / "kosh.db")
    con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def docs_dir() -> Path:
    return Path(os.environ.get("DOCS_DIR") or ROOT / "data" / "docs")


def csv_list(s):
    return [x.strip() for x in (s or "").split(",") if x.strip()]
