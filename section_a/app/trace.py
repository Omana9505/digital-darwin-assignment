"""Per-case trace: one JSON object per step with step, agent, event, tool, args, status, latency_ms."""
import json

from app.textutils import scrub_obj

EVENTS = ("plan", "delegate", "tool_call", "tool_result", "final", "error")


def clip(o, n=300):
    if isinstance(o, str):
        return o if len(o) <= n else o[:n] + "..."
    if isinstance(o, dict):
        return {k: clip(v, n) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clip(v, n) for v in list(o)[:30]]
    return o


class Trace:
    def __init__(self):
        self.rows, self.step = [], 0

    def emit(self, agent, event, tool=None, args=None, status="ok", latency_ms=0):
        assert event in EVENTS, event
        self.step += 1
        self.rows.append({"step": self.step, "agent": agent, "event": event, "tool": tool,
                          "args": clip(scrub_obj(args if args is not None else {})), "status": status,
                          "latency_ms": int(latency_ms)})

    def write(self, path):
        with open(path, "w", encoding="utf-8") as f:
            for r in self.rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
