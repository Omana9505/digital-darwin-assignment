"""MCP client hub: starts the three stdio servers, lists their tools, calls tools with retries and tracing."""
import asyncio
import json
import os
import sys
import time
from contextlib import AsyncExitStack
from pathlib import Path

from mcp import ClientSession, StdioServerParameters, stdio_client

ROOT = Path(__file__).resolve().parent.parent
SERVERS = {"doc_store": "doc_store.py", "case_db": "case_db.py", "kyc_rules": "kyc_rules.py"}
MAX_ATTEMPTS = 3          # 1 try + 2 retries
CALL_TIMEOUT = 30.0


class ToolError(Exception):
    pass


def summarize(tool, result):
    if tool == "doc_get_text":
        return {"doc_id": result.get("doc_id"), "chars": len(result.get("text", ""))}
    return {"result": json.dumps(result, ensure_ascii=False)[:280]}


class Hub:
    def __init__(self):
        self.stacks, self.sessions, self.catalog = {}, {}, {}

    async def _start_one(self, name):
        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        params = StdioServerParameters(command=sys.executable, args=[str(ROOT / "servers" / SERVERS[name])],
                                       env=env, cwd=str(ROOT))
        stack = AsyncExitStack()
        log = stack.enter_context(open(os.environ.get("MCP_LOG", os.devnull), "a"))   # server stderr goes here
        r, w = await stack.enter_async_context(stdio_client(params, errlog=log))
        sess = await stack.enter_async_context(ClientSession(r, w))
        await sess.initialize()
        tools = await sess.list_tools()
        for t in tools.tools:
            props = (t.input_schema or {}).get("properties", {})
            self.catalog[t.name] = {"server": name, "description": (t.description or "").strip(),
                                    "params": {k: v.get("type", "any") for k, v in props.items()},
                                    "required": (t.input_schema or {}).get("required", [])}
        self.stacks[name], self.sessions[name] = stack, sess

    async def start(self):
        for name in SERVERS:
            await self._start_one(name)

    async def _restart(self, name):
        try:
            await self.stacks[name].aclose()
        except BaseException:
            pass
        await self._start_one(name)

    async def stop(self):
        for name, stack in list(self.stacks.items()):
            try:
                await stack.aclose()
            except BaseException:
                pass

    def describe(self, allowed):
        return [{"tool": n, "description": c["description"], "args": c["params"], "required": c["required"]}
                for n, c in self.catalog.items() if n in allowed]

    async def call(self, ctx, agent, tool, args):
        """Call a tool with up to 3 attempts. Every attempt is traced. Raises ToolError if all attempts fail."""
        spec = self.catalog.get(tool)
        if spec is None:
            ctx.trace.emit(agent, "error", tool, args, "error: unknown tool")
            raise ToolError(f"unknown tool {tool}")
        server, last = spec["server"], ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            ctx.trace.emit(agent, "tool_call", tool, args, "ok" if attempt == 1 else f"retry {attempt - 1}")
            t0, connection_problem = time.monotonic(), False
            try:
                res = await asyncio.wait_for(self.sessions[server].call_tool(tool, args), CALL_TIMEOUT)
                text = res.content[0].text if res.content else "{}"
                if res.is_error:
                    raise ToolError(text or "tool reported an error")
                data = json.loads(text)
                ctx.trace.emit(agent, "tool_result", tool, summarize(tool, data), "ok", (time.monotonic() - t0) * 1000)
                return data
            except ToolError as e:
                last = str(e)
            except Exception as e:  # timeout, broken pipe, bad JSON ...
                last, connection_problem = f"{type(e).__name__}: {e}", True
            ctx.trace.emit(agent, "tool_result", tool, {"error": last[:200]}, "error", (time.monotonic() - t0) * 1000)
            if attempt < MAX_ATTEMPTS:
                await asyncio.sleep(0.3 * attempt)
                if connection_problem:
                    try:
                        await self._restart(server)
                    except BaseException as e:
                        last = f"restart failed: {e}"
        raise ToolError(f"{tool} failed after {MAX_ATTEMPTS} attempts: {last}")
