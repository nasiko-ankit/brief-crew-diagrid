"""Hermetic fakes: a respx-mocked MCP gateway (with an in-memory workspace) and a respx-mocked
OpenAI endpoint, driven through the real NasikoMcpClient and AsyncOpenAI so headers are on the wire.

The crew runs for real: Diagrid's `agent_workflow`, our two activities, the CrewAI tools, each
activity in a worker thread with its own event loop and its own clients (inline.py), as on Catalyst.
"""

from __future__ import annotations

import base64
import json
from typing import NamedTuple

import httpx
from openai import AsyncOpenAI

import crew
import nasiko_mcp as m
from activities import ACTIVITIES, TOOL_ACTIVITY
from inline import InlineRunner
from job import BriefAgent, Request
from recovery import COMPLETED
from store import MEMORY

LLM_BASE = "http://llm.test/v1"
LLM_URL = f"{LLM_BASE}/chat/completions"
GATEWAY_URL = "http://gateway.test/api/mcp"
DOWNLOAD_BASE = "http://files.test/download/"
TP = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01"
TODAY = "2026-12-06"
FIRECRAWL, WORKSPACE = "abcd1234", "9f8e7d6c"

URL_A = "https://news.example.com/nvidia-blackwell"
URL_B = "https://wire.example.org/nvidia-earnings"
URL_C = "https://blog.example.net/nvidia-roadmap"
SEARCH_RESULT = json.dumps({"web": [
    {"title": "Nvidia ships Blackwell Ultra", "url": URL_A, "description": "Shipping now."},
    {"title": "Nvidia earnings beat", "url": URL_B, "description": "Record quarter."},
    {"title": "Nvidia roadmap 2027", "url": URL_C, "description": "Rubin next."},
]})
PAGE = "# Blackwell Ultra\n\nNvidia began shipping Blackwell Ultra to cloud providers this week. " * 3

PLAN = json.dumps({"query": "Nvidia AI chip news this week", "topic": "Nvidia AI chips"})
SHORTLIST = json.dumps({"picks": [{"n": 1, "why": "Primary news"}, {"n": 2, "why": "Numbers"},
                                  {"n": 3, "why": "What is next"}]})
BRIEF = "# Nvidia ships Blackwell Ultra\n\n- Shipping to cloud providers this week.\n\nSource: " + URL_A

PART_ONE_TOOLS = ["plan_search", "search_web", "shortlist_sources"]
PART_TWO_TOOLS = ["read_source", "write_brief", "add_to_graph", "save_brief"]
STOPPED = "The job stopped."


class _RpcError(NamedTuple):
    code: int
    message: str
    data: dict


class FakeGateway:
    """Answers tools/list and tools/call; keeps workspace files (with versions) in memory.

    `ask` names tools under an `ask` rule: a call to one answers TOOL_ASK (nothing runs) until
    `approve()` (the next call of each runs). `foreign` holds paths another agent wrote: this agent
    may read them, not overwrite them."""

    def __init__(self, listed: tuple[str, ...] | None = None, ask: tuple[str, ...] = (),
                 hitl_id: str | None = "hitl-1"):
        self.listed = listed or (f"{FIRECRAWL}__firecrawl_search", f"{FIRECRAWL}__firecrawl_scrape",
                                 f"{WORKSPACE}__read_file", f"{WORKSPACE}__save_file")
        self.calls: list[tuple[str, dict]] = []
        self.traceparents: list[str | None] = []
        self.files: dict[str, list[bytes]] = {}
        self.ask = set(ask)
        self.hitl_id = hitl_id
        self.approved = False
        self.asked: list[str] = []
        self.foreign: set[str] = set()

    def approve(self) -> None:
        self.approved = True

    def respond(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.traceparents.append(request.headers.get("traceparent"))
        if body["method"] == "tools/list":
            return _rpc({"tools": [{"name": n, "description": n, "inputSchema": {"type": "object"}}
                                   for n in self.listed]})
        name, args = body["params"]["name"], body["params"].get("arguments") or {}
        self.calls.append((name, args))
        result = self._call(name, args)
        if isinstance(result, _RpcError):
            return httpx.Response(200, json={"jsonrpc": "2.0", "id": body.get("id", "x"), "error": result._asdict()})
        return _rpc(result)

    def _call(self, name: str, args: dict) -> dict:
        plain = name.split("__")[-1]
        if plain in self.ask and not self.approved:
            self.asked.append(plain)
            data = {"hitl_request_id": self.hitl_id} if self.hitl_id else {}
            return _RpcError(-32001, f"Tool '{plain}' requires approval", data)
        if plain == "nasiko_search_tools":
            return _text(" ".join(f"{WORKSPACE}__{t}" for t in ("read_file", "save_file")))
        if plain == "nasiko_call_tool":
            return self._call(args["name"], args.get("arguments") or {})
        if plain == "firecrawl_search":
            return _text(SEARCH_RESULT)
        if plain == "firecrawl_scrape":
            return _text(json.dumps({"markdown": PAGE}))
        if plain == "read_file":
            versions = self.files.get(args["path"])
            if not versions:
                return {"content": [{"type": "text", "text": "no such file"}], "isError": True}
            n = len(versions)
            if args["path"].endswith(".md"):  # small text comes back inline, as the platform does
                body = versions[-1].decode()
                return {"content": [{"type": "text", "text": body}], "isError": False,
                        "structuredContent": {"path": args["path"], "version": n, "content": body}}
            return {"content": [{"type": "text", "text": "too large to inline"}], "isError": False,
                    "structuredContent": {"path": args["path"], "url": f"{DOWNLOAD_BASE}{args['path']}?v={n}",
                                          "version": n}}
        if plain == "save_file":
            if args["path"] in self.foreign:
                return {"content": [{"type": "text", "text": "permission denied: this file was written by "
                                     "another agent"}], "isError": True}
            data = (base64.b64decode(args["content"]) if args.get("encoding") == "base64"
                    else args["content"].encode())
            self.files.setdefault(args["path"], []).append(data)
            return {"content": [{"type": "text", "text": "saved"}], "isError": False,
                    "structuredContent": {"path": args["path"], "version": len(self.files[args["path"]])}}
        raise AssertionError(f"unexpected tool {name}")

    def download(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path.removeprefix("/download/")
        return httpx.Response(200, content=self.files[path][-1])

    def count(self, plain: str) -> int:
        return sum(1 for name, args in self.calls
                   if name.split("__")[-1] == plain
                   or (name.split("__")[-1] == "nasiko_call_tool" and args["name"].split("__")[-1] == plain))


class FakeLlm:
    """The LLM router. A request offering tools is a conductor turn: it is answered with the next
    tool call from `conductor` (or a closing line once that runs out or no tools are offered). Any
    other request is a step's own model call, answered from `steps` in order."""

    def __init__(self, steps: list[str], conductor: list[str] | None = None):
        self.steps = list(steps)
        self.conductor = list(PART_ONE_TOOLS + PART_TWO_TOOLS if conductor is None else conductor)
        self.requests: list[httpx.Request] = []
        self.conductor_requests: list[dict] = []

    def respond(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        body = json.loads(request.content)
        if "tools" in body or _is_conductor(body):
            self.conductor_requests.append(body)
            if "tools" in body and self.conductor:
                return tool_call(self.conductor.pop(0), len(self.conductor_requests))
            return completion(STOPPED)
        return completion(self.steps.pop(0))


def _is_conductor(body: dict) -> bool:
    return any("Research brief conductor" in (m.get("content") or "") for m in body["messages"])


def _rpc(result: dict) -> httpx.Response:
    return httpx.Response(200, json={"jsonrpc": "2.0", "id": "x", "result": result})


def _text(text: str) -> dict:
    return {"content": [{"type": "text", "text": text}], "isError": False}


def completion(content: str) -> httpx.Response:
    return httpx.Response(200, json={
        "id": "c", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": content}}],
    })


def tool_call(name: str, n: int) -> httpx.Response:
    call = {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": "{}"}}
    return httpx.Response(200, json={
        "id": "c", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "tool_calls",
                     "message": {"role": "assistant", "content": None, "tool_calls": [call]}}],
    })


def llm() -> AsyncOpenAI:
    return AsyncOpenAI(base_url=LLM_BASE, api_key="test-key", max_retries=0, http_client=httpx.AsyncClient())


def gateway() -> m.NasikoMcpClient:
    return m.NasikoMcpClient(m.GatewayConfig(url=GATEWAY_URL, token="gw-token"), http=httpx.AsyncClient())


def make_clients():
    return llm(), gateway(), MEMORY


def request(traceparent: str = TP) -> Request:
    return Request(kv=MEMORY, traceparent=traceparent, model="test-model", today=TODAY)


def mock_platform(router, fake_gateway: FakeGateway, fake_llm: FakeLlm) -> None:
    router.post(GATEWAY_URL).mock(side_effect=fake_gateway.respond)
    router.post(LLM_URL).mock(side_effect=fake_llm.respond)
    router.get(url__startswith=DOWNLOAD_BASE).mock(side_effect=fake_gateway.download)


def conductor() -> object:
    return crew.build_agent("test-model")


def brief_agent(runner: InlineRunner | None = None) -> BriefAgent:
    return BriefAgent(runner or InlineRunner(conductor()))


class LostReplyRunner(InlineRunner):
    """Runs each part to its end, as Catalyst does on the replacement pod; with `lose_reply` its
    caller never hears back, as when the pod is killed before it could answer."""

    def __init__(self, agent=None, lose_reply: bool = True, **kwargs):
        super().__init__(agent or conductor(), **kwargs)
        self.lose_reply = lose_reply
        self.finished: set[str] = set()

    async def run(self, part, run_id):
        status = await super().run(part, run_id)
        self.finished.add(run_id)
        if self.lose_reply:
            raise ConnectionError("the pod was killed before it could answer")
        return status

    async def recover(self, run_id):
        return COMPLETED if run_id in self.finished else "gone"


def replaying_activities(tool: str) -> dict:
    """The activity table, except that `tool`'s activity runs twice with the same context: what
    Catalyst does when a tool finished but the pod died before its completion was recorded."""
    execute = ACTIVITIES[TOOL_ACTIVITY]

    def execute_twice(ctx, input_data):
        result = execute(ctx, input_data)
        if input_data["tool_call"]["name"] == tool:
            result = execute(ctx, input_data)
        return result

    return {**ACTIVITIES, TOOL_ACTIVITY: execute_twice}
