"""The MCP tools one step uses, found by their plain name and every call recorded.

The gateway lists tools under a full name with a server prefix (`1a2b3c4d__firecrawl_search`), so
a step asks for `firecrawl_search` and the toolbox finds the full name in `tools/list`. With the
gateway's semantic tool search on, the listing holds only the tools closest to the user's request
plus the meta-tools; a tool missing from it is looked up with `nasiko_search_tools` and called
through `nasiko_call_tool`.

Every tool call is recorded as `mcp:<plain name>` (the lookup too), so the ledger shows exactly
what each step called.

A tool under a Nasiko `ask` rule answers TOOL_ASK: nothing ran, and the gateway recorded a
tool-approval request. That raises `ApprovalNeeded` (a ToolProblem the step runner turns into a
pause, not a failure): the turn pauses with the request id, and once the human approves, the same
call is made again and the gateway lets it through (see steps.run_tool_step).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from nasiko_mcp import (
    ApprovalPending,
    AuthorizationRequired,
    McpGatewayError,
    NasikoMcpClient,
    ToolDenied,
    ToolOk,
)

SEARCH_META = "nasiko_search_tools"
CALL_META = "nasiko_call_tool"


class ToolProblem(Exception):
    """A tool could not be found or did not run (refused, needs sign-in, errored)."""


class ApprovalNeeded(ToolProblem):
    """The tool is under an `ask` rule: nothing ran, a human must approve it first."""

    def __init__(self, tool: str, pending: ApprovalPending):
        super().__init__(f"{tool!r} needs approval in Nasiko before it can run")
        self.tool = tool
        self.pending = pending


class Toolbox:
    def __init__(self, gateway: NasikoMcpClient | None, traceparent: str | None):
        self._gateway = gateway
        self._traceparent = traceparent
        self._listed: tuple[str, ...] | None = None
        self._searched: tuple[str, ...] = ()  # names a search already returned, reused before searching again
        self.calls: list[str] = []

    async def call(self, tool: str, arguments: Mapping[str, Any], hint: str) -> ToolOk:
        """Call `tool` (plain name) once. `hint` describes it for the search fallback."""
        name, direct = await self._resolve(tool, hint)
        self.calls.append(f"mcp:{tool}")
        if direct:
            result = await self._call(name, arguments)
        else:
            result = await self._call(CALL_META, {"name": name, "arguments": dict(arguments)})
        return _ok(tool, result)

    async def _resolve(self, tool: str, hint: str) -> tuple[str, bool]:
        listed = await self._list()
        found = _match(tool, listed)
        if found:
            return found, True
        found = _match(tool, self._searched)
        if found:
            return found, False
        if SEARCH_META not in listed:
            raise ToolProblem(f"the platform did not grant this agent the {tool!r} tool")
        self.calls.append(f"mcp:{SEARCH_META}")
        result = _ok(SEARCH_META, await self._call(SEARCH_META, {"query": hint}))
        self._searched = tuple(re.findall(r"[A-Za-z0-9_-]+", result.text))
        found = _match(tool, self._searched)
        if not found:
            raise ToolProblem(f"the platform did not grant this agent the {tool!r} tool")
        return found, False

    async def _list(self) -> tuple[str, ...]:
        if self._listed is None:
            gateway = self._require_gateway()
            try:
                self._listed = tuple(t.name for t in await gateway.list_tools(self._traceparent))
            except McpGatewayError as e:
                raise ToolProblem(f"the MCP gateway could not list tools: {e}") from e
        return self._listed

    async def _call(self, name: str, arguments: Mapping[str, Any]):
        gateway = self._require_gateway()
        try:
            return await gateway.call_tool(name, arguments, self._traceparent or "")
        except McpGatewayError as e:
            raise ToolProblem(f"the MCP gateway failed on {name!r}: {e}") from e

    def _require_gateway(self) -> NasikoMcpClient:
        if self._gateway is None:
            raise ToolProblem("no MCP gateway is configured for this agent")
        if not self._traceparent:
            raise ToolProblem("the request carried no trace context, which the MCP gateway requires")
        return self._gateway


def _match(tool: str, names: tuple[str, ...]) -> str | None:
    for name in names:
        if name == tool or name.endswith(f"__{tool}"):
            return name
    return None


def _ok(tool: str, result) -> ToolOk:
    if isinstance(result, ToolOk):
        return result
    if isinstance(result, ApprovalPending):
        raise ApprovalNeeded(tool, result)
    if isinstance(result, AuthorizationRequired):
        raise ToolProblem(f"{tool!r} needs its connector signed in to first")
    if isinstance(result, ToolDenied):
        raise ToolProblem(f"{tool!r} was refused: {result.message}")
    raise ToolProblem(f"{tool!r} returned an unexpected result")


def structured(result: ToolOk) -> Mapping[str, Any]:
    value = result.raw.get("structuredContent")
    return value if isinstance(value, Mapping) else {}
