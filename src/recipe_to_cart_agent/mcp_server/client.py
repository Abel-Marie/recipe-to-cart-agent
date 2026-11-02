"""MCP client wrapper: allowlist, timeouts, call log, optional fault/latency injection.

``open_tool_client()`` starts the ``grocery-store`` server in-process and connects an
``mcp.Client`` to it over the SDK's in-memory transport. ``mode="legacy"`` runs the full
initialize handshake and JSON-RPC framing (the same messages as stdio, without a subprocess).
"""

from __future__ import annotations

import asyncio
import random
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

from mcp import Client

from recipe_to_cart_agent.config import Settings, get_settings
from recipe_to_cart_agent.mcp_server.server import TOOL_NAMES, build_server
from recipe_to_cart_agent.mcp_server.tools import GroceryTools


class ToolError(RuntimeError):
    """The tool ran and reported an error (bad arguments, unknown SKU, ...). Not retried."""


class TransientToolError(RuntimeError):
    """A timeout or (injected) transport failure. Retryable."""


@dataclass
class ToolCallRecord:
    tool: str
    args: dict[str, Any]
    caller: str
    ok: bool
    latency_ms: float
    result: dict[str, Any] | None = None
    error: str | None = None


@dataclass
class ToolClient:
    client: Client
    settings: Settings
    seed: int = 0
    records: list[ToolCallRecord] = field(default_factory=list)

    def __post_init__(self) -> None:
        self._rng = random.Random(self.seed)

    async def call(self, tool: str, args: dict[str, Any], *, caller: str = "") -> dict[str, Any]:
        """One attempt of one tool call. Raises ToolError or TransientToolError."""
        if tool not in TOOL_NAMES:
            self.records.append(ToolCallRecord(tool, args, caller, False, 0.0, error="denied"))
            raise ToolError(f"tool '{tool}' is not allowlisted")
        t0 = time.perf_counter()
        try:
            if self.settings.tool_latency_ms > 0:
                await asyncio.sleep(self.settings.tool_latency_ms / 1000)
            if self.settings.tool_failure_rate > 0 and (
                self._rng.random() < self.settings.tool_failure_rate
            ):
                raise TransientToolError("injected transient failure")
            res = await asyncio.wait_for(
                self.client.call_tool(tool, args), timeout=self.settings.tool_timeout_s
            )
        except TimeoutError as exc:
            self._log(tool, args, caller, t0, error="timeout")
            raise TransientToolError(f"{tool} timed out") from exc
        except TransientToolError as exc:
            self._log(tool, args, caller, t0, error=str(exc))
            raise
        if res.is_error:
            text = " ".join(getattr(c, "text", "") for c in res.content)
            self._log(tool, args, caller, t0, error=text)
            raise ToolError(text)
        payload = res.structured_content or {}
        self._log(tool, args, caller, t0, result=payload)
        return payload

    def _log(
        self,
        tool: str,
        args: dict[str, Any],
        caller: str,
        t0: float,
        *,
        result: dict[str, Any] | None = None,
        error: str | None = None,
    ) -> None:
        self.records.append(
            ToolCallRecord(
                tool=tool,
                args=dict(args),
                caller=caller,
                ok=error is None,
                latency_ms=round((time.perf_counter() - t0) * 1000, 3),
                result=result,
                error=error,
            )
        )

    async def list_tools(self) -> list[dict[str, Any]]:
        res = await self.client.list_tools()
        return [
            {"name": t.name, "description": t.description or "", "input_schema": t.input_schema}
            for t in res.tools
        ]


@asynccontextmanager
async def open_tool_client(
    settings: Settings | None = None,
    tools: GroceryTools | None = None,
    *,
    seed: int = 0,
    mode: str = "legacy",
) -> AsyncIterator[ToolClient]:
    s = settings or get_settings()
    server = build_server(tools or GroceryTools(week=s.promo_week))
    async with Client(server, mode=mode) as client:
        yield ToolClient(client=client, settings=s, seed=seed)
