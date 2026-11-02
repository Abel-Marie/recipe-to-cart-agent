"""Per-shopper tool-call budget with timeouts and retries (ADR 0003)."""

from __future__ import annotations

from typing import Any

from recipe_to_cart_agent.mcp_server.client import ToolClient, TransientToolError


class BudgetExceeded(RuntimeError):
    pass


class BudgetedCaller:
    """Wraps a ToolClient: every attempt (including retries) spends one call of the budget."""

    def __init__(self, client: ToolClient, *, max_calls: int, retries: int, caller: str):
        self.client = client
        self.max_calls = max_calls
        self.retries = retries
        self.caller = caller
        self.used = 0

    @property
    def remaining(self) -> int:
        return self.max_calls - self.used

    async def __call__(self, tool: str, args: dict[str, Any]) -> dict[str, Any]:
        attempt = 0
        while True:
            if self.used >= self.max_calls:
                raise BudgetExceeded(f"{self.caller}: tool budget of {self.max_calls} exhausted")
            self.used += 1
            try:
                return await self.client.call(tool, args, caller=self.caller)
            except TransientToolError:
                attempt += 1
                if attempt > self.retries:
                    raise
