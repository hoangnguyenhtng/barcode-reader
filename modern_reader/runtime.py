"""Per-call state; caches never reuse a decoded payload across different frames."""
from __future__ import annotations

from collections import OrderedDict
from contextvars import ContextVar
from dataclasses import dataclass, field
import time
from typing import Any


class BudgetExpired(TimeoutError):
    pass


@dataclass
class CallState:
    started: float
    deadline: float
    attempts: int = 0
    diagnostics: list[str] = field(default_factory=list)
    metrics: dict[str, int] = field(default_factory=dict)
    rs_cache: OrderedDict = field(default_factory=OrderedDict)
    erasure_cache: OrderedDict = field(default_factory=OrderedDict)
    pads: list[dict] | None = None
    image: Any = None

    def check(self) -> None:
        if time.perf_counter() >= self.deadline:
            raise BudgetExpired("decode time budget exhausted")

    def note(self, message: str) -> None:
        if message not in self.diagnostics and len(self.diagnostics) < 8:
            self.diagnostics.append(message)


ACTIVE_CALL: ContextVar[CallState | None] = ContextVar("modern_reader_call", default=None)


def check_budget() -> None:
    state = ACTIVE_CALL.get()
    if state is not None:
        state.check()
