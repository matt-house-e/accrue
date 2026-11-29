"""Token usage of realtime attempts that gave no usable answer (#239).

A successful row reports its tokens on ``StepResult.usage``.  A row that raises has
no result, so ``LLMStep`` also records each billed attempt here for the pipeline.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from numbers import Real
from typing import Any

from ..schemas.base import UsageInfo

_collector: ContextVar[list[Any] | None] = ContextVar("accrue_billed_attempts", default=None)


@contextmanager
def collect_billed() -> Iterator[list[Any]]:
    """Collect the usage of every attempt recorded inside the block."""
    billed: list[Any] = []
    token = _collector.set(billed)
    try:
        yield billed
    finally:
        _collector.reset(token)


def current_billed() -> list[Any]:
    """The enclosing :func:`collect_billed` list, or a throwaway one."""
    billed = _collector.get()
    return [] if billed is None else billed


def take_usage(exc: BaseException) -> Any:
    """The usage :func:`usage_on_error` put on *exc*, removed so it counts once.

    A custom client may raise one exception for several rows.
    """
    usage = getattr(exc, "_usage", None)
    if not isinstance(usage, UsageInfo):
        return None  # Not ours: another library's error may use the name.
    del exc._usage  # type: ignore[attr-defined]
    return usage


@contextmanager
def usage_on_error(usage: Callable[[], UsageInfo | None]) -> Iterator[None]:
    """Attach ``usage()`` to an error raised in the block, as ``_usage``.

    For adapters: wraps what happens after a response arrived, since it was billed
    even if it cannot be used.  A cancelled call counts too: a step may time one out.
    """
    try:
        yield
    except BaseException as exc:
        try:
            exc._usage = usage()  # type: ignore[attr-defined]
        except Exception:
            pass  # Never hide the original error.
        raise


def sum_usage(usages: Iterable[Any]) -> UsageInfo | None:
    """Add *usages* into a new :class:`UsageInfo`, or ``None`` if there are none."""
    total: UsageInfo | None = None
    for usage in usages:
        if not usage:
            continue
        if total is None:
            total = UsageInfo()
        for name in UsageInfo.model_fields:
            value = getattr(usage, name, None)
            if name == "model":
                total.model = total.model or (value if isinstance(value, str) else "")
            elif isinstance(value, Real):
                setattr(total, name, getattr(total, name) + value)
    return total
