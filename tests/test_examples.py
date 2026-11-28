"""Smoke-test every ``examples/*.py`` main path with a fake LLM client.

No network and no API keys: ``LLMStep._resolve_client`` is patched to return a
client that answers each field with a value of the right shape. This catches
examples that crash against the current API (a renamed symbol, a wrong
attribute on ``PipelineResult``), not the quality of their output.
"""

from __future__ import annotations

import json
import runpy
from pathlib import Path
from typing import Any

import pytest

from accrue import LLMStep
from accrue.providers import LLMResponse

EXAMPLES = sorted((Path(__file__).resolve().parent.parent / "examples").glob("*.py"))


# One valid value per FieldSpec type; anything else gets a string.
_VALUE_BY_TYPE: dict[str, Any] = {
    "Number": 1,
    "Boolean": True,
    "List[String]": ["example"],
    "JSON": {},
}


class _FakeClient:
    """Realtime-only client: batch steps fall back to realtime with a warning."""

    def __init__(self, step: LLMStep) -> None:
        self._step = step

    async def complete(self, messages: list[dict[str, Any]], model: str, *args: Any, **kwargs: Any):
        out: dict[str, Any] = {}
        for name in self._step.fields:
            spec = self._step._field_specs.get(name)
            if spec is not None and spec.enum:
                out[name] = spec.enum[0]
            else:
                kind = spec.type if spec is not None else "String"
                out[name] = _VALUE_BY_TYPE.get(kind, "example")
        return LLMResponse(content=json.dumps(out))


@pytest.mark.parametrize("path", EXAMPLES, ids=lambda p: p.name)
def test_example_runs(path: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(LLMStep, "_resolve_client", lambda self: _FakeClient(self))
    monkeypatch.chdir(tmp_path)  # caches and checkpoints land here, not in the repo
    namespace = runpy.run_path(str(path), run_name="__main__")
    # Rows fail soft, so also check the fake answers were accepted.
    result = namespace.get("result")
    if result is not None:
        assert result.success_rate == 1
