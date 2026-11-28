"""Integration test: one tiny web_search() call per provider.

Opt-in (tests/integration is excluded by default). Each case skips without its key.
"""

import asyncio
import os

import pytest

from accrue import web_search
from accrue.steps.base import StepContext

CASES = [
    ("claude-haiku-5-5", "ANTHROPIC_API_KEY"),
    ("gpt-6-luna", "OPENAI_API_KEY"),
    ("gemini-3.1-flash-lite", "GOOGLE_API_KEY"),
]


@pytest.mark.integration
@pytest.mark.parametrize(("model", "key"), CASES)
def test_web_search_live(model, key):
    if not os.getenv(key):
        pytest.skip(f"needs {key}")
    fn = web_search(
        "In one sentence, what is the latest stable release of {topic}?",
        model=model,
        max_searches=1 if model.startswith("claude-") else None,
        max_tokens=1500,
    )
    out = asyncio.run(fn(StepContext(row={"topic": "Python"}, fields={}, prior_results={})))
    assert out["__web_context"], "search degraded; see the logged warning"
    assert isinstance(out["sources"], list) and out["sources"]
