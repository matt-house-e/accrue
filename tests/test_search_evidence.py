"""Grounded rows answered without a web search: adapter detection and the step warning.

The provider SDKs are optional extras, so stand-ins go in ``sys.modules``.
"""

from __future__ import annotations

import asyncio
import logging
import subprocess
import sys
from types import ModuleType, SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from accrue import EnrichmentConfig, LLMStep, Pipeline
from accrue.steps.base import StepContext
from accrue.steps.providers.anthropic import AnthropicClient
from accrue.steps.providers.base import LLMAPIError, LLMResponse
from accrue.steps.providers.google import GoogleClient
from accrue.steps.providers.openai import OpenAIClient
from accrue.steps.providers.openai import _search_ran as openai_search_ran

TOOLS = [{"type": "web_search"}]
FLAG = {"include_server_side_tool_invocations": True}
NS = SimpleNamespace


async def _complete(client: Any, model: str, **kwargs: Any) -> LLMResponse:
    return await client.complete(
        messages=[{"role": "user", "content": "q"}],
        model=model,
        temperature=0.2,
        max_tokens=100,
        **{"response_format": {"type": "json_object"}, "tools": TOOLS, **kwargs},
    )


# -- Google -----------------------------------------------------------------


@pytest.fixture
def genai_types(monkeypatch):
    """A stand-in google.genai whose ToolConfig knows the option."""
    types = ModuleType("google.genai.types")
    types.GenerateContentConfig = lambda **kw: kw
    types.Tool = lambda **kw: kw
    types.GoogleSearch = lambda **kw: kw
    types.ToolConfig = type(
        "ToolConfig", (), {"model_fields": {"include_server_side_tool_invocations": None}}
    )
    genai = ModuleType("google.genai")
    genai.types = types
    google = ModuleType("google")
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", types)
    return types


def _part(**kw: Any) -> NS:
    return NS(**{"text": None, "tool_call": None, "tool_response": None, **kw})


SEARCH_PARTS = [
    _part(tool_call=NS(tool_type="GOOGLE_SEARCH_WEB")),
    _part(tool_response=NS(tool_type="GOOGLE_SEARCH_WEB")),
]


def _gemini(parts: list[Any], metadata: Any = None, **client_attrs: Any) -> GoogleClient:
    client = GoogleClient(api_key="test")
    client._client = MagicMock(**client_attrs)
    client._client.aio.models.generate_content = AsyncMock(
        return_value=NS(
            text="{}",
            candidates=[
                NS(content=NS(parts=[*parts, _part(text="{}")]), grounding_metadata=metadata)
            ],
            usage_metadata=None,
        )
    )
    return client


def _sent_config(client: GoogleClient) -> dict[str, Any]:
    return client._client.aio.models.generate_content.call_args.kwargs["config"]


@pytest.mark.asyncio
async def test_gemini_json_answer_without_metadata_shows_its_search(genai_types):
    """The shape of a live Gemini 3 JSON answer: searched, but no grounding metadata."""
    client = _gemini(SEARCH_PARTS)
    response = await _complete(client, "gemini-3.1-flash-lite")
    assert _sent_config(client)["tool_config"] == FLAG
    assert response._searched is True
    assert response.citations == []
    # Left in, they make the SDK's response.text log a warning of its own.
    sent = client._client.aio.models.generate_content.return_value
    assert [p.text for p in sent.candidates[0].content.parts] == ["{}"]


@pytest.mark.asyncio
async def test_gemini_no_search(genai_types):
    response = await _complete(_gemini([]), "gemini-3.5-flash-lite")
    assert response._searched is False


@pytest.mark.asyncio
async def test_gemini_other_tool_call_is_not_a_search(genai_types):
    client = _gemini([_part(tool_call=NS(tool_type="URL_CONTEXT"))])
    assert (await _complete(client, "gemini-3.8-flash"))._searched is False


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-3.1-pro-preview", "models/gemini-3.8-flash", "gemini-4"])
async def test_gemini_models_asked_for_tool_calls(genai_types, model):
    client = _gemini(SEARCH_PARTS)
    await _complete(client, model)
    assert _sent_config(client)["tool_config"] == FLAG


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "model",
    [
        "gemini-2.5-flash",
        "gemini-flash-latest",
        "gemini-30-flash",
        "gemini-3-pro-image-preview",
        "gemini-3.1-flash-tts-preview",
        "gemini-3n-e4b",
    ],
)
async def test_gemini_unknown_models_are_left_alone(genai_types, model):
    client = _gemini([])
    response = await _complete(client, model)
    assert "tool_config" not in _sent_config(client)
    assert response._searched is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "key", ["tools", "tool_config", "toolConfig", "http_options", "httpOptions"]
)
async def test_gemini_leaves_replaced_settings_alone(genai_types, key):
    client = _gemini([])
    response = await _complete(client, "gemini-3.8-flash", provider_kwargs={key: "mine"})
    config = _sent_config(client)
    assert config[key] == "mine"
    assert config.get("tool_config") != FLAG
    assert response._searched is None


@pytest.mark.asyncio
async def test_gemini_empty_response_is_unknown(genai_types):
    client = _gemini([])
    client._client.aio.models.generate_content.return_value = NS(
        text=None, candidates=None, usage_metadata=None
    )
    assert (await _complete(client, "gemini-3.8-flash"))._searched is None


@pytest.mark.asyncio
async def test_gemini_old_sdk_is_left_alone(genai_types):
    genai_types.ToolConfig.model_fields = {}
    client = _gemini([])
    response = await _complete(client, "gemini-3.8-flash")
    assert "tool_config" not in _sent_config(client)
    assert response._searched is None


@pytest.mark.asyncio
async def test_gemini_vertex_is_left_alone(genai_types):
    client = _gemini([], vertexai=True)
    response = await _complete(client, "gemini-3.8-flash")
    assert "tool_config" not in _sent_config(client)
    assert response._searched is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("base_url", "asked"),
    [
        ("https://proxy.example", False),
        ("https://proxy.example/https://generativelanguage.googleapis.com", False),
        ("https://generativelanguage.googleapis.com/", True),
    ],
)
async def test_gemini_gateway_is_left_alone(genai_types, base_url, asked):
    client = _gemini([])
    client._client._api_client._http_options.base_url = base_url
    await _complete(client, "gemini-3.8-flash")
    assert ("tool_config" in _sent_config(client)) is asked


@pytest.mark.asyncio
@pytest.mark.parametrize("part", SEARCH_PARTS)
async def test_gemini_either_tool_part_counts(genai_types, part):
    assert (await _complete(_gemini([part]), "gemini-3.8-flash"))._searched is True


@pytest.mark.asyncio
async def test_gemini_chunks_alone_count(genai_types):
    metadata = NS(web_search_queries=None, grounding_chunks=[NS(web=None)])
    assert (await _complete(_gemini([], metadata), "gemini-2.5-flash"))._searched is True


@pytest.mark.asyncio
async def test_gemini_metadata_counts_without_the_option(genai_types):
    metadata = NS(web_search_queries=["q"], grounding_chunks=None)
    response = await _complete(_gemini([], metadata), "gemini-2.5-flash")
    assert response._searched is True


@pytest.mark.asyncio
async def test_gemini_ungrounded_request_unchanged(genai_types):
    client = _gemini([], NS(web_search_queries=["q"], grounding_chunks=None))
    response = await _complete(client, "gemini-3.8-flash", tools=None)
    assert "tool_config" not in _sent_config(client)
    assert response._searched is None


@pytest.mark.asyncio
async def test_gemini_plain_text_request_unchanged(genai_types):
    """web_search() gets its metadata without the option."""
    client = _gemini([], NS(web_search_queries=["q"], grounding_chunks=None))
    response = await _complete(client, "gemini-3.8-flash", response_format=None)
    assert "tool_config" not in _sent_config(client)
    assert response._searched is True


def test_real_sdk_knows_the_option():
    """Guards the option's name against the installed google-genai.

    In a subprocess: other test files leave a mock SDK in ``sys.modules``.
    """
    code = """
try:
    from google.genai import types
except ImportError:
    raise SystemExit(77)
if "include_server_side_tool_invocations" not in types.ToolConfig.model_fields:
    from importlib.metadata import version
    raise SystemExit(77 if tuple(map(int, version("google-genai").split(".")[:2])) < (1, 68) else 1)
config = types.GenerateContentConfig(
    tool_config={"include_server_side_tool_invocations": True}
)
assert config.tool_config.include_server_side_tool_invocations is True
assert {"tool_call", "tool_response"} <= set(types.Part.model_fields)
"""
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    if result.returncode == 77:
        pytest.skip("google-genai is missing or predates the option")
    assert result.returncode == 0, result.stderr


# -- Anthropic and OpenAI ---------------------------------------------------


@pytest.fixture
def fake_anthropic(monkeypatch):
    mod = MagicMock()
    for name in ("APIError", "APITimeoutError", "RateLimitError"):
        setattr(mod, name, type(name, (Exception,), {}))
    monkeypatch.setitem(sys.modules, "anthropic", mod)


def _result(content: Any) -> NS:
    return NS(type="web_search_tool_result", content=content)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("blocks", "requests", "expected"),
    [
        ([_result([NS(url="https://example.com", title="t")])], 1, True),
        ([_result([])], 1, True),
        ([], 2, True),  # searched from inside code execution
        ([_result(NS(type="web_search_tool_result_error"))], 0, False),
        ([], 0, False),
        ([], None, False),
    ],
)
async def test_anthropic(fake_anthropic, blocks, requests, expected):
    server = None if requests is None else NS(web_search_requests=requests)
    usage = NS(
        input_tokens=1,
        output_tokens=1,
        cache_creation_input_tokens=0,
        cache_read_input_tokens=0,
        server_tool_use=server,
    )
    text = NS(type="text", text="{}", citations=None)
    client = AnthropicClient(api_key="test")
    client._client = MagicMock()
    client._client.messages.create = AsyncMock(
        return_value=NS(content=[*blocks, text], stop_reason="end_turn", usage=usage)
    )
    assert (await _complete(client, "claude-haiku-5-5"))._searched is expected
    assert (await _complete(client, "claude-haiku-5-5", tools=None))._searched is None
    replaced = await _complete(client, "claude-haiku-5-5", provider_kwargs={"tools": []})
    assert replaced._searched is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("items", "expected"),
    [
        ([NS(type="web_search_call", status="completed", action=None)], True),
        ([NS(type="web_search_call", status="failed", action=None)], False),
        ([], False),
    ],
)
async def test_openai(monkeypatch, items, expected):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    client = OpenAIClient(api_key="test")
    client._client = MagicMock()
    client._client.responses.create = AsyncMock(
        return_value=NS(output_text="{}", output=items, usage=None, status="completed")
    )
    assert (await _complete(client, "gpt-6-luna"))._searched is expected
    assert (await _complete(client, "gpt-6-luna", tools=None))._searched is None
    replaced = await _complete(client, "gpt-6-luna", provider_kwargs={"tools": []})
    assert replaced._searched is None


@pytest.mark.asyncio
async def test_extra_body_tools_are_unknown(fake_anthropic):
    kwargs = {"extra_body": {"tools": []}}
    client = AnthropicClient(api_key="test")
    client._client = MagicMock()
    text = NS(type="text", text="{}", citations=None)
    client._client.messages.create = AsyncMock(
        return_value=NS(content=[text], stop_reason="end_turn", usage=None)
    )
    response = await _complete(client, "claude-haiku-5-5", provider_kwargs=kwargs)
    assert response._searched is None

    openai = OpenAIClient(api_key="test")
    openai._client = MagicMock()
    openai._client.responses.create = AsyncMock(
        return_value=NS(output_text="{}", output=[], usage=None, status="completed")
    )
    response = await _complete(openai, "gpt-6-luna", provider_kwargs=kwargs)
    assert response._searched is None


@pytest.mark.asyncio
@pytest.mark.parametrize("by_usage", [False, True])
async def test_anthropic_search_in_the_paused_response(fake_anthropic, by_usage):
    """A paused turn searches in one response and answers in the next."""

    def reply(blocks: list[Any], stop: str, requests: int) -> NS:
        usage = NS(
            input_tokens=1,
            output_tokens=1,
            cache_creation_input_tokens=0,
            cache_read_input_tokens=0,
            server_tool_use=NS(web_search_requests=requests),
        )
        return NS(content=blocks, stop_reason=stop, usage=usage)

    blocks = [] if by_usage else [_result([NS(url="https://example.com", title="t")])]
    client = AnthropicClient(api_key="test")
    client._client = MagicMock()
    client._client.messages.create = AsyncMock(
        side_effect=[
            reply(blocks, "pause_turn", int(by_usage)),
            reply([NS(type="text", text="{}", citations=None)], "end_turn", 0),
        ]
    )
    assert (await _complete(client, "claude-haiku-5-5"))._searched is True


# -- The step and the pipeline ----------------------------------------------


class _Scripted:
    """Replies with the given (content, searched) pairs, then repeats the last."""

    def __init__(self, *replies: tuple[str, bool | None]) -> None:
        self.replies = list(replies)

    async def complete(self, **kwargs: Any) -> LLMResponse:
        content, searched = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        response = LLMResponse(content=content)
        response._searched = searched
        return response


def _step(client: Any, **kwargs: Any) -> LLMStep:
    return LLMStep("research", fields=["x"], client=client, **{"grounding": True, **kwargs})


OK = '{"x": 1}'


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("replies", "expected"),
    [
        ([(OK, True)], True),
        ([(OK, False)], False),
        ([(OK, None)], None),
        ([("not json", True), (OK, False)], True),
        ([("not json", None), (OK, False)], None),
        ([(OK, MagicMock())], None),
    ],
)
async def test_step_metadata(replies, expected):
    result = await _step(_Scripted(*replies)).run(StepContext(row={}, fields={}, prior_results={}))
    assert result.metadata["searched"] is expected


def _run_warnings(monkeypatch: Any, caplog: Any, step: LLMStep, rows: int) -> list[str]:
    monkeypatch.setattr(logging.getLogger("accrue"), "propagate", True)
    with caplog.at_level(logging.WARNING):
        Pipeline([step]).run([{"n": i} for i in range(rows)])
    return [m for m in (r.getMessage() for r in caplog.records) if "web search" in m]


def test_pipeline_warns_once_per_step(monkeypatch, caplog):
    step = _step(_Scripted((OK, True), (OK, False)))
    messages = _run_warnings(monkeypatch, caplog, step, 15)
    assert len(messages) == 1
    assert "'research': 14 of 15 grounded rows" in messages[0]
    assert messages[0].endswith("(row index 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, ...).")


def test_pipeline_lists_exactly_ten_rows_without_an_ellipsis(monkeypatch, caplog):
    messages = _run_warnings(monkeypatch, caplog, _step(_Scripted((OK, False))), 10)
    assert messages[0].endswith("8, 9).")


def test_pipeline_lists_rows_in_order(monkeypatch, caplog):
    class Slow(_Scripted):
        async def complete(self, **kwargs: Any) -> LLMResponse:
            first = '"n": 0' in kwargs["messages"][1]["content"]
            await asyncio.sleep(0.2 if first else 0)
            return await super().complete(**kwargs)

    messages = _run_warnings(monkeypatch, caplog, _step(Slow((OK, False))), 3)
    assert messages[0].endswith("(row index 0, 1, 2).")


@pytest.mark.asyncio
async def test_ungrounded_step_has_no_search_metadata():
    step = _step(_Scripted((OK, False)), grounding=None)
    result = await step.run(StepContext(row={}, fields={}, prior_results={}))
    assert "searched" not in result.metadata


class _Custom:
    """A custom step returning whatever result object it is given."""

    name, fields, depends_on, cache = "custom", ["x"], [], False

    def __init__(self, **result: Any) -> None:
        self.result = result

    async def run(self, ctx: StepContext) -> Any:
        return NS(values={"x": 1}, usage=None, **self.result)


@pytest.mark.parametrize("grounded", [False, True])
@pytest.mark.parametrize("result", [{"metadata": None}, {}])
def test_custom_step_without_metadata_still_succeeds(grounded, result):
    step = _Custom(**result)
    if grounded:
        step._grounding_config = object()
    out = Pipeline([step]).run([{"n": 0}])
    assert out.errors == []
    assert out.data[0]["x"] == 1


def test_custom_step_metadata_key_is_ignored(monkeypatch, caplog):
    step = _Custom(metadata={"searched": False})
    assert _run_warnings(monkeypatch, caplog, step, 2) == []


@pytest.mark.parametrize("searched", [True, None])
def test_pipeline_quiet_when_searched_or_unknown(monkeypatch, caplog, searched):
    step = _step(_Scripted((OK, searched)))
    assert _run_warnings(monkeypatch, caplog, step, 5) == []


def _cited() -> list[Any]:
    annotation = NS(type="url_citation", url="https://example.com", title="t")
    return [NS(type="message", content=[NS(annotations=[annotation])])]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("output", "gateway", "expected"),
    [(_cited(), False, True), (_cited(), True, True), ([], True, None), (None, False, None)],
)
async def test_openai_citations_and_gateways(monkeypatch, output, gateway, expected):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    if gateway:
        monkeypatch.setenv("OPENAI_BASE_URL", "https://gw.example/v1")
    if output is None:
        assert openai_search_ran(NS(output=None)) is None
        return
    client = OpenAIClient(api_key="test")
    client._client = MagicMock()
    client._client.responses.create = AsyncMock(
        return_value=NS(output_text="{}", output=output, usage=None, status="completed")
    )
    assert (await _complete(client, "gpt-6-luna"))._searched is expected


@pytest.mark.asyncio
async def test_anthropic_citations_count(fake_anthropic):
    cite = NS(
        type="web_search_result_location", url="https://example.com", title="t", cited_text="c"
    )
    client = AnthropicClient(api_key="test")
    client._client = MagicMock()
    client._client.messages.create = AsyncMock(
        return_value=NS(
            content=[NS(type="text", text="{}", citations=[cite])],
            stop_reason="end_turn",
            usage=None,
        )
    )
    assert (await _complete(client, "claude-haiku-5-5"))._searched is True


class _Raising(_Scripted):
    """Like _Scripted, but a None reply raises a retryable API error."""

    async def complete(self, **kwargs: Any) -> LLMResponse:
        if self.replies[0] is None:
            self.replies.pop(0)
            raise LLMAPIError("busy", status_code=503)
        return await super().complete(**kwargs)


@pytest.mark.asyncio
async def test_api_retry_forgets_the_earlier_conversation():
    """The messages are rebuilt, so a search before the API error fed nothing."""
    step = _step(_Raising(("not json", True), None, (OK, False)))
    config = EnrichmentConfig(retry_base_delay=0)
    ctx = StepContext(row={}, fields={}, prior_results={}, config=config)
    assert (await step.run(ctx)).metadata["searched"] is False


def test_pipeline_counts_only_known_rows(monkeypatch, caplog):
    step = _step(_Scripted((OK, None), (OK, True), (OK, False)))
    messages = _run_warnings(monkeypatch, caplog, step, 5)
    assert "3 of 4 grounded rows" in messages[0]


def test_pipeline_ignores_cached_rows(monkeypatch, caplog, tmp_path):
    monkeypatch.setattr(logging.getLogger("accrue"), "propagate", True)
    config = EnrichmentConfig(enable_caching=True, cache_dir=str(tmp_path))
    step = _step(_Scripted((OK, False)))
    for expected in (1, 0):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            Pipeline([step]).run([{"n": 1}], config=config)
        warned = [r for r in caplog.records if "web search" in r.getMessage()]
        assert len(warned) == expected


def test_pipeline_quiet_without_grounding(monkeypatch, caplog):
    step = _step(_Scripted((OK, False)), grounding=None)
    assert _run_warnings(monkeypatch, caplog, step, 5) == []
