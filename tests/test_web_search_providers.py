"""web_search() through each provider: captured requests, mapping, sources, errors.

The provider SDKs are optional extras, so the Anthropic and Google SDK modules
are replaced in ``sys.modules`` for each test (monkeypatch restores them).
"""

from __future__ import annotations

import importlib
import logging
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from accrue.core.exceptions import ConfigurationError
from accrue.steps.base import StepContext
from accrue.steps.providers.anthropic import AnthropicClient
from accrue.steps.providers.base import LLMResponse
from accrue.steps.providers.google import GoogleClient
from accrue.steps.providers.openai import OpenAIClient
from accrue.utils.web_search import web_search

# accrue.utils re-exports the function under the module's name, so fetch the module.
ws_mod = importlib.import_module("accrue.utils.web_search")


def _ctx() -> StepContext:
    return StepContext(row={"company": "Acme"}, fields={}, prior_results={})


@pytest.fixture
def fake_anthropic(monkeypatch):
    mod = MagicMock()
    mod.APIError = type("APIError", (Exception,), {})
    mod.APITimeoutError = type("APITimeoutError", (Exception,), {})
    mod.RateLimitError = type("RateLimitError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    return mod


@pytest.fixture
def fake_google(monkeypatch):
    types = MagicMock()
    types.GenerateContentConfig = lambda **kw: kw
    types.GoogleSearch = lambda **kw: {"google_search": kw}
    types.Tool = lambda **kw: kw
    genai = MagicMock()
    genai.types = types
    genai.errors = SimpleNamespace(APIError=type("APIError", (Exception,), {}))
    google = MagicMock()
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", types)
    monkeypatch.setitem(sys.modules, "google.genai.errors", genai.errors)
    return genai


def _anthropic_client(reply: Any) -> tuple[AnthropicClient, MagicMock]:
    inner = MagicMock()
    inner.messages.create = AsyncMock(return_value=reply)
    client = AnthropicClient(api_key="test")
    client._client = inner
    return client, inner


def _anthropic_reply(*blocks: Any) -> SimpleNamespace:
    return SimpleNamespace(
        content=list(blocks),
        stop_reason="end_turn",
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


def _google_client(reply: Any) -> tuple[GoogleClient, MagicMock]:
    inner = MagicMock()
    inner.aio.models.generate_content = AsyncMock(return_value=reply)
    client = GoogleClient(api_key="test")
    client._client = inner
    return client, inner


def _google_reply(text: str, urls: list[str]) -> SimpleNamespace:
    chunks = [SimpleNamespace(web=SimpleNamespace(uri=u, title=u)) for u in urls]
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(grounding_metadata=SimpleNamespace(grounding_chunks=chunks))],
        usage_metadata=None,
    )


def _openai_client(reply: Any) -> tuple[OpenAIClient, MagicMock]:
    inner = MagicMock()
    inner.responses.create = AsyncMock(return_value=reply)
    client = OpenAIClient(api_key="test")
    client._client = inner
    return client, inner


def _openai_reply(text: str, annotations: list[str], consulted: list[str] = ()) -> Any:
    part = SimpleNamespace(
        type="output_text",
        text=text,
        annotations=[SimpleNamespace(type="url_citation", url=u, title="") for u in annotations],
    )
    call = SimpleNamespace(
        type="web_search_call",
        action=SimpleNamespace(sources=[SimpleNamespace(type="url", url=u) for u in consulted]),
    )
    return SimpleNamespace(
        output_text=text,
        output=[call, SimpleNamespace(type="message", content=[part])],
        usage=None,
    )


# ---------------------------------------------------------------------------
# Provider selection and defaults
# ---------------------------------------------------------------------------


class TestProviderSelection:
    @pytest.mark.parametrize(
        ("model", "provider"),
        [
            ("claude-haiku-5-5", "anthropic"),
            ("gemini-3.1-flash-lite", "google"),
            ("gpt-6-luna", "openai"),
            ("chat-latest", "openai"),
        ],
    )
    def test_provider_from_model_name(self, model, provider):
        assert ws_mod._provider_for_model(model) == provider

    @pytest.mark.parametrize(
        ("client", "provider"),
        [
            (AnthropicClient(api_key="k"), "anthropic"),
            (GoogleClient(api_key="k"), "google"),
            (OpenAIClient(api_key="k"), "openai"),
            (object(), None),
        ],
    )
    def test_provider_from_client(self, client, provider):
        assert ws_mod._provider_for_client(client) == provider

    @pytest.mark.asyncio
    async def test_claude_model_builds_anthropic_client(self, fake_anthropic, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        complete = AsyncMock(return_value=LLMResponse(content="hi"))
        monkeypatch.setattr(AnthropicClient, "complete", complete)

        await web_search("Q {company}", model="claude-haiku-5-5")(_ctx())

        assert complete.call_args.kwargs["model"] == "claude-haiku-5-5"

    @pytest.mark.asyncio
    async def test_client_without_model_uses_provider_default(self, fake_anthropic):
        client, inner = _anthropic_client(_anthropic_reply(SimpleNamespace(type="text", text="x")))
        await web_search("Q", client=client)(_ctx())
        assert inner.messages.create.call_args.kwargs["model"] == "claude-haiku-5-5"

    @pytest.mark.asyncio
    async def test_no_model_no_client_uses_openai_default(self):
        client, inner = _openai_client(_openai_reply("x", []))
        await web_search("Q", client=client)(_ctx())
        assert inner.responses.create.call_args.kwargs["model"] == "gpt-6-luna"

    def test_custom_client_needs_model(self):
        with pytest.raises(ValueError, match="explicit model"):
            web_search("Q", client=object())

    def test_missing_sdk_fails_at_construction(self, monkeypatch):
        monkeypatch.setitem(sys.modules, "anthropic", None)
        with pytest.raises(ImportError, match=r"accrue\[anthropic\]"):
            web_search("Q", model="claude-haiku-5-5")

    def test_openai_base_url_client_rejected(self):
        with pytest.raises(ConfigurationError, match="Responses API"):
            web_search("Q", client=OpenAIClient(api_key="k", base_url="http://localhost:1/v1"))

    @pytest.mark.asyncio
    async def test_missing_anthropic_key_raises(self, fake_anthropic, monkeypatch):
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        fn = web_search("Q", model="claude-haiku-5-5")
        with pytest.raises(ConfigurationError, match="Anthropic API key"):
            await fn(_ctx())

    @pytest.mark.asyncio
    async def test_google_key_from_gemini_env_var(self, fake_google, monkeypatch):
        monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
        monkeypatch.setenv("GEMINI_API_KEY", "k")
        complete = AsyncMock(return_value=LLMResponse(content="hi"))
        monkeypatch.setattr(GoogleClient, "complete", complete)
        await web_search("Q", model="gemini-3.1-flash-lite")(_ctx())
        assert complete.await_count == 1

    @pytest.mark.asyncio
    async def test_built_client_reused_across_rows(self, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "k")
        built: list[Any] = []
        real = ws_mod._build_client

        def spy(provider, api_key):
            c = real(provider, api_key)
            c.complete = AsyncMock(return_value=LLMResponse(content="x"))
            built.append(c)
            return c

        monkeypatch.setattr(ws_mod, "_build_client", spy)
        fn = web_search("Q")
        await fn(_ctx())
        await fn(_ctx())
        assert len(built) == 1


# ---------------------------------------------------------------------------
# Anthropic
# ---------------------------------------------------------------------------


class TestAnthropic:
    @pytest.mark.asyncio
    async def test_request_shape(self, fake_anthropic):
        reply = _anthropic_reply(SimpleNamespace(type="text", text="found", citations=None))
        client, inner = _anthropic_client(reply)

        fn = web_search(
            "Research {company}",
            client=client,
            model="claude-sonnet-5-5",
            allowed_domains=["sec.gov"],
            user_location={"country": "GB", "city": "London"},
            max_searches=2,
            max_tokens=500,
        )
        await fn(_ctx())

        kwargs = inner.messages.create.call_args.kwargs
        assert kwargs["messages"] == [{"role": "user", "content": "Research Acme"}]
        assert kwargs["max_tokens"] == 500
        assert kwargs["tools"] == [
            {
                "type": "web_search_20250305",
                "name": "web_search",
                "allowed_domains": ["sec.gov"],
                "user_location": {"type": "approximate", "country": "GB", "city": "London"},
                "max_uses": 2,
            }
        ]
        assert "output_config" not in kwargs  # plain-text search, no schema

    @pytest.mark.asyncio
    async def test_blocked_domains(self, fake_anthropic):
        reply = _anthropic_reply(SimpleNamespace(type="text", text="x", citations=None))
        client, inner = _anthropic_client(reply)
        await web_search("Q", client=client, blocked_domains=["reddit.com"])(_ctx())
        assert inner.messages.create.call_args.kwargs["tools"][0]["blocked_domains"] == [
            "reddit.com"
        ]

    def test_both_domain_lists_rejected(self):
        with pytest.raises(ValueError, match="not both"):
            web_search(
                "Q",
                client=AnthropicClient(api_key="k"),
                allowed_domains=["sec.gov"],
                blocked_domains=["reddit.com"],
            )

    @pytest.mark.asyncio
    async def test_sources_from_citations(self, fake_anthropic):
        cite = SimpleNamespace(
            type="web_search_result_location", url="https://a.test", title="A", cited_text="x"
        )
        reply = _anthropic_reply(
            SimpleNamespace(type="text", text="Searching. ", citations=None),
            SimpleNamespace(type="text", text="Acme makes rockets.", citations=[cite, cite]),
        )
        client, _ = _anthropic_client(reply)
        out = await web_search("Q", client=client)(_ctx())
        assert "Acme makes rockets." in out["__web_context"]
        assert out["sources"] == ["https://a.test"]

    @pytest.mark.asyncio
    async def test_sources_fall_back_to_search_results(self, fake_anthropic):
        results = SimpleNamespace(
            type="web_search_tool_result",
            content=[SimpleNamespace(type="web_search_result", url="https://b.test", title="B")],
        )
        reply = _anthropic_reply(results, SimpleNamespace(type="text", text="x", citations=None))
        client, _ = _anthropic_client(reply)
        out = await web_search("Q", client=client)(_ctx())
        assert out["sources"] == ["https://b.test"]

    def test_openai_only_options_warn(self, caplog):
        with caplog.at_level(logging.WARNING, logger="accrue.utils.web_search"):
            tool = ws_mod._build_tool(
                "anthropic",
                search_context_size="high",
                user_location=None,
                allowed_domains=None,
                tool_type="web_search_preview",
                max_searches=None,
            )
        assert tool == {"type": "web_search"}
        assert "search_context_size is not supported by Anthropic" in caplog.text
        assert "tool_type is not supported by Anthropic" in caplog.text

    @pytest.mark.asyncio
    async def test_api_error_degrades(self, fake_anthropic):
        client, inner = _anthropic_client(None)
        inner.messages.create = AsyncMock(side_effect=fake_anthropic.APIError("bad request"))
        out = await web_search("Q", client=client)(_ctx())
        assert out == {"__web_context": "", "sources": []}


# ---------------------------------------------------------------------------
# Google
# ---------------------------------------------------------------------------


class TestGoogle:
    @pytest.mark.asyncio
    async def test_request_shape_and_sources(self, fake_google):
        reply = _google_reply(
            "Acme news", ["https://g.test/1", "https://g.test/1", "https://g.test/2"]
        )
        client, inner = _google_client(reply)

        out = await web_search("Research {company}", client=client)(_ctx())

        kwargs = inner.aio.models.generate_content.call_args.kwargs
        assert kwargs["model"] == "gemini-3.1-flash-lite"
        assert kwargs["contents"] == [{"role": "user", "parts": [{"text": "Research Acme"}]}]
        assert kwargs["config"]["tools"] == [{"google_search": {"google_search": {}}}]
        assert "response_json_schema" not in kwargs["config"]
        assert "Acme news" in out["__web_context"]
        assert out["sources"] == ["https://g.test/1", "https://g.test/2"]

    @pytest.mark.asyncio
    async def test_blocked_domains_become_exclude_domains(self, fake_google):
        client, inner = _google_client(_google_reply("x", []))
        await web_search("Q", client=client, blocked_domains=["reddit.com"])(_ctx())
        tools = inner.aio.models.generate_content.call_args.kwargs["config"]["tools"]
        assert tools == [{"google_search": {"google_search": {"exclude_domains": ["reddit.com"]}}}]

    @pytest.mark.asyncio
    async def test_unsupported_options_dropped_with_one_warning(self, fake_google, caplog):
        client, inner = _google_client(_google_reply("x", []))
        with caplog.at_level(logging.WARNING):
            fn = web_search(
                "Q",
                client=client,
                allowed_domains=["sec.gov"],
                user_location={"country": "US"},
                max_searches=3,
                search_context_size="low",
            )
            await fn(_ctx())
            await fn(_ctx())

        # Dropped before the adapter, so nothing reaches Google Search ...
        assert kwargs_tools(inner) == [{"google_search": {"google_search": {}}}]
        # ... and each option warns once at construction, not once per row.
        for option in ("allowed_domains", "user_location", "max_searches", "search_context_size"):
            msgs = [
                r for r in caplog.records if f"{option} is not supported by Google" in r.message
            ]
            assert len(msgs) == 1, option

    @pytest.mark.asyncio
    async def test_rate_limit_retries_then_degrades(self, fake_google, monkeypatch, caplog):
        sleep = AsyncMock()
        monkeypatch.setattr(ws_mod.asyncio, "sleep", sleep)
        client, inner = _google_client(None)
        inner.aio.models.generate_content = AsyncMock(
            side_effect=Exception("429 RESOURCE_EXHAUSTED")
        )
        with caplog.at_level(logging.WARNING, logger="accrue.utils.web_search"):
            out = await web_search("Q", client=client)(_ctx())
        assert out == {"__web_context": "", "sources": []}
        assert inner.aio.models.generate_content.await_count == 3
        assert [c.args[0] for c in sleep.await_args_list] == [1.0, 2.0]
        assert "web_search degraded" in caplog.text


def kwargs_tools(inner: MagicMock) -> Any:
    return inner.aio.models.generate_content.call_args.kwargs["config"]["tools"]


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------


class TestOpenAI:
    @pytest.mark.asyncio
    async def test_request_shape(self):
        client, inner = _openai_client(_openai_reply("x", []))
        fn = web_search(
            "Research {company}",
            client=client,
            model="gpt-6-luna",
            search_context_size="high",
            allowed_domains=["sec.gov"],
            user_location={"country": "US"},
        )
        await fn(_ctx())

        kwargs = inner.responses.create.call_args.kwargs
        assert kwargs["input"] == [{"role": "user", "content": "Research Acme"}]
        assert kwargs["tools"] == [
            {
                "type": "web_search",
                "search_context_size": "high",
                "filters": {"allowed_domains": ["sec.gov"]},
                "user_location": {"type": "approximate", "country": "US"},
            }
        ]
        assert kwargs["include"] == ["web_search_call.action.sources"]
        assert "temperature" not in kwargs  # gpt-6-luna is a reasoning model

    @pytest.mark.asyncio
    async def test_blocked_domains_under_filters(self):
        client, inner = _openai_client(_openai_reply("x", []))
        await web_search(
            "Q", client=client, allowed_domains=["sec.gov"], blocked_domains=["reddit.com"]
        )(_ctx())
        tool = inner.responses.create.call_args.kwargs["tools"][0]
        assert tool["filters"] == {
            "allowed_domains": ["sec.gov"],
            "blocked_domains": ["reddit.com"],
        }
        assert "blocked_domains" not in tool

    def test_blocked_domains_need_ga_tool_type(self):
        with pytest.raises(ValueError, match="blocked_domains requires tool_type"):
            web_search("Q", blocked_domains=["reddit.com"], tool_type="web_search_preview")

    @pytest.mark.asyncio
    async def test_preview_tool_type_has_no_include(self):
        client, inner = _openai_client(_openai_reply("x", []))
        await web_search("Q", client=client, tool_type="web_search_preview")(_ctx())
        kwargs = inner.responses.create.call_args.kwargs
        assert kwargs["tools"][0]["type"] == "web_search_preview"
        assert "include" not in kwargs

    @pytest.mark.asyncio
    async def test_max_searches_dropped_with_warning(self, caplog):
        client, inner = _openai_client(_openai_reply("x", []))
        with caplog.at_level(logging.WARNING, logger="accrue.utils.web_search"):
            await web_search("Q", client=client, max_searches=2)(_ctx())
        assert "max_searches is not supported by OpenAI" in caplog.text
        assert "max_searches" not in inner.responses.create.call_args.kwargs["tools"][0]

    @pytest.mark.asyncio
    async def test_sources_prefer_citations_then_consulted_urls(self):
        client, _ = _openai_client(_openai_reply("x", ["https://c.test"], ["https://s.test"]))
        out = await web_search("Q", client=client)(_ctx())
        assert out["sources"] == ["https://c.test"]

        client, _ = _openai_client(_openai_reply("x", [], ["https://s.test", "https://s.test"]))
        out = await web_search("Q", client=client)(_ctx())
        assert out["sources"] == ["https://s.test"]

    @pytest.mark.asyncio
    async def test_provider_kwargs_forwarded(self):
        client, inner = _openai_client(_openai_reply("x", []))
        await web_search("Q", client=client, provider_kwargs={"reasoning": {"effort": "low"}})(
            _ctx()
        )
        assert inner.responses.create.call_args.kwargs["reasoning"] == {"effort": "low"}


# ---------------------------------------------------------------------------
# Custom client
# ---------------------------------------------------------------------------


class TestCustomClient:
    @pytest.mark.asyncio
    async def test_gets_generic_tool(self):
        class Custom:
            def __init__(self):
                self.calls: list[dict] = []

            async def complete(self, **kw):
                self.calls.append(kw)
                return LLMResponse(content="ok")

        custom = Custom()
        fn = web_search("Q", client=custom, model="my-model", allowed_domains=["a.test"])
        out = await fn(_ctx())
        call = custom.calls[0]
        assert call["model"] == "my-model"
        assert call["tools"] == [
            {
                "type": "web_search",
                "allowed_domains": ["a.test"],
                "provider_kwargs": {"search_context_size": "medium"},
            }
        ]
        assert "ok" in out["__web_context"]

    def test_invalid_max_searches(self):
        with pytest.raises(ValueError, match="max_searches"):
            web_search("Q", max_searches=0)


# ---------------------------------------------------------------------------
# Incomplete and mismatched calls
# ---------------------------------------------------------------------------


class TestIncomplete:
    @pytest.mark.asyncio
    async def test_empty_text_degrades_with_warning(self, caplog):
        client, _ = _openai_client(_openai_reply("", []))
        with caplog.at_level(logging.WARNING, logger="accrue.utils.web_search"):
            out = await web_search("Q", client=client)(_ctx())
        assert out == {"__web_context": "", "sources": []}
        assert "returned no text" in caplog.text

    @pytest.mark.asyncio
    async def test_openai_incomplete_warns(self, caplog):
        reply = _openai_reply("partial", [])
        reply.status = "incomplete"
        reply.incomplete_details = SimpleNamespace(reason="max_output_tokens")
        client, _ = _openai_client(reply)
        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.openai"):
            out = await web_search("Q", client=client)(_ctx())
        assert "partial" in out["__web_context"]
        assert "incomplete (max_output_tokens)" in caplog.text

    @pytest.mark.asyncio
    async def test_anthropic_cut_off_text_is_kept(self, fake_anthropic):
        reply = _anthropic_reply(SimpleNamespace(type="text", text="Acme was", citations=None))
        reply.stop_reason = "max_tokens"
        client, _ = _anthropic_client(reply)
        out = await web_search("Q", client=client)(_ctx())
        assert "Acme was" in out["__web_context"]

    @pytest.mark.parametrize(
        ("client", "model", "warns"),
        [
            (AnthropicClient(api_key="k"), "gpt-6-luna", True),
            (OpenAIClient(api_key="k"), "claude-haiku-5-5", True),
            (GoogleClient(api_key="k"), "claude-haiku-5-5", True),
            (GoogleClient(api_key="k"), "gemini-3.1-flash-lite", False),
            (OpenAIClient(api_key="k"), "chat-latest", False),
        ],
    )
    def test_client_model_mismatch_warns(self, client, model, warns, caplog):
        with caplog.at_level(logging.WARNING, logger="accrue.utils.web_search"):
            web_search("Q", client=client, model=model)
        assert ("looks like" in caplog.text) is warns
