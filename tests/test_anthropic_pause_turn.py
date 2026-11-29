"""Anthropic ``pause_turn``: a paused search turn is resumed, usage and sources summed.

The ``anthropic`` SDK is an optional extra, so a stand-in module is put in
``sys.modules`` for each test (monkeypatch restores it).
"""

from __future__ import annotations

import logging
import sys
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from accrue.steps.base import StepContext
from accrue.steps.llm import LLMStep
from accrue.steps.providers.anthropic import AnthropicClient
from accrue.steps.providers.base import LLMAPIError
from accrue.utils.web_search import web_search

_USER = [{"role": "user", "content": "Research Acme"}]


@pytest.fixture(autouse=True)
def fake_anthropic(monkeypatch):
    mod = MagicMock()
    mod.APIError = type("APIError", (Exception,), {})
    mod.APITimeoutError = type("APITimeoutError", (Exception,), {})
    mod.RateLimitError = type("RateLimitError", (Exception,), {})
    monkeypatch.setitem(sys.modules, "anthropic", mod)
    return mod


def _ctx() -> StepContext:
    return StepContext(row={"company": "Acme"}, fields={}, prior_results={})


def _usage(inp: int, out: int, write: int = 0, read: int = 0) -> SimpleNamespace:
    return SimpleNamespace(
        input_tokens=inp,
        output_tokens=out,
        cache_creation_input_tokens=write,
        cache_read_input_tokens=read,
    )


def _search(url: str) -> list[Any]:
    """A server_tool_use block and its web_search_tool_result."""
    return [
        SimpleNamespace(type="server_tool_use", id=f"srv-{url}", name="web_search", input={}),
        SimpleNamespace(
            type="web_search_tool_result",
            tool_use_id=f"srv-{url}",
            content=[SimpleNamespace(type="web_search_result", url=url, title=url)],
        ),
    ]


def _text(text: str) -> SimpleNamespace:
    return SimpleNamespace(type="text", text=text, citations=None)


def _reply(blocks: list[Any], stop_reason: str, usage: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(content=blocks, stop_reason=stop_reason, usage=usage)


def _client(*replies: Any, **kwargs: Any) -> tuple[AnthropicClient, MagicMock]:
    inner = MagicMock()
    inner.messages.create = AsyncMock(side_effect=list(replies))
    client = AnthropicClient(api_key="test", **kwargs)
    client._client = inner
    return client, inner


def _paused(url: str) -> SimpleNamespace:
    return _reply([_text("Searching. "), *_search(url)], "pause_turn", _usage(100, 10, 50, 0))


async def _complete(client: AnthropicClient, response_format: Any = None):
    return await client.complete(
        messages=list(_USER),
        model="claude-haiku-5-5",
        temperature=None,
        max_tokens=1000,
        response_format=response_format,
        tools=[{"type": "web_search", "max_searches": 3}],
    )


_SCHEMA_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "r",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"f1": {"type": "string"}},
            "required": ["f1"],
            "additionalProperties": False,
        },
    },
}


class TestResume:
    @pytest.mark.asyncio
    async def test_one_pause_then_done(self):
        first = _paused("https://a.test")
        final = _reply(
            [*_search("https://b.test"), _text("Acme makes rockets.")],
            "end_turn",
            _usage(300, 20, 0, 50),
        )
        client, inner = _client(first, final)

        result = await _complete(client)

        assert inner.messages.create.await_count == 2
        second = inner.messages.create.await_args_list[1].kwargs
        # The original messages plus the paused assistant content, unchanged.
        assert second["messages"] == [*_USER, {"role": "assistant", "content": first.content}]
        # Same tools on the continuation, as the API requires.
        assert second["tools"] == inner.messages.create.await_args_list[0].kwargs["tools"]
        assert result.content == "Searching. Acme makes rockets."
        assert [c.url for c in result.citations] == ["https://a.test", "https://b.test"]

    @pytest.mark.asyncio
    async def test_usage_summed_cache_tokens_included(self):
        final = _reply([_text("done")], "end_turn", _usage(300, 20, 0, 50))
        client, _ = _client(_paused("https://a.test"), _paused("https://b.test"), final)

        usage = (await _complete(client)).usage

        assert usage.prompt_tokens == 100 + 100 + 300
        assert usage.completion_tokens == 10 + 10 + 20
        assert usage.cache_write_tokens == 50 + 50
        assert usage.cache_read_tokens == 50
        assert usage.total_tokens == 500 + 40 + 100 + 50
        assert usage.model == "claude-haiku-5-5"

    @pytest.mark.asyncio
    async def test_each_continuation_carries_every_paused_response(self):
        p1, p2 = _paused("https://a.test"), _paused("https://b.test")
        final = _reply([_text("done")], "end_turn", _usage(1, 1))
        client, inner = _client(p1, p2, final)

        await _complete(client)

        third = inner.messages.create.await_args_list[2].kwargs["messages"]
        assert third == [*_USER, {"role": "assistant", "content": [*p1.content, *p2.content]}]

    @pytest.mark.asyncio
    async def test_cap_hit_keeps_partial_answer_with_warning(self, caplog):
        replies = [_paused(f"https://{i}.test") for i in range(3)]
        client, inner = _client(*replies, max_pause_continuations=2)

        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            result = await _complete(client)

        assert inner.messages.create.await_count == 3  # the first call + 2 continuations
        assert "still paused after 2 continuations" in caplog.text
        assert result.content == "Searching. " * 3
        assert result.usage.prompt_tokens == 300
        assert len(result.citations) == 3

    @pytest.mark.asyncio
    async def test_zero_disables_resuming(self, caplog):
        client, inner = _client(_paused("https://a.test"), max_pause_continuations=0)
        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            await _complete(client)
        assert inner.messages.create.await_count == 1
        assert "still paused after 0 continuations" in caplog.text

    @pytest.mark.asyncio
    @pytest.mark.parametrize("retryable", [True, False])
    async def test_failed_continuation_carries_what_was_billed(self, fake_anthropic, retryable):
        error = fake_anthropic.APIError("boom")
        error.status_code = 529 if retryable else 400
        client, _ = _client(_paused("https://a.test"), _paused("https://b.test"), error)
        with pytest.raises(LLMAPIError) as info:
            await _complete(client)
        assert info.value.retryable is retryable
        usage = info.value._usage
        assert (usage.prompt_tokens, usage.completion_tokens) == (200, 20)
        assert (usage.cache_write_tokens, usage.total_tokens) == (100, 320)

    @pytest.mark.asyncio
    async def test_first_request_failing_carries_no_usage(self, fake_anthropic):
        client, _ = _client(fake_anthropic.APIError("boom"))
        with pytest.raises(LLMAPIError) as info:
            await _complete(client)
        assert not hasattr(info.value, "_usage")

    def test_default_cap_and_validation(self):
        assert AnthropicClient(api_key="k").max_pause_continuations == 5
        with pytest.raises(ValueError, match="max_pause_continuations"):
            AnthropicClient(api_key="k", max_pause_continuations=-1)


class TestStrictOutput:
    @pytest.mark.asyncio
    async def test_schema_parsed_from_the_final_answer(self):
        final = _reply([_text('{"f1": "rockets"}')], "end_turn", _usage(1, 1))
        client, inner = _client(_paused("https://a.test"), final)

        result = await _complete(client, response_format=_SCHEMA_FORMAT)

        # The narration in the paused response is not glued onto the JSON.
        assert result.content == '{"f1": "rockets"}'
        for call in inner.messages.create.await_args_list:
            assert call.kwargs["output_config"]["format"]["type"] == "json_schema"
        assert [c.url for c in result.citations] == ["https://a.test"]

    @pytest.mark.asyncio
    async def test_cap_hit_without_json_fails_once(self):
        client, inner = _client(*[_paused("https://a.test")] * 2, max_pause_continuations=1)
        with pytest.raises(LLMAPIError, match="still paused after 1 continuations") as info:
            await _complete(client, response_format=_SCHEMA_FORMAT)
        assert info.value.retryable is False
        assert inner.messages.create.await_count == 2


class TestRequestState:
    @pytest.mark.asyncio
    async def test_temperature_dropped_on_first_call_stays_dropped(self, fake_anthropic):
        rejection = fake_anthropic.APIError("temperature is not supported for this model")
        rejection.status_code = 400
        final = _reply([_text("done")], "end_turn", _usage(1, 1))
        client, inner = _client(rejection, _paused("https://a.test"), final)

        await client.complete(
            messages=list(_USER),
            model="claude-3-5-haiku-latest",
            temperature=0.2,
            max_tokens=100,
            tools=[{"type": "web_search"}],
        )

        calls = inner.messages.create.await_args_list
        assert len(calls) == 3
        assert "temperature" in calls[0].kwargs.get("extra_body", {})
        assert "temperature" not in (calls[2].kwargs.get("extra_body") or {})

    @pytest.mark.asyncio
    async def test_strict_cap_hit_with_json_is_kept(self, caplog):
        last = _reply([_text('{"f1": "x"}')], "pause_turn", _usage(1, 1))
        client, _ = _client(_paused("https://a.test"), last, max_pause_continuations=1)
        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            result = await _complete(client, response_format=_SCHEMA_FORMAT)
        assert result.content == '{"f1": "x"}'
        assert "still paused" in caplog.text


class TestBothDomainLists:
    @pytest.mark.asyncio
    async def test_grounding_with_both_lists_fails_without_a_request(self):
        client, inner = _client()
        step = LLMStep(
            name="s",
            fields={"f1": "x"},
            model="claude-haiku-5-5",
            client=client,
            grounding={"allowed_domains": ["sec.gov"], "blocked_domains": ["reddit.com"]},
        )
        with pytest.raises(LLMAPIError, match="not both"):
            await step.run(_ctx())
        inner.messages.create.assert_not_awaited()


class TestEntryPoints:
    @pytest.mark.asyncio
    async def test_llm_step_grounding(self):
        final = _reply([_text('{"f1": "rockets"}')], "end_turn", _usage(300, 20, 0, 50))
        client, inner = _client(_paused("https://a.test"), final)
        step = LLMStep(
            name="s",
            fields={"f1": "What does {company} make?"},
            model="claude-haiku-5-5",
            client=client,
            grounding=True,
        )

        result = await step.run(_ctx())

        assert inner.messages.create.await_count == 2
        assert result.values["f1"] == "rockets"
        assert [s["url"] for s in result.values["sources"]] == ["https://a.test"]
        assert result.usage.prompt_tokens == 400
        assert result.usage.cache_write_tokens == 50
        assert result.usage.cache_read_tokens == 50

    @pytest.mark.asyncio
    async def test_web_search(self):
        final = _reply(
            [*_search("https://b.test"), _text("Acme makes rockets.")],
            "end_turn",
            _usage(1, 1),
        )
        client, inner = _client(_paused("https://a.test"), final)

        out = await web_search("Research {company}", client=client)(_ctx())

        assert inner.messages.create.await_count == 2
        assert "Acme makes rockets." in out["__web_context"]
        assert out["sources"] == ["https://a.test", "https://b.test"]
