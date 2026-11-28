"""Tests for LLMClient protocol and provider adapters."""

from __future__ import annotations

import logging
import re
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from accrue.schemas.base import UsageInfo
from accrue.steps.providers.base import LLMAPIError, LLMClient, LLMResponse
from accrue.steps.providers.openai import OpenAIClient

# -- LLMResponse ---------------------------------------------------------


class TestLLMResponse:
    def test_creation_minimal(self):
        r = LLMResponse(content="hello")
        assert r.content == "hello"
        assert r.usage is None
        assert r.citations == []

    def test_creation_with_usage(self):
        usage = UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=15, model="test")
        r = LLMResponse(content="hello", usage=usage)
        assert r.usage.total_tokens == 15

    def test_creation_with_citations(self):
        from accrue.schemas.grounding import Citation

        cites = [Citation(url="https://example.com", title="Example")]
        r = LLMResponse(content="hello", citations=cites)
        assert len(r.citations) == 1
        assert r.citations[0].url == "https://example.com"


# -- LLMAPIError ---------------------------------------------------------


class TestLLMAPIError:
    def test_basic(self):
        e = LLMAPIError("rate limited", status_code=429, is_rate_limit=True)
        assert e.status_code == 429
        assert e.is_rate_limit is True
        assert e.retry_after is None

    def test_with_retry_after(self):
        e = LLMAPIError("rate limited", retry_after=2.5, is_rate_limit=True)
        assert e.retry_after == 2.5

    # -- retryable property ------------------------------------------------

    def test_retryable_rate_limit_flag(self):
        e = LLMAPIError("rate limited", is_rate_limit=True)
        assert e.retryable is True

    def test_retryable_status_429(self):
        e = LLMAPIError("429 error", status_code=429)
        assert e.retryable is True

    def test_retryable_status_408(self):
        e = LLMAPIError("timeout", status_code=408)
        assert e.retryable is True

    def test_retryable_status_500(self):
        e = LLMAPIError("internal server error", status_code=500)
        assert e.retryable is True

    def test_retryable_status_503(self):
        e = LLMAPIError("service unavailable", status_code=503)
        assert e.retryable is True

    def test_not_retryable_status_400(self):
        e = LLMAPIError("bad request", status_code=400)
        assert e.retryable is False

    def test_not_retryable_status_401(self):
        e = LLMAPIError("unauthorized", status_code=401)
        assert e.retryable is False

    def test_not_retryable_status_403(self):
        e = LLMAPIError("forbidden", status_code=403)
        assert e.retryable is False

    def test_not_retryable_status_404(self):
        e = LLMAPIError("not found", status_code=404)
        assert e.retryable is False

    def test_not_retryable_status_422(self):
        e = LLMAPIError("unprocessable", status_code=422)
        assert e.retryable is False

    def test_not_retryable_no_status(self):
        e = LLMAPIError("generic error")
        assert e.retryable is False

    def test_retryable_override_true(self):
        """explicit retryable=True overrides the auto-logic."""
        e = LLMAPIError("bad req", status_code=400, retryable=True)
        assert e.retryable is True

    def test_retryable_override_false(self):
        """explicit retryable=False overrides the auto-logic."""
        e = LLMAPIError("rate limited", status_code=429, is_rate_limit=True, retryable=False)
        assert e.retryable is False

    def test_third_party_429_promoted(self):
        """Generic APIError with status_code=429 is treated as rate-limit retryable."""
        e = LLMAPIError("429 from third-party server", status_code=429, is_rate_limit=True)
        assert e.retryable is True
        assert e.is_rate_limit is True


# -- SDK max_retries=0 checks ---------------------------------------------


class TestSDKMaxRetries:
    """Verify that provider clients pass max_retries=0 to their SDKs."""

    @patch("openai.AsyncOpenAI")
    def test_openai_client_max_retries_zero(self, mock_cls):
        """OpenAIClient constructs AsyncOpenAI with max_retries=0."""
        client = OpenAIClient(api_key="key")
        client._get_client()
        call_kwargs = mock_cls.call_args.kwargs
        assert call_kwargs["max_retries"] == 0

    @patch("openai.AsyncOpenAI")
    def test_openai_client_with_base_url_max_retries_zero(self, mock_cls):
        """OpenAIClient (base_url) also passes max_retries=0."""
        client = OpenAIClient(api_key="key", base_url="http://localhost:11434/v1")
        client._get_client()
        call_kwargs = mock_cls.call_args.kwargs
        assert call_kwargs["max_retries"] == 0

    def test_anthropic_client_max_retries_zero(self):
        """AnthropicClient constructs AsyncAnthropic with max_retries=0."""
        import sys
        from unittest.mock import MagicMock

        mock_mod = MagicMock()
        mock_mod.AsyncAnthropic = MagicMock()
        sys.modules.setdefault("anthropic", mock_mod)

        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test-key")
        client._get_client()

        call_kwargs = mock_mod.AsyncAnthropic.call_args.kwargs
        assert call_kwargs["max_retries"] == 0


# -- Third-party 429 promoted to is_rate_limit ----------------------------


class TestThirdParty429Promotion:
    """Generic APIError with status_code=429 is promoted to is_rate_limit."""

    @pytest.mark.asyncio
    async def test_chat_completions_generic_429_promoted(self):
        """A third-party OpenAI-compatible server returning 429 via generic APIError
        is wrapped with is_rate_limit=True so the retry loop treats it as retryable."""
        from openai import APIError

        # Simulate a third-party server raising APIError (not RateLimitError) with 429
        exc = APIError(
            message="too many requests",
            request=MagicMock(),
            body=None,
        )
        exc.status_code = 429

        mock_inner = MagicMock()
        mock_inner.chat.completions.create = AsyncMock(side_effect=exc)

        client = OpenAIClient(api_key="test", base_url="http://third-party:8080/v1")
        client._client = mock_inner

        with pytest.raises(LLMAPIError) as exc_info:
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="my-model",
                temperature=0.0,
                max_tokens=10,
            )

        assert exc_info.value.status_code == 429
        assert exc_info.value.is_rate_limit is True
        assert exc_info.value.retryable is True


# -- LLMClient protocol check -------------------------------------------


class TestLLMClientProtocol:
    def test_openai_client_satisfies_protocol(self):
        client = OpenAIClient(api_key="test")
        assert isinstance(client, LLMClient)


# -- OpenAIClient (Responses API — native OpenAI) -----------------------


class TestOpenAIClientResponses:
    """Tests for native OpenAI using the Responses API (no base_url)."""

    @patch("openai.AsyncOpenAI")
    def test_lazy_client_creation(self, mock_cls):
        client = OpenAIClient(api_key="key123")
        assert client._client is None
        inner = client._get_client()
        mock_cls.assert_called_once_with(api_key="key123", max_retries=0)
        assert inner is mock_cls.return_value

    @pytest.mark.asyncio
    async def test_complete_success(self):
        mock_response = SimpleNamespace(
            output_text='{"f": 1}',
            output=[
                SimpleNamespace(
                    type="message",
                    content=[
                        SimpleNamespace(
                            type="output_text",
                            text='{"f": 1}',
                            annotations=[],
                        )
                    ],
                )
            ],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
        )
        mock_inner = MagicMock()
        mock_inner.responses.create = AsyncMock(return_value=mock_response)

        client = OpenAIClient(api_key="test")
        client._client = mock_inner

        result = await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="gpt-4.1-nano",
            temperature=0.2,
            max_tokens=100,
        )

        assert isinstance(result, LLMResponse)
        assert result.content == '{"f": 1}'
        assert result.usage.total_tokens == 15
        assert result.citations == []

    @pytest.mark.asyncio
    async def test_complete_with_structured_output(self):
        mock_response = SimpleNamespace(
            output_text="{}",
            output=[
                SimpleNamespace(
                    type="message",
                    content=[SimpleNamespace(type="output_text", text="{}", annotations=[])],
                )
            ],
            usage=None,
        )
        mock_inner = MagicMock()
        mock_inner.responses.create = AsyncMock(return_value=mock_response)

        client = OpenAIClient(api_key="test")
        client._client = mock_inner

        result = await client.complete(
            messages=[
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "hi"},
            ],
            model="test",
            temperature=0.0,
            max_tokens=10,
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "test_schema",
                    "strict": True,
                    "schema": {"type": "object", "properties": {}},
                },
            },
        )

        call_kwargs = mock_inner.responses.create.call_args.kwargs
        # System message extracted to instructions
        assert call_kwargs["instructions"] == "You are helpful."
        # Structured output via text.format (flattened)
        assert call_kwargs["text"]["format"]["type"] == "json_schema"
        assert call_kwargs["text"]["format"]["name"] == "test_schema"
        assert result.usage is None

    @pytest.mark.asyncio
    async def test_complete_with_tools(self):
        mock_response = SimpleNamespace(
            output_text='{"summary": "test"}',
            output=[
                SimpleNamespace(type="web_search_call", status="completed"),
                SimpleNamespace(
                    type="message",
                    content=[
                        SimpleNamespace(
                            type="output_text",
                            text='{"summary": "test"}',
                            annotations=[
                                SimpleNamespace(
                                    type="url_citation",
                                    url="https://example.com",
                                    title="Example",
                                    start_index=0,
                                    end_index=10,
                                ),
                            ],
                        )
                    ],
                ),
            ],
            usage=SimpleNamespace(input_tokens=20, output_tokens=10, total_tokens=30),
        )
        mock_inner = MagicMock()
        mock_inner.responses.create = AsyncMock(return_value=mock_response)

        client = OpenAIClient(api_key="test")
        client._client = mock_inner

        result = await client.complete(
            messages=[{"role": "user", "content": "search for news"}],
            model="gpt-4.1-mini",
            temperature=0.2,
            max_tokens=1000,
            tools=[{"type": "web_search"}],
        )

        call_kwargs = mock_inner.responses.create.call_args.kwargs
        assert call_kwargs["tools"] == [{"type": "web_search"}]
        assert len(result.citations) == 1
        assert result.citations[0].url == "https://example.com"
        assert result.citations[0].title == "Example"

    @pytest.mark.asyncio
    async def test_provider_kwargs_merged_at_top_level(self):
        """provider_kwargs are merged into the tool dict at top level and the key is stripped."""
        mock_response = SimpleNamespace(
            output_text='{"summary": "test"}',
            output=[
                SimpleNamespace(
                    type="message",
                    content=[
                        SimpleNamespace(
                            type="output_text",
                            text='{"summary": "test"}',
                            annotations=[],
                        )
                    ],
                )
            ],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
        )
        mock_inner = MagicMock()
        mock_inner.responses.create = AsyncMock(return_value=mock_response)

        client = OpenAIClient(api_key="test")
        client._client = mock_inner

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="gpt-4.1-mini",
            temperature=0.2,
            max_tokens=1000,
            tools=[
                {
                    "type": "web_search",
                    "provider_kwargs": {"search_context_size": "high"},
                }
            ],
        )

        call_kwargs = mock_inner.responses.create.call_args.kwargs
        tool = call_kwargs["tools"][0]
        assert tool["search_context_size"] == "high"
        assert "provider_kwargs" not in tool

    @pytest.mark.asyncio
    async def test_allowed_domains_nested_under_filters(self):
        """allowed_domains is translated to filters.allowed_domains for OpenAI."""
        mock_response = SimpleNamespace(
            output_text='{"f": "v"}',
            output=[
                SimpleNamespace(
                    type="message",
                    content=[
                        SimpleNamespace(type="output_text", text='{"f": "v"}', annotations=[])
                    ],
                )
            ],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
        )
        mock_inner = MagicMock()
        mock_inner.responses.create = AsyncMock(return_value=mock_response)

        client = OpenAIClient(api_key="test")
        client._client = mock_inner

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="gpt-4.1-mini",
            temperature=0.2,
            max_tokens=1000,
            tools=[
                {
                    "type": "web_search",
                    "allowed_domains": ["sec.gov", "reuters.com"],
                    "user_location": {"country": "GB", "city": "London"},
                }
            ],
        )

        call_kwargs = mock_inner.responses.create.call_args.kwargs
        tool = call_kwargs["tools"][0]
        # allowed_domains nested under filters
        assert tool["filters"] == {"allowed_domains": ["sec.gov", "reuters.com"]}
        assert "allowed_domains" not in tool
        # user_location wrapped with {"type": "approximate", ...}
        assert tool["user_location"] == {
            "type": "approximate",
            "country": "GB",
            "city": "London",
        }

    @pytest.mark.asyncio
    async def test_blocked_domains_mapped_max_searches_dropped(self, caplog):
        """blocked_domains goes under filters; max_searches warns and is dropped."""
        mock_response = SimpleNamespace(
            output_text='{"f": "v"}',
            output=[
                SimpleNamespace(
                    type="message",
                    content=[
                        SimpleNamespace(type="output_text", text='{"f": "v"}', annotations=[])
                    ],
                )
            ],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5, total_tokens=15),
        )
        mock_inner = MagicMock()
        mock_inner.responses.create = AsyncMock(return_value=mock_response)

        client = OpenAIClient(api_key="test")
        client._client = mock_inner

        with caplog.at_level(logging.WARNING):
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="gpt-4.1-mini",
                temperature=0.2,
                max_tokens=1000,
                tools=[
                    {
                        "type": "web_search",
                        "allowed_domains": ["sec.gov"],
                        "blocked_domains": ["reddit.com"],
                        "max_searches": 5,
                    }
                ],
            )

        call_kwargs = mock_inner.responses.create.call_args.kwargs
        tool = call_kwargs["tools"][0]
        assert tool["filters"] == {
            "allowed_domains": ["sec.gov"],
            "blocked_domains": ["reddit.com"],
        }
        assert "blocked_domains" not in tool
        assert "max_searches" not in tool
        assert "blocked_domains" not in caplog.text
        assert "max_searches" in caplog.text

    @pytest.mark.asyncio
    async def test_rate_limit_raises_llm_api_error(self):
        from openai import RateLimitError

        mock_response = MagicMock()
        mock_response.status_code = 429
        mock_response.headers = {"retry-after": "2.5"}

        exc = RateLimitError(
            message="Rate limit exceeded",
            response=mock_response,
            body=None,
        )

        mock_inner = MagicMock()
        mock_inner.responses.create = AsyncMock(side_effect=exc)

        client = OpenAIClient(api_key="test")
        client._client = mock_inner

        with pytest.raises(LLMAPIError) as exc_info:
            await client.complete(
                messages=[],
                model="test",
                temperature=0.0,
                max_tokens=10,
            )

        assert exc_info.value.is_rate_limit is True
        assert exc_info.value.status_code == 429
        assert exc_info.value.retry_after == 2.5

    @pytest.mark.asyncio
    async def test_timeout_raises_llm_api_error(self):
        from openai import APITimeoutError

        exc = APITimeoutError(request=MagicMock())

        mock_inner = MagicMock()
        mock_inner.responses.create = AsyncMock(side_effect=exc)

        client = OpenAIClient(api_key="test")
        client._client = mock_inner

        with pytest.raises(LLMAPIError) as exc_info:
            await client.complete(
                messages=[],
                model="test",
                temperature=0.0,
                max_tokens=10,
            )

        assert exc_info.value.status_code == 408


# -- OpenAIClient (Chat Completions — base_url providers) ----------------


class TestOpenAIClientChatCompletions:
    """Tests for base_url providers using the Chat Completions API fallback."""

    @patch("openai.AsyncOpenAI")
    def test_base_url_passed_to_sdk(self, mock_cls):
        client = OpenAIClient(api_key="key", base_url="http://localhost:11434/v1")
        client._get_client()
        mock_cls.assert_called_once_with(
            api_key="key", base_url="http://localhost:11434/v1", max_retries=0
        )

    @pytest.mark.asyncio
    async def test_complete_uses_chat_completions(self):
        mock_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content='{"f": 1}'))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )
        mock_inner = MagicMock()
        mock_inner.chat.completions.create = AsyncMock(return_value=mock_response)

        client = OpenAIClient(api_key="test", base_url="http://localhost:11434/v1")
        client._client = mock_inner

        result = await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="llama3",
            temperature=0.2,
            max_tokens=100,
        )

        mock_inner.chat.completions.create.assert_called_once()
        assert result.content == '{"f": 1}'
        assert result.usage.total_tokens == 15

    @pytest.mark.asyncio
    async def test_complete_with_response_format(self):
        mock_response = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))],
            usage=None,
        )
        mock_inner = MagicMock()
        mock_inner.chat.completions.create = AsyncMock(return_value=mock_response)

        client = OpenAIClient(api_key="test", base_url="http://localhost:11434/v1")
        client._client = mock_inner

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="test",
            temperature=0.0,
            max_tokens=10,
            response_format={"type": "json_object"},
        )

        call_kwargs = mock_inner.chat.completions.create.call_args.kwargs
        assert call_kwargs["response_format"] == {"type": "json_object"}


# -- AnthropicClient --------------------------------------------------------


class TestAnthropicClient:
    """Test Anthropic adapter — structured outputs via output_config.format.

    The ``anthropic`` package is an optional extra, so we inject a fake module
    into ``sys.modules`` to satisfy the deferred ``from anthropic import ...``
    inside ``complete()``.
    """

    @staticmethod
    def _install_mock_anthropic():
        """Install a minimal mock ``anthropic`` package into sys.modules."""
        import sys

        mock_mod = MagicMock()
        # Provide the exception classes the adapter imports
        mock_mod.APIError = type("APIError", (Exception,), {})
        mock_mod.APITimeoutError = type("APITimeoutError", (Exception,), {})
        mock_mod.RateLimitError = type("RateLimitError", (Exception,), {})
        mock_mod.AsyncAnthropic = MagicMock()
        sys.modules.setdefault("anthropic", mock_mod)
        return mock_mod

    @pytest.mark.asyncio
    async def test_json_schema_translated_to_output_config(self):
        """json_schema response_format → Anthropic output_config.format."""
        self._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        schema = {
            "type": "object",
            "properties": {"f1": {"type": "string"}},
            "required": ["f1"],
            "additionalProperties": False,
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "enrichment_result",
                "schema": schema,
                "strict": True,
            },
        }

        mock_response = SimpleNamespace(
            content=[SimpleNamespace(text='{"f1": "val"}', type="text", citations=None)],
            usage=SimpleNamespace(
                input_tokens=10,
                output_tokens=5,
                cache_creation_input_tokens=7,
                cache_read_input_tokens=3,
            ),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        result = await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=1000,
            response_format=response_format,
        )

        call_kwargs = mock_inner.messages.create.call_args.kwargs
        assert "output_config" in call_kwargs
        assert call_kwargs["output_config"]["format"]["type"] == "json_schema"
        assert call_kwargs["output_config"]["format"]["schema"] == schema
        assert result.content == '{"f1": "val"}'
        assert result.usage.total_tokens == 25
        assert result.usage.cache_write_tokens == 7
        assert result.usage.cache_read_tokens == 3

    @pytest.mark.asyncio
    async def test_cache_tokens_included_in_total_tokens(self):
        """Issue #108: cache tokens are carried into UsageInfo and summed in total_tokens."""
        self._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_response = SimpleNamespace(
            content=[SimpleNamespace(text="ok", type="text", citations=None)],
            usage=SimpleNamespace(
                input_tokens=120,
                output_tokens=1420,
                cache_creation_input_tokens=95537,
                cache_read_input_tokens=0,
            ),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        result = await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-5",
            temperature=0.2,
            max_tokens=1000,
        )

        assert result.usage.prompt_tokens == 120
        assert result.usage.completion_tokens == 1420
        assert result.usage.cache_write_tokens == 95537
        assert result.usage.cache_read_tokens == 0
        assert result.usage.total_tokens == 97077

    @pytest.mark.asyncio
    async def test_missing_cache_fields_default_to_zero(self):
        """Usage without cache fields still produces total_tokens = input + output."""
        self._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_response = SimpleNamespace(
            content=[SimpleNamespace(text="ok", type="text", citations=None)],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        result = await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=1000,
        )

        assert result.usage.total_tokens == 15
        assert result.usage.cache_write_tokens == 0
        assert result.usage.cache_read_tokens == 0

    @pytest.mark.asyncio
    async def test_cached_system_block_is_identical_across_rows(self):
        """Issue #107: the cache_control block must not change between rows.

        Anthropic reads a cached prefix only on an exact match.  Before the
        prompt split, the row's own JSON was inside this block, so every call
        wrote a fresh entry (1.25x input) and none was ever read (0.1x).
        """
        self._install_mock_anthropic()
        from accrue.steps.base import StepContext
        from accrue.steps.llm import LLMStep
        from accrue.steps.providers.anthropic import AnthropicClient

        def _resp(cache_write: int, cache_read: int):
            return SimpleNamespace(
                content=[SimpleNamespace(text='{"f1": "v"}', type="text", citations=None)],
                usage=SimpleNamespace(
                    input_tokens=40,
                    output_tokens=10,
                    cache_creation_input_tokens=cache_write,
                    cache_read_input_tokens=cache_read,
                ),
            )

        mock_inner = MagicMock()
        # Cold call writes the prefix; warm call reads it back.
        mock_inner.messages.create = AsyncMock(side_effect=[_resp(19000, 0), _resp(0, 19000)])

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        step = LLMStep(
            name="analyze",
            fields={"f1": "Estimate something"},
            client=client,
            model="claude-sonnet-5-5",
            system_prompt_header="A long static domain briefing.",
        )

        usages = []
        for row in ({"company": "Acme"}, {"company": "Globex"}):
            ctx = StepContext(row=row, fields={}, prior_results={})
            messages, kwargs = step.build_messages(ctx)
            resp = await client.complete(
                messages=messages,
                model=kwargs["model"],
                temperature=kwargs["temperature"],
                max_tokens=kwargs["max_tokens"],
            )
            usages.append(resp.usage)

        first, second = mock_inner.messages.create.call_args_list
        cached_a = first.kwargs["system"][0]
        cached_b = second.kwargs["system"][0]

        assert cached_a["cache_control"] == {"type": "ephemeral"}
        assert cached_a["text"] == cached_b["text"]
        assert "Acme" not in cached_a["text"]
        assert "Globex" not in cached_b["text"]
        # The row data still reaches the model — via the user message.
        assert "Acme" in first.kwargs["messages"][-1]["content"]
        assert "Globex" in second.kwargs["messages"][-1]["content"]

        # A stable prefix is what makes cache_read_tokens non-zero at all.
        assert usages[0].cache_write_tokens == 19000
        assert usages[0].cache_read_tokens == 0
        assert usages[1].cache_write_tokens == 0
        assert usages[1].cache_read_tokens == 19000

    @pytest.mark.asyncio
    async def test_json_object_ignored(self):
        """json_object has no Anthropic equivalent — no output_config set."""
        self._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_response = SimpleNamespace(
            content=[SimpleNamespace(text='{"f1": "val"}', type="text", citations=None)],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=1000,
            response_format={"type": "json_object"},
        )

        call_kwargs = mock_inner.messages.create.call_args.kwargs
        assert "output_config" not in call_kwargs

    @pytest.mark.asyncio
    async def test_none_response_format_no_output_config(self):
        """No response_format → no output_config."""
        self._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_response = SimpleNamespace(
            content=[SimpleNamespace(text="hello", type="text", citations=None)],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=1000,
        )

        call_kwargs = mock_inner.messages.create.call_args.kwargs
        assert "output_config" not in call_kwargs

    @pytest.mark.asyncio
    async def test_tools_keep_structured_outputs(self):
        """With web search, output_config.format is still sent (checked against the API)."""
        self._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        schema = {
            "type": "object",
            "properties": {"f1": {"type": "string"}},
            "required": ["f1"],
            "additionalProperties": False,
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "test", "schema": schema, "strict": True},
        }

        mock_response = SimpleNamespace(
            content=[SimpleNamespace(text='{"f1": "val"}', type="text", citations=None)],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=1000,
            response_format=response_format,
            tools=[{"type": "web_search"}],
        )

        call_kwargs = mock_inner.messages.create.call_args.kwargs
        assert call_kwargs["output_config"] == {"format": {"type": "json_schema", "schema": schema}}
        assert "tools" in call_kwargs
        assert call_kwargs["tools"][0]["type"] == "web_search_20250305"

    @pytest.mark.asyncio
    async def test_web_search_tool_translation(self):
        """web_search tool is translated to web_search_20250305 with all config."""
        self._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_response = SimpleNamespace(
            content=[SimpleNamespace(text='{"f1": "val"}', type="text", citations=None)],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=1000,
            tools=[
                {
                    "type": "web_search",
                    "allowed_domains": ["example.com"],
                    "blocked_domains": ["bad.com"],
                    "user_location": {"country": "US", "city": "NYC"},
                    "max_searches": 3,
                }
            ],
        )

        call_kwargs = mock_inner.messages.create.call_args.kwargs
        tool = call_kwargs["tools"][0]
        assert tool["type"] == "web_search_20250305"
        assert tool["name"] == "web_search"
        assert tool["allowed_domains"] == ["example.com"]
        assert tool["blocked_domains"] == ["bad.com"]
        assert tool["user_location"] == {
            "type": "approximate",
            "country": "US",
            "city": "NYC",
        }
        assert tool["max_uses"] == 3

    @pytest.mark.asyncio
    async def test_provider_kwargs_merged_into_server_tool(self):
        """provider_kwargs are merged into the Anthropic server tool dict."""
        self._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_response = SimpleNamespace(
            content=[SimpleNamespace(text='{"f1": "val"}', type="text", citations=None)],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=1000,
            tools=[
                {
                    "type": "web_search",
                    "provider_kwargs": {"custom_param": "value"},
                }
            ],
        )

        call_kwargs = mock_inner.messages.create.call_args.kwargs
        tool = call_kwargs["tools"][0]
        assert tool["custom_param"] == "value"
        assert "provider_kwargs" not in tool

    @pytest.mark.asyncio
    async def test_citation_extraction(self):
        """Citations are extracted from web_search_result_location blocks."""
        self._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_response = SimpleNamespace(
            content=[
                SimpleNamespace(type="text", text="I'll search for that.", citations=None),
                SimpleNamespace(
                    type="server_tool_use",
                    id="srvtoolu_123",
                    name="web_search",
                    input={"query": "test"},
                ),
                SimpleNamespace(
                    type="web_search_tool_result",
                    tool_use_id="srvtoolu_123",
                    content=[],
                ),
                SimpleNamespace(
                    type="text",
                    text="Based on search results, here is the answer.",
                    citations=[
                        SimpleNamespace(
                            type="web_search_result_location",
                            url="https://example.com/article",
                            title="Example Article",
                            cited_text="The answer is 42.",
                            encrypted_index="abc123",
                        ),
                    ],
                ),
            ],
            usage=SimpleNamespace(input_tokens=100, output_tokens=50),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        result = await client.complete(
            messages=[{"role": "user", "content": "search"}],
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=1000,
            tools=[{"type": "web_search"}],
        )

        assert result.content == "I'll search for that.Based on search results, here is the answer."
        assert len(result.citations) == 1
        assert result.citations[0].url == "https://example.com/article"
        assert result.citations[0].title == "Example Article"
        assert result.citations[0].snippet == "The answer is 42."

    @pytest.mark.asyncio
    async def test_sources_from_search_results_without_citations(self, caplog):
        """Strict output returns no inline citations: sources come from the results."""
        self._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        schema = {"type": "object", "properties": {"f1": {"type": "string"}}}
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "test", "schema": schema, "strict": True},
        }
        result_block = SimpleNamespace(
            type="web_search_tool_result",
            content=[
                SimpleNamespace(type="web_search_result", url="https://a.test/1", title="A"),
                SimpleNamespace(type="web_search_result", url="https://b.test/2", title="B"),
                SimpleNamespace(type="web_search_result", url="https://a.test/1", title="A"),
            ],
        )
        errored_block = SimpleNamespace(
            type="web_search_tool_result",
            content=SimpleNamespace(type="web_search_tool_result_error", error_code="unavailable"),
        )
        mock_response = SimpleNamespace(
            content=[
                result_block,
                errored_block,
                SimpleNamespace(text='{"f1": "val"}', type="text", citations=None),
            ],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            result = await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="claude-sonnet-5-5",
                temperature=1.0,
                max_tokens=1000,
                response_format=response_format,
                tools=[{"type": "web_search"}],
            )

        assert [c.url for c in result.citations] == ["https://a.test/1", "https://b.test/2"]
        assert result.citations[1].title == "B"
        assert "incompatible" not in caplog.text


# -- AnthropicClient temperature handling (issue #109) -----------------------


# Models that removed the sampling parameters: any explicit temperature 400s.
NO_TEMPERATURE_MODELS = [
    "claude-sonnet-5",
    "claude-opus-5",
    "claude-fable-5",
    "claude-mythos-5",
    "claude-sonnet-5-20260101",  # hypothetical dated snapshot
    "claude-opus-5-1",  # hypothetical point release
    "anthropic.claude-sonnet-5",  # Bedrock-style vendor prefix
    "us.anthropic.claude-sonnet-5-v1:0",
    "Claude-Sonnet-5",  # case-insensitive
    "claude-opus-4-7",
    "claude-opus-4-8",
]

# Models that still accept an explicit temperature.  Several of these contain a
# "5" and are the regression cases the family-prefix match must not swallow.
TEMPERATURE_MODELS = [
    "claude-3-5-sonnet-20241022",
    "claude-3-5-haiku-20241022",
    "claude-sonnet-4-5",
    "claude-sonnet-4-5-20250929",
    "claude-haiku-4-5",
    "claude-opus-4-5-20251101",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
    "claude-3-opus-20240229",
    "claude-opus-4-1-20250805",
    "claude-sonnet-4-20250514",
]


class TestSupportsTemperature:
    """The model-family predicate behind the temperature omission."""

    @pytest.mark.parametrize("model", NO_TEMPERATURE_MODELS)
    def test_rejects_models_without_temperature_support(self, model):
        from accrue.steps.providers.anthropic import _supports_temperature

        assert _supports_temperature(model) is False

    @pytest.mark.parametrize("model", TEMPERATURE_MODELS)
    def test_allows_models_with_temperature_support(self, model):
        from accrue.steps.providers.anthropic import _supports_temperature

        assert _supports_temperature(model) is True


class TestAnthropicTemperature:
    """Issue #109: Claude 5 (and Opus 4.7/4.8) 400 on an explicit temperature."""

    @staticmethod
    def _mock_inner():
        mock_response = SimpleNamespace(
            content=[SimpleNamespace(text='{"f1": "val"}', type="text", citations=None)],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(return_value=mock_response)
        return mock_inner

    async def _complete(self, model, temperature, mock_inner=None):
        TestAnthropicClient._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        client._client = mock_inner or self._mock_inner()
        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model=model,
            temperature=temperature,
            max_tokens=1000,
        )
        return client, client._client.messages.create.call_args.kwargs

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["claude-sonnet-5", "claude-opus-5", "claude-fable-5"])
    async def test_claude_5_receives_no_temperature(self, model):
        """The reported failure: no temperature reaches the API for Claude 5."""
        _, call_kwargs = await self._complete(model, 0.2)

        assert "temperature" not in call_kwargs
        assert call_kwargs["model"] == model
        assert call_kwargs["max_tokens"] == 1000

    @pytest.mark.asyncio
    async def test_claude_4_still_receives_temperature(self):
        """Sent in ``extra_body``: anthropic>=1.0 dropped the ``temperature`` kwarg
        from ``messages.create()``, and the body is where every SDK version puts it."""
        _, call_kwargs = await self._complete("claude-sonnet-4-5-20250929", 0.2)

        assert "temperature" not in call_kwargs
        assert call_kwargs["extra_body"] == {"temperature": 0.2}

    @pytest.mark.asyncio
    async def test_none_temperature_is_never_sent(self):
        """``None`` means "do not send" even on a model that supports it."""
        _, call_kwargs = await self._complete("claude-sonnet-4-5-20250929", None)

        assert "temperature" not in call_kwargs

    @pytest.mark.asyncio
    async def test_provider_kwargs_can_still_force_temperature(self):
        """The documented escape hatch wins over the automatic omission."""
        TestAnthropicClient._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        client._client = self._mock_inner()
        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="claude-sonnet-5",
            temperature=0.2,
            max_tokens=1000,
            provider_kwargs={"temperature": 1.0},
        )

        call_kwargs = client._client.messages.create.call_args.kwargs
        assert call_kwargs["extra_body"]["temperature"] == 1.0

    @pytest.mark.asyncio
    async def test_no_warning_when_provider_kwargs_supplies_a_temperature(self, caplog):
        """Nothing is dropped when the escape hatch puts a temperature back."""
        TestAnthropicClient._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        client._client = self._mock_inner()
        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="claude-sonnet-5",
                temperature=0.2,
                max_tokens=1000,
                provider_kwargs={"temperature": 0.9},
            )

        assert client._client.messages.create.call_args.kwargs["extra_body"]["temperature"] == 0.9
        assert "does not accept an explicit temperature" not in caplog.text

    @pytest.mark.asyncio
    async def test_warns_once_when_a_meaningful_value_is_dropped(self, caplog):
        TestAnthropicClient._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = self._mock_inner()
        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            for _ in range(3):
                await client.complete(
                    messages=[{"role": "user", "content": "hi"}],
                    model="claude-sonnet-5",
                    temperature=0.2,
                    max_tokens=1000,
                )

        warnings = [r for r in caplog.records if "does not accept an explicit" in r.message]
        assert len(warnings) == 1
        assert "claude-sonnet-5" in caplog.text

    @pytest.mark.asyncio
    async def test_warn_once_is_per_client_instance(self, caplog):
        """Mirrors the grounding-schema warning's scope: once per pipeline run."""
        TestAnthropicClient._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        for _ in range(2):
            caplog.clear()
            client = AnthropicClient(api_key="test")
            client._client = self._mock_inner()
            with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
                await client.complete(
                    messages=[{"role": "user", "content": "hi"}],
                    model="claude-sonnet-5",
                    temperature=0.2,
                    max_tokens=1000,
                )
            assert "does not accept an explicit temperature" in caplog.text

    @pytest.mark.asyncio
    async def test_no_warning_when_dropping_the_models_own_default(self, caplog):
        """Dropping 1.0 changes nothing — the API accepts it because it is the default."""
        TestAnthropicClient._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        client._client = self._mock_inner()
        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="claude-sonnet-5",
                temperature=1.0,
                max_tokens=1000,
            )

        assert "does not accept an explicit temperature" not in caplog.text

    @pytest.mark.asyncio
    async def test_no_warning_for_a_supported_model(self, caplog):
        TestAnthropicClient._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        client._client = self._mock_inner()
        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="claude-sonnet-4-5-20250929",
                temperature=0.2,
                max_tokens=1000,
            )

        assert "does not accept an explicit temperature" not in caplog.text

    @staticmethod
    async def _complete_raising(model, message, provider_kwargs=None):
        """Run ``complete()`` against a client whose SDK call raises *message*.

        Installs a dedicated mock ``anthropic`` module so the ``APIError`` class
        the adapter imports is the one raised here — ``_install_mock_anthropic``
        uses ``setdefault``, so whichever module landed in ``sys.modules`` first
        wins and may not carry real exception classes.
        """
        import sys

        mock_mod = MagicMock()
        mock_mod.APIError = type("APIError", (Exception,), {})
        mock_mod.APITimeoutError = type("APITimeoutError", (Exception,), {})
        mock_mod.RateLimitError = type("RateLimitError", (Exception,), {})
        mock_mod.AsyncAnthropic = MagicMock()

        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            from accrue.steps.providers.anthropic import AnthropicClient

            mock_inner = MagicMock()
            mock_inner.messages.create = AsyncMock(side_effect=mock_mod.APIError(message))
            client = AnthropicClient(api_key="test")
            client._client = mock_inner

            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model=model,
                temperature=0.2,
                max_tokens=1000,
                provider_kwargs=provider_kwargs,
            )

    @pytest.mark.asyncio
    async def test_temperature_400_gets_an_actionable_hint(self):
        """A temperature forced through provider_kwargs fails with accrue's guidance."""
        with pytest.raises(LLMAPIError) as exc_info:
            await self._complete_raising(
                "claude-sonnet-9",
                "`temperature` is deprecated for this model.",
                provider_kwargs={"temperature": 0.2},
            )

        assert "rejects an explicit temperature" in str(exc_info.value)
        assert "claude-sonnet-9" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_unrelated_400_gets_no_temperature_hint(self):
        with pytest.raises(LLMAPIError) as exc_info:
            await self._complete_raising("claude-sonnet-4-5", "credit balance too low")

        assert "rejects an explicit temperature" not in str(exc_info.value)
        assert "credit balance too low" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_no_hint_when_no_temperature_was_sent(self):
        """A temperature error we did not cause must not be blamed on our knob."""
        with pytest.raises(LLMAPIError) as exc_info:
            await self._complete_raising(
                "claude-sonnet-5", "`temperature` is deprecated for this model."
            )

        assert "rejects an explicit temperature" not in str(exc_info.value)


# -- AnthropicClient: API version 2026-10-21 and the retry fallback (#190) ---


def _anthropic_mock_module():
    """A mock ``anthropic`` module whose ``APIError`` carries a status code."""
    mock_mod = MagicMock()

    class APIError(Exception):
        def __init__(self, message, status_code=None):
            super().__init__(message)
            self.status_code = status_code

    mock_mod.APIError = APIError
    mock_mod.APITimeoutError = type("APITimeoutError", (APIError,), {})
    mock_mod.RateLimitError = type("RateLimitError", (APIError,), {})
    mock_mod.AsyncAnthropic = MagicMock()
    return mock_mod


def _ok_response():
    return SimpleNamespace(
        content=[SimpleNamespace(text='{"f1": "val"}', type="text", citations=None)],
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


class TestAnthropicApiVersionTemperature:
    """#190: anthropic>=2.0 sends API version 2026-10-21, which rejects
    ``temperature`` on every model (``temperature: Extra inputs are not permitted``)."""

    REJECTION = "Error code: 400 - temperature: Extra inputs are not permitted"

    @staticmethod
    def _client(mock_mod, side_effect=None, api_version=None):
        from accrue.steps.providers.anthropic import AnthropicClient

        inner = MagicMock()
        if api_version is not None:
            inner.default_headers = {"anthropic-version": api_version}
        inner.messages.create = AsyncMock(side_effect=side_effect or [_ok_response()] * 5)
        client = AnthropicClient(api_key="test")
        client._client = inner
        return client

    @staticmethod
    async def _call(client, model="claude-haiku-4-5", provider_kwargs=None, temperature=0.2):
        return await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model=model,
            temperature=temperature,
            max_tokens=1000,
            provider_kwargs=provider_kwargs,
        )

    @pytest.mark.asyncio
    async def test_new_api_version_sends_no_temperature_on_claude_4(self, caplog):
        """The reported failure: claude-haiku-4-5 on the SDK's 2026-10-21 default."""
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = self._client(mock_mod, api_version="2026-10-21")
            with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
                await self._call(client)

        call_kwargs = client._client.messages.create.call_args.kwargs
        assert "temperature" not in call_kwargs
        assert "extra_body" not in call_kwargs
        assert client._client.messages.create.await_count == 1
        assert "does not accept an explicit temperature" in caplog.text

    @pytest.mark.asyncio
    async def test_old_api_version_keeps_temperature_on_claude_4(self):
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = self._client(mock_mod, api_version="2023-06-01")
            await self._call(client)

        assert client._client.messages.create.call_args.kwargs["extra_body"] == {"temperature": 0.2}

    @pytest.mark.asyncio
    async def test_extra_headers_can_pin_the_old_api_version(self):
        """A per-request anthropic-version override wins over the client default."""
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = self._client(mock_mod, api_version="2026-10-21")
            await self._call(
                client, provider_kwargs={"extra_headers": {"anthropic-version": "2023-06-01"}}
            )

        call_kwargs = client._client.messages.create.call_args.kwargs
        assert call_kwargs["extra_body"] == {"temperature": 0.2}
        assert call_kwargs["extra_headers"] == {"anthropic-version": "2023-06-01"}

    @pytest.mark.asyncio
    async def test_provider_kwargs_temperature_still_sent_on_new_api_version(self):
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = self._client(mock_mod, api_version="2026-10-21")
            await self._call(client, provider_kwargs={"temperature": 0.5})

        assert client._client.messages.create.call_args.kwargs["extra_body"] == {"temperature": 0.5}

    @pytest.mark.asyncio
    async def test_rejected_temperature_is_retried_once_and_remembered(self, caplog):
        """Unreadable version: the 400 triggers one retry, then the model is known."""
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = self._client(
                mock_mod,
                side_effect=[
                    mock_mod.APIError(self.REJECTION, status_code=400),
                    _ok_response(),
                    _ok_response(),
                ],
            )
            with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
                first = await self._call(client)
                await self._call(client)

        create = client._client.messages.create
        assert first.content == '{"f1": "val"}'
        assert create.await_count == 3
        assert create.await_args_list[0].kwargs["extra_body"] == {"temperature": 0.2}
        assert "extra_body" not in create.await_args_list[1].kwargs
        assert "extra_body" not in create.await_args_list[2].kwargs  # remembered, no new 400
        warnings = [r for r in caplog.records if "does not accept an explicit" in r.message]
        assert len(warnings) == 1

    @pytest.mark.asyncio
    async def test_retry_keeps_other_extra_body_entries(self):
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = self._client(
                mock_mod,
                side_effect=[mock_mod.APIError(self.REJECTION, status_code=400), _ok_response()],
            )
            await self._call(client, provider_kwargs={"extra_body": {"foo": 1}})

        create = client._client.messages.create
        assert create.await_args_list[0].kwargs["extra_body"] == {"foo": 1, "temperature": 0.2}
        assert create.await_args_list[1].kwargs["extra_body"] == {"foo": 1}

    @pytest.mark.asyncio
    async def test_extra_body_temperature_is_the_users_and_not_retried(self):
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = self._client(
                mock_mod, side_effect=mock_mod.APIError(self.REJECTION, status_code=400)
            )
            with pytest.raises(LLMAPIError):
                await self._call(
                    client,
                    model="claude-sonnet-4-6",
                    provider_kwargs={"extra_body": {"temperature": 0.5}},
                )

        create = client._client.messages.create
        assert create.await_count == 1
        assert create.call_args.kwargs["extra_body"] == {"temperature": 0.5}

    @pytest.mark.asyncio
    async def test_retry_happens_only_once(self):
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = self._client(
                mock_mod, side_effect=mock_mod.APIError(self.REJECTION, status_code=400)
            )
            with pytest.raises(LLMAPIError):
                await self._call(client)

        assert client._client.messages.create.await_count == 2

    @pytest.mark.asyncio
    async def test_user_temperature_is_not_retried_away(self):
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = self._client(
                mock_mod, side_effect=mock_mod.APIError(self.REJECTION, status_code=400)
            )
            with pytest.raises(LLMAPIError) as exc_info:
                await self._call(client, provider_kwargs={"temperature": 0.5})

        assert client._client.messages.create.await_count == 1
        assert "rejects an explicit temperature" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_other_errors_mentioning_temperature_are_not_retried(self):
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = self._client(
                mock_mod, side_effect=mock_mod.APIError("temperature overload", status_code=529)
            )
            with pytest.raises(LLMAPIError):
                await self._call(client)

        assert client._client.messages.create.await_count == 1

    def test_reads_the_real_sdk_default_header(self):
        """Guards the attribute the gate reads, against the installed SDK."""
        from importlib.metadata import PackageNotFoundError, version

        try:
            version("anthropic")
        except PackageNotFoundError:
            pytest.skip("anthropic not installed")
        from accrue.steps.providers.anthropic import _api_version

        with patch.dict(sys.modules):
            for name in [m for m in sys.modules if m == "anthropic" or m.startswith("anthropic.")]:
                del sys.modules[name]
            import anthropic

            client = anthropic.AsyncAnthropic(api_key="test")
            version = _api_version(client, None)

        assert isinstance(version, str)
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", version)


class TestAnthropicOutputConfigMerge:
    """#188: provider_kwargs output_config merges with accrue's format."""

    SCHEMA = {"type": "object", "properties": {"f1": {"type": "string"}}}
    RESPONSE_FORMAT = {"type": "json_schema", "json_schema": {"name": "r", "schema": SCHEMA}}

    @pytest.mark.asyncio
    async def test_effort_keeps_the_schema(self):
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = TestAnthropicApiVersionTemperature._client(mock_mod)
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="claude-sonnet-5-5",
                temperature=None,
                max_tokens=1000,
                response_format=self.RESPONSE_FORMAT,
                provider_kwargs={"output_config": {"effort": "low"}},
            )

        output_config = client._client.messages.create.call_args.kwargs["output_config"]
        assert output_config == {
            "format": {"type": "json_schema", "schema": self.SCHEMA},
            "effort": "low",
        }

    @pytest.mark.asyncio
    async def test_output_config_without_a_schema_passes_through(self):
        mock_mod = _anthropic_mock_module()
        with patch.dict(sys.modules, {"anthropic": mock_mod}):
            client = TestAnthropicApiVersionTemperature._client(mock_mod)
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="claude-sonnet-5-5",
                temperature=None,
                max_tokens=1000,
                provider_kwargs={"output_config": {"effort": "low"}},
            )

        assert client._client.messages.create.call_args.kwargs["output_config"] == {"effort": "low"}

    def test_user_format_wins(self):
        from accrue.steps.providers.anthropic import _merge_provider_kwargs

        params = {"output_config": {"format": {"type": "json_schema", "schema": {}}}}
        _merge_provider_kwargs(params, {"output_config": {"format": {"type": "custom"}}})

        assert params["output_config"] == {"format": {"type": "custom"}}


# -- GoogleClient -----------------------------------------------------------


class TestGoogleClient:
    """Test Google Gemini adapter — structured outputs via response_json_schema.

    The ``google-genai`` package is an optional extra, so we inject a fake module
    into ``sys.modules`` to satisfy the deferred ``from google.genai import types``
    inside ``complete()``.
    """

    @staticmethod
    def _install_mock_google():
        """Install minimal mock ``google.genai`` package into sys.modules."""
        import sys

        mock_types = MagicMock()
        mock_types.GenerateContentConfig = lambda **kw: kw
        mock_types.GoogleSearch = lambda **kw: {"google_search": True, **kw}
        mock_types.Tool = lambda **kw: {"tool": True, **kw}

        mock_genai = MagicMock()
        mock_genai.types = mock_types
        mock_genai.Client = MagicMock()

        # google is a namespace package — install all levels
        sys.modules.setdefault("google", MagicMock())
        sys.modules.setdefault("google.genai", mock_genai)
        sys.modules.setdefault("google.genai.types", mock_types)
        return mock_types

    @pytest.mark.asyncio
    async def test_json_schema_translated_to_response_json_schema(self):
        """json_schema → response_mime_type + response_json_schema."""
        self._install_mock_google()
        from accrue.steps.providers.google import GoogleClient

        schema = {
            "type": "object",
            "properties": {"f1": {"type": "string"}},
            "required": ["f1"],
            "additionalProperties": False,
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {
                "name": "enrichment_result",
                "schema": schema,
                "strict": True,
            },
        }

        mock_response = SimpleNamespace(
            text='{"f1": "val"}',
            candidates=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
            ),
        )
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = GoogleClient(api_key="test")
        client._client = mock_client

        result = await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="gemini-2.5-flash",
            temperature=0.2,
            max_tokens=1000,
            response_format=response_format,
        )

        call_args = mock_client.aio.models.generate_content.call_args
        config = call_args.kwargs["config"]
        assert config["response_mime_type"] == "application/json"
        assert config["response_json_schema"] == schema
        assert result.content == '{"f1": "val"}'

    @pytest.mark.asyncio
    async def test_json_object_sets_mime_type_only(self):
        """json_object → response_mime_type only, no schema."""
        self._install_mock_google()
        from accrue.steps.providers.google import GoogleClient

        mock_response = SimpleNamespace(
            text='{"f1": "val"}',
            candidates=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
            ),
        )
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = GoogleClient(api_key="test")
        client._client = mock_client

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="gemini-2.5-flash",
            temperature=0.2,
            max_tokens=1000,
            response_format={"type": "json_object"},
        )

        call_args = mock_client.aio.models.generate_content.call_args
        config = call_args.kwargs["config"]
        assert config["response_mime_type"] == "application/json"
        assert "response_json_schema" not in config

    @pytest.mark.asyncio
    async def test_tools_disable_structured_outputs(self):
        """When tools are passed, response_json_schema is NOT set (Gemini 2.x compat)."""
        self._install_mock_google()
        from accrue.steps.providers.google import GoogleClient

        schema = {
            "type": "object",
            "properties": {"f1": {"type": "string"}},
            "required": ["f1"],
        }
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "test", "schema": schema, "strict": True},
        }

        mock_response = SimpleNamespace(
            text='{"f1": "val"}',
            candidates=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
            ),
        )
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = GoogleClient(api_key="test")
        client._client = mock_client

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="gemini-2.5-flash",
            temperature=0.2,
            max_tokens=1000,
            response_format=response_format,
            tools=[{"type": "web_search"}],
        )

        call_args = mock_client.aio.models.generate_content.call_args
        config = call_args.kwargs["config"]
        # Still sets mime type for JSON output via prompting
        assert config["response_mime_type"] == "application/json"
        # But no schema constraint
        assert "response_json_schema" not in config
        # Tools are set
        assert "tools" in config

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["gemini-3.1-flash-lite", "gemini-2.5-flash-lite"])
    async def test_no_schema_with_search(self, model):
        """With google_search the schema is not sent on any Gemini version yet."""
        self._install_mock_google()
        from accrue.steps.providers.google import GoogleClient

        schema = {"type": "object", "properties": {"f1": {"type": "string"}}}
        response_format = {
            "type": "json_schema",
            "json_schema": {"name": "test", "schema": schema, "strict": True},
        }
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=SimpleNamespace(text="{}", candidates=None, usage_metadata=None)
        )
        client = GoogleClient(api_key="test")
        client._client = mock_client

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model=model,
            temperature=1.0,
            max_tokens=100,
            response_format=response_format,
            tools=[{"type": "web_search"}],
        )

        config = mock_client.aio.models.generate_content.call_args.kwargs["config"]
        assert config["response_mime_type"] == "application/json"
        assert "response_json_schema" not in config

    @pytest.mark.asyncio
    async def test_unsupported_search_options_warn(self, caplog):
        """Google Search has no allow-list, location or search cap: each warns."""
        self._install_mock_google()
        from accrue.steps.providers.google import GoogleClient

        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(
            return_value=SimpleNamespace(text="hi", candidates=None, usage_metadata=None)
        )
        client = GoogleClient(api_key="test")
        client._client = mock_client
        tool = {
            "type": "web_search",
            "allowed_domains": ["a.test"],
            "user_location": {"country": "GB"},
            "max_searches": 2,
        }
        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.google"):
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="gemini-3.1-flash-lite",
                temperature=1.0,
                max_tokens=100,
                tools=[tool],
            )
        for option in ("allowed_domains", "user_location", "max_searches"):
            assert f"{option} is not supported" in caplog.text

    @pytest.mark.asyncio
    async def test_grounding_citation_extraction(self):
        """Citations are extracted from grounding_metadata.grounding_chunks."""
        self._install_mock_google()
        from accrue.steps.providers.google import GoogleClient

        mock_response = SimpleNamespace(
            text='{"summary": "AI is advancing"}',
            candidates=[
                SimpleNamespace(
                    grounding_metadata=SimpleNamespace(
                        grounding_chunks=[
                            SimpleNamespace(
                                web=SimpleNamespace(
                                    uri="https://example.com/ai",
                                    title="AI News",
                                )
                            ),
                            SimpleNamespace(
                                web=SimpleNamespace(
                                    uri="https://other.com/tech",
                                    title="Tech Report",
                                )
                            ),
                        ],
                        web_search_queries=["AI news 2026"],
                    )
                )
            ],
            usage_metadata=SimpleNamespace(
                prompt_token_count=20,
                candidates_token_count=10,
            ),
        )
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = GoogleClient(api_key="test")
        client._client = mock_client

        result = await client.complete(
            messages=[{"role": "user", "content": "search"}],
            model="gemini-2.5-flash",
            temperature=0.2,
            max_tokens=1000,
            tools=[{"type": "web_search"}],
        )

        assert len(result.citations) == 2
        assert result.citations[0].url == "https://example.com/ai"
        assert result.citations[0].title == "AI News"
        assert result.citations[1].url == "https://other.com/tech"

    @pytest.mark.asyncio
    async def test_provider_kwargs_merged_into_google_search(self):
        """provider_kwargs are merged into GoogleSearch kwargs."""
        self._install_mock_google()
        from accrue.steps.providers.google import GoogleClient

        mock_response = SimpleNamespace(
            text="{}",
            candidates=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
            ),
        )
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = GoogleClient(api_key="test")
        client._client = mock_client

        await client.complete(
            messages=[{"role": "user", "content": "hi"}],
            model="gemini-2.5-flash",
            temperature=0.2,
            max_tokens=1000,
            tools=[
                {
                    "type": "web_search",
                    "provider_kwargs": {"dynamic_retrieval_config": {"mode": "dynamic"}},
                }
            ],
        )

        call_args = mock_client.aio.models.generate_content.call_args
        config = call_args.kwargs["config"]
        # The tool was created with GoogleSearch(**gs_kwargs) where gs_kwargs includes
        # the provider_kwargs merged in. Verify the tool is present.
        assert "tools" in config
        tool = config["tools"][0]
        # GoogleSearch mock captures kwargs: {"google_search": True, ...}
        gs = tool.get("google_search", {})
        assert gs.get("dynamic_retrieval_config") == {"mode": "dynamic"}

    @pytest.mark.asyncio
    async def test_allowed_domains_warns(self, caplog):
        """Passing allowed_domains to Google logs a warning (not supported)."""
        self._install_mock_google()
        import logging

        from accrue.steps.providers.google import GoogleClient

        mock_response = SimpleNamespace(
            text="{}",
            candidates=None,
            usage_metadata=SimpleNamespace(
                prompt_token_count=10,
                candidates_token_count=5,
            ),
        )
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=mock_response)

        client = GoogleClient(api_key="test")
        client._client = mock_client

        with caplog.at_level(logging.WARNING):
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="gemini-2.5-flash",
                temperature=0.2,
                max_tokens=1000,
                tools=[{"type": "web_search", "allowed_domains": ["example.com"]}],
            )

        assert "allowed_domains is not supported" in caplog.text

    # -- Retry classification (regression for #65) --------------------------

    @pytest.mark.asyncio
    async def test_5xx_is_retryable(self):
        """503 Service Unavailable from Gemini → LLMAPIError.retryable True."""
        import sys

        self._install_mock_google()
        # Ensure google.api_core is NOT present so we exercise the substring path
        sys.modules.pop("google.api_core", None)
        sys.modules.pop("google.api_core.exceptions", None)
        # Reload the google module to pick up the patched sys.modules
        import importlib

        import accrue.steps.providers.google as _google_mod

        importlib.reload(_google_mod)

        from accrue.steps.providers.google import GoogleClient

        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=Exception("503 Service Unavailable")
        )

        client = GoogleClient(api_key="test")
        client._client = mock_client

        with pytest.raises(LLMAPIError) as exc_info:
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="gemini-2.5-flash",
                temperature=0.0,
                max_tokens=10,
            )

        assert exc_info.value.retryable is True
        assert exc_info.value.status_code == 503

    @pytest.mark.asyncio
    async def test_timeout_is_retryable(self):
        """Deadline exceeded / timeout from Gemini → LLMAPIError.retryable True."""
        import sys

        self._install_mock_google()
        sys.modules.pop("google.api_core", None)
        sys.modules.pop("google.api_core.exceptions", None)
        import importlib

        import accrue.steps.providers.google as _google_mod

        importlib.reload(_google_mod)

        from accrue.steps.providers.google import GoogleClient

        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=Exception("Deadline exceeded waiting for response")
        )

        client = GoogleClient(api_key="test")
        client._client = mock_client

        with pytest.raises(LLMAPIError) as exc_info:
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="gemini-2.5-flash",
                temperature=0.0,
                max_tokens=10,
            )

        assert exc_info.value.retryable is True

    @pytest.mark.asyncio
    async def test_400_invalid_argument_not_retryable(self):
        """400 / invalid argument from Gemini → LLMAPIError.retryable False."""
        import sys

        self._install_mock_google()
        sys.modules.pop("google.api_core", None)
        sys.modules.pop("google.api_core.exceptions", None)
        import importlib

        import accrue.steps.providers.google as _google_mod

        importlib.reload(_google_mod)

        from accrue.steps.providers.google import GoogleClient

        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=Exception("400 Bad Request: invalid argument in prompt")
        )

        client = GoogleClient(api_key="test")
        client._client = mock_client

        with pytest.raises(LLMAPIError) as exc_info:
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="gemini-2.5-flash",
                temperature=0.0,
                max_tokens=10,
            )

        assert exc_info.value.retryable is False

    @pytest.mark.asyncio
    async def test_rate_limit_429_is_retryable(self):
        """429 / resource exhausted from Gemini → LLMAPIError.retryable True (regression guard)."""
        import sys

        self._install_mock_google()
        sys.modules.pop("google.api_core", None)
        sys.modules.pop("google.api_core.exceptions", None)
        import importlib

        import accrue.steps.providers.google as _google_mod

        importlib.reload(_google_mod)

        from accrue.steps.providers.google import GoogleClient

        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(
            side_effect=Exception("429 Resource Exhausted: quota exceeded")
        )

        client = GoogleClient(api_key="test")
        client._client = mock_client

        with pytest.raises(LLMAPIError) as exc_info:
            await client.complete(
                messages=[{"role": "user", "content": "hi"}],
                model="gemini-2.5-flash",
                temperature=0.0,
                max_tokens=10,
            )

        assert exc_info.value.retryable is True
        assert exc_info.value.is_rate_limit is True
        assert exc_info.value.status_code == 429

    # -- Word-boundary regex (fix #80) ----------------------------------------

    def _reload_google_no_api_core(self):
        """Remove google.api_core so tests exercise the Option-B substring path."""
        import importlib
        import sys

        self._install_mock_google()
        sys.modules.pop("google.api_core", None)
        sys.modules.pop("google.api_core.exceptions", None)
        import accrue.steps.providers.google as _google_mod

        importlib.reload(_google_mod)
        from accrue.steps.providers.google import _classify_google_exc

        return _classify_google_exc

    def test_iterate_does_not_classify_as_rate_limit(self):
        """'iterate' must NOT trigger the rate-limit branch (word-boundary guard)."""
        classify = self._reload_google_no_api_core()
        exc = Exception("failed to iterate over results")
        result = classify(exc, "gemini-2.5-flash")
        assert result.is_rate_limit is False

    def test_rate_limit_string_does_classify_as_rate_limit(self):
        """'rate limit' MUST trigger the rate-limit branch."""
        classify = self._reload_google_no_api_core()
        exc = Exception("rate limit exceeded for project")
        result = classify(exc, "gemini-2.5-flash")
        assert result.is_rate_limit is True
        assert result.status_code == 429

    def test_deadline_exceeded_sets_status_408_option_b(self):
        """'deadline exceeded' in Option-B must set status_code=408."""
        classify = self._reload_google_no_api_core()
        exc = Exception("deadline exceeded waiting for response")
        result = classify(exc, "gemini-2.5-flash")
        assert result.status_code == 408
        assert result.retryable is True

    def test_deadline_exceeded_sets_status_408_option_a(self):
        """DeadlineExceeded via typed Option-A path must set status_code=408."""
        from types import SimpleNamespace
        from unittest.mock import patch

        fake_deadline_exceeded = type("DeadlineExceeded", (Exception,), {})
        fake_resource_exhausted = type("ResourceExhausted", (Exception,), {})
        fake_service_unavailable = type("ServiceUnavailable", (Exception,), {})

        # Build a namespace that mirrors the subset of google.api_core.exceptions
        # that _classify_google_exc uses, then patch _gax_exc in the module directly.
        fake_gax = SimpleNamespace(
            ResourceExhausted=fake_resource_exhausted,
            ServiceUnavailable=fake_service_unavailable,
            DeadlineExceeded=fake_deadline_exceeded,
        )

        from accrue.steps.providers import google as _google_mod

        with patch.object(_google_mod, "_gax_exc", fake_gax):
            exc = fake_deadline_exceeded("deadline exceeded")
            result = _google_mod._classify_google_exc(exc, "gemini-2.5-flash")

        assert result.status_code == 408
        assert result.retryable is True


# -- attachments across providers (#153) ------------------------------------


_PDF = b"%PDF-1.4 hello"


def _doc_message(title=None):
    block = {"type": "document", "media_type": "application/pdf", "data": _PDF, "title": title}
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [block, {"type": "text", "text": "Analyse this."}]},
    ]


class TestAnthropicAttachments:
    """Anthropic is the one adapter that can send document blocks."""

    @staticmethod
    def _client():
        TestAnthropicClient._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(
            return_value=SimpleNamespace(
                content=[SimpleNamespace(text="{}", type="text", citations=None)],
                usage=None,
            )
        )
        client = AnthropicClient(api_key="test")
        client._client = mock_inner
        return client, mock_inner

    @pytest.mark.asyncio
    async def test_document_block_becomes_base64_source(self):
        import base64

        client, mock_inner = self._client()
        await client.complete(
            messages=_doc_message(title="report.pdf"),
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=100,
        )

        sent = mock_inner.messages.create.call_args.kwargs["messages"]
        assert len(sent) == 1  # system split out
        blocks = sent[0]["content"]
        assert blocks[0] == {
            "type": "document",
            "source": {
                "type": "base64",
                "media_type": "application/pdf",
                "data": base64.standard_b64encode(_PDF).decode("ascii"),
            },
            "title": "report.pdf",
        }
        assert blocks[1] == {"type": "text", "text": "Analyse this."}

    @pytest.mark.asyncio
    async def test_title_omitted_when_none(self):
        client, mock_inner = self._client()
        await client.complete(
            messages=_doc_message(title=None),
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=100,
        )
        blocks = mock_inner.messages.create.call_args.kwargs["messages"][0]["content"]
        assert "title" not in blocks[0]

    @pytest.mark.asyncio
    async def test_string_content_untouched(self):
        client, mock_inner = self._client()
        await client.complete(
            messages=[{"role": "user", "content": "plain"}],
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=100,
        )
        sent = mock_inner.messages.create.call_args.kwargs["messages"]
        assert sent == [{"role": "user", "content": "plain"}]


class TestAnthropicTruncation:
    """A response cut off at max_tokens fails once instead of being re-sent."""

    @staticmethod
    def _client(text: str, stop_reason: str):
        TestAnthropicClient._install_mock_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(
            return_value=SimpleNamespace(
                content=[SimpleNamespace(text=text, type="text", citations=None)],
                usage=None,
                stop_reason=stop_reason,
            )
        )
        client = AnthropicClient(api_key="test")
        client._client = mock_inner
        return client

    @staticmethod
    async def _complete(client, response_format={"type": "json_object"}):  # noqa: B006
        return await client.complete(
            messages=[{"role": "user", "content": "x"}],
            model="claude-sonnet-5-5",
            temperature=None,
            max_tokens=100,
            response_format=response_format,
        )

    @pytest.mark.asyncio
    async def test_truncated_free_text_is_kept(self, caplog):
        """No response_format (a web_search() step): the partial text is returned."""
        client = self._client("Acme was founded in", "max_tokens")
        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            result = await self._complete(client, response_format=None)
        assert result.content == "Acme was founded in"
        assert "cut off at max_tokens=100" in caplog.text

    @pytest.mark.asyncio
    async def test_truncated_json_raises_non_retryable(self):
        client = self._client('{"a": "unfinish', "max_tokens")
        with pytest.raises(LLMAPIError, match="truncated at max_tokens=100") as info:
            await self._complete(client)
        assert info.value.retryable is False

    @pytest.mark.asyncio
    async def test_complete_json_at_max_tokens_is_returned(self):
        client = self._client('{"a": 1}', "max_tokens")
        assert (await self._complete(client)).content == '{"a": 1}'

    @pytest.mark.asyncio
    async def test_end_turn_is_not_checked(self):
        client = self._client("not json", "end_turn")
        assert (await self._complete(client)).content == "not json"

    @pytest.mark.asyncio
    async def test_llm_step_makes_one_call_on_truncation(self):
        from accrue.steps.base import StepContext
        from accrue.steps.llm import LLMStep

        client = self._client('{"f1": "cut', "max_tokens")
        step = LLMStep(name="s", fields={"f1": "x"}, model="claude-sonnet-5-5", client=client)
        with pytest.raises(LLMAPIError):
            await step.run(StepContext(row={"a": 1}, fields={}, prior_results={}))
        # No parse retries: each would resend the full request, attachments included.
        assert client._client.messages.create.await_count == 1


class TestAnthropicTimeout:
    @staticmethod
    def _installed_anthropic():
        """The ``anthropic`` module the adapter's deferred import will resolve."""
        import sys

        TestAnthropicClient._install_mock_anthropic()
        return sys.modules["anthropic"]

    def test_timeout_forwarded(self):
        mock_mod = self._installed_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        with patch.object(mock_mod, "AsyncAnthropic") as ctor:
            AnthropicClient(api_key="k", timeout=1800.0)._get_client()
        assert ctor.call_args.kwargs["timeout"] == 1800.0

    def test_timeout_omitted_when_none(self):
        mock_mod = self._installed_anthropic()
        from accrue.steps.providers.anthropic import AnthropicClient

        with patch.object(mock_mod, "AsyncAnthropic") as ctor:
            AnthropicClient(api_key="k")._get_client()
        assert "timeout" not in ctor.call_args.kwargs


class TestOtherProvidersRejectAttachments:
    @pytest.mark.asyncio
    async def test_openai_complete_rejects(self):
        from accrue.core.exceptions import StepError

        client = OpenAIClient(api_key="test")
        client._client = MagicMock()  # would explode if we reached the network
        with pytest.raises(StepError) as exc:
            await client.complete(
                messages=_doc_message(),
                model="gpt-4.1-mini",
                temperature=0.2,
                max_tokens=10,
            )
        assert "AnthropicClient" in str(exc.value)

    @pytest.mark.asyncio
    async def test_google_complete_rejects(self):
        from accrue.core.exceptions import StepError
        from accrue.steps.providers.google import GoogleClient

        client = GoogleClient(api_key="test")
        client._client = MagicMock()
        with pytest.raises(StepError) as exc:
            await client.complete(
                messages=_doc_message(),
                model="gemini-2.5-flash",
                temperature=0.2,
                max_tokens=10,
            )
        assert "GoogleClient" in str(exc.value)

    def test_string_messages_are_not_rejected(self):
        from accrue.steps.providers.base import has_document_blocks, reject_document_blocks

        messages = [{"role": "user", "content": "hi"}]
        assert has_document_blocks(messages) is False
        reject_document_blocks(messages, "OpenAIClient")  # must not raise

    def test_text_only_blocks_are_not_rejected(self):
        from accrue.steps.providers.base import has_document_blocks

        assert (
            has_document_blocks([{"role": "user", "content": [{"type": "text", "text": "x"}]}])
            is False
        )


class TestAnthropicSchemaTooComplex:
    """Anthropic's strict-schema size rejection becomes one clear, non-retried error."""

    @staticmethod
    def _client(message: str):
        TestAnthropicClient._install_mock_anthropic()
        import sys

        from accrue.steps.providers.anthropic import AnthropicClient

        mod = sys.modules["anthropic"]
        if not (isinstance(mod.APIError, type) and issubclass(mod.APIError, Exception)):
            # Another test left a bare MagicMock module behind.
            mod.APIError = type("APIError", (Exception,), {})
            mod.APITimeoutError = type("APITimeoutError", (Exception,), {})
            mod.RateLimitError = type("RateLimitError", (Exception,), {})
        api_error = mod.APIError
        try:  # real SDK signature
            import httpx

            exc = api_error(message, request=httpx.Request("POST", "http://x"), body=None)
        except (ImportError, TypeError):  # no httpx (openai>=3 ships httpx2) or minimal mock
            exc = api_error(message)
        exc.status_code = 400
        mock_inner = MagicMock()
        mock_inner.messages.create = AsyncMock(side_effect=exc)
        client = AnthropicClient(api_key="test")
        client._client = mock_inner
        return client, mock_inner

    @staticmethod
    async def _complete(client):
        return await client.complete(
            messages=[{"role": "user", "content": "x"}],
            model="claude-sonnet-5-5",
            temperature=None,
            max_tokens=100,
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "message",
        ["Schema is too complex for compilation", "The compiled grammar is too large"],
    )
    async def test_recognised_and_non_retryable(self, message):
        client, _ = self._client(message)
        with pytest.raises(LLMAPIError, match="\\$ref") as info:
            await self._complete(client)
        assert info.value.retryable is False
        assert "enum" in str(info.value)

    @pytest.mark.asyncio
    async def test_unrelated_error_untouched(self):
        client, _ = self._client("something else")
        with pytest.raises(LLMAPIError) as info:
            await self._complete(client)
        assert "$ref" not in str(info.value)

    @pytest.mark.asyncio
    async def test_llm_step_makes_one_call(self):
        from accrue.steps.base import StepContext
        from accrue.steps.llm import LLMStep

        client, inner = self._client("Schema is too complex for compilation")
        step = LLMStep(name="s", fields={"a": "x"}, model="claude-sonnet-5-5", client=client)
        with pytest.raises(LLMAPIError):
            await step.run(StepContext(row={"k": 1}, fields={}, prior_results={}))
        assert inner.messages.create.await_count == 1
