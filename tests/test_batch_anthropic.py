"""Tests for Anthropic Batch API adapter."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from accrue.core.exceptions import StepError
from accrue.steps.providers.base import (
    BatchCapableLLMClient,
    BatchRequest,
    BatchResult,
)

# -- Mock anthropic module for tests ----------------------------------------

# The anthropic package is optional, so we mock it for testing
_mock_anthropic = MagicMock()
_mock_anthropic.AsyncAnthropic = MagicMock
_mock_anthropic.APIError = type("APIError", (Exception,), {})
_mock_anthropic.APITimeoutError = type("APITimeoutError", (Exception,), {})
_mock_anthropic.RateLimitError = type("RateLimitError", (Exception,), {})


@pytest.fixture(autouse=True)
def patch_anthropic():
    with patch.dict(sys.modules, {"anthropic": _mock_anthropic}):
        yield


# -- helpers -----------------------------------------------------------------


def _make_batch_request(
    idx: int = 0,
    model: str = "claude-sonnet-5-5",
    temperature: float | None = 0.2,
) -> BatchRequest:
    return BatchRequest(
        custom_id=f"row-{idx}",
        messages=[
            {"role": "system", "content": "You are an assistant."},
            {"role": "user", "content": "Analyze the data."},
        ],
        model=model,
        temperature=temperature,
        max_tokens=4000,
        response_format={"type": "json_schema", "json_schema": {"schema": {"type": "object"}}},
    )


def _make_succeeded_entry(custom_id: str, content: str = '{"result": "ok"}'):
    return SimpleNamespace(
        custom_id=custom_id,
        result=SimpleNamespace(
            type="succeeded",
            message=SimpleNamespace(
                content=[SimpleNamespace(type="text", text=content)],
                usage=SimpleNamespace(
                    input_tokens=10,
                    output_tokens=5,
                    cache_creation_input_tokens=200,
                    cache_read_input_tokens=7,
                ),
                model="claude-sonnet-5-5",
            ),
        ),
    )


def _make_failed_entry(custom_id: str, error_msg: str = "server error"):
    return SimpleNamespace(
        custom_id=custom_id,
        result=SimpleNamespace(
            type="errored",
            error=SimpleNamespace(message=error_msg),
        ),
    )


# -- Protocol compliance -----------------------------------------------------


class TestAnthropicBatchProtocol:
    def test_satisfies_batch_capable_protocol(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        assert isinstance(client, BatchCapableLLMClient)


# -- submit_batch ------------------------------------------------------------


class TestAnthropicSubmitBatch:
    @pytest.mark.asyncio
    async def test_submits_with_correct_format(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()
        mock_inner.messages.batches.create = AsyncMock(
            return_value=SimpleNamespace(id="msgbatch_abc123")
        )

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        batch_id = await client.submit_batch([_make_batch_request(0)])

        assert batch_id == "msgbatch_abc123"
        mock_inner.messages.batches.create.assert_called_once()

        # Verify request format
        call_kwargs = mock_inner.messages.batches.create.call_args.kwargs
        requests = call_kwargs["requests"]
        assert len(requests) == 1
        req = requests[0]
        assert req["custom_id"] == "row-0"
        assert "system" in req["params"]
        assert req["params"]["model"] == "claude-sonnet-5-5"
        # System should be separated from messages
        assert all(m["role"] != "system" for m in req["params"]["messages"])

    @pytest.mark.asyncio
    async def test_structured_outputs_translated(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()
        mock_inner.messages.batches.create = AsyncMock(
            return_value=SimpleNamespace(id="msgbatch_abc")
        )

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        await client.submit_batch([_make_batch_request(0)])

        call_kwargs = mock_inner.messages.batches.create.call_args.kwargs
        params = call_kwargs["requests"][0]["params"]
        assert "output_config" in params
        assert params["output_config"]["format"]["type"] == "json_schema"


# -- submit_batch temperature handling (issue #109) ---------------------------


class TestAnthropicBatchTemperature:
    """The batch path must apply the same temperature rule as the realtime path."""

    @staticmethod
    def _mock_inner():
        mock_inner = MagicMock()
        mock_inner.messages.batches.create = AsyncMock(
            return_value=SimpleNamespace(id="msgbatch_abc")
        )
        return mock_inner

    async def _submit(self, requests):
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        client._client = self._mock_inner()
        await client.submit_batch(requests)
        submitted = client._client.messages.batches.create.call_args.kwargs["requests"]
        return client, [r["params"] for r in submitted]

    @pytest.mark.asyncio
    @pytest.mark.parametrize("model", ["claude-sonnet-5", "claude-opus-5", "claude-opus-4-8"])
    async def test_claude_5_batch_omits_temperature(self, model):
        _, params = await self._submit([_make_batch_request(0, model=model)])

        assert "temperature" not in params[0]
        assert params[0]["model"] == model
        assert params[0]["max_tokens"] == 4000

    @pytest.mark.asyncio
    async def test_claude_4_batch_keeps_temperature(self):
        _, params = await self._submit([_make_batch_request(0, model="claude-sonnet-4-5")])

        assert params[0]["temperature"] == 0.2

    @pytest.mark.asyncio
    async def test_none_temperature_is_never_sent(self):
        _, params = await self._submit(
            [_make_batch_request(0, temperature=None, model="claude-sonnet-4-5")]
        )

        assert "temperature" not in params[0]

    @pytest.mark.asyncio
    async def test_mixed_models_in_one_batch(self):
        """The rule is per-request, not per-batch."""
        _, params = await self._submit(
            [
                _make_batch_request(0, model="claude-sonnet-5"),
                _make_batch_request(1, model="claude-sonnet-4-5"),
            ]
        )

        assert "temperature" not in params[0]
        assert params[1]["temperature"] == 0.2

    @pytest.mark.asyncio
    async def test_warns_once_per_batch(self, caplog):
        import logging

        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            await self._submit([_make_batch_request(i, model="claude-sonnet-5") for i in range(3)])

        warnings = [r for r in caplog.records if "does not accept an explicit" in r.message]
        assert len(warnings) == 1

    @pytest.mark.asyncio
    async def test_no_warning_when_provider_kwargs_supplies_a_temperature(self, caplog):
        """Nothing is dropped when the escape hatch puts a temperature back."""
        import logging

        req = _make_batch_request(0, model="claude-sonnet-5")
        req.provider_kwargs = {"temperature": 0.9}

        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            _, params = await self._submit([req])

        assert params[0]["temperature"] == 0.9
        assert "does not accept an explicit temperature" not in caplog.text

    @pytest.mark.asyncio
    async def test_submit_failure_gains_temperature_hint(self):
        from accrue.steps.providers.anthropic import AnthropicClient
        from accrue.steps.providers.base import LLMAPIError

        mock_inner = MagicMock()
        mock_inner.messages.batches.create = AsyncMock(
            side_effect=RuntimeError("`temperature` is deprecated for this model.")
        )
        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        with pytest.raises(LLMAPIError) as exc_info:
            await client.submit_batch([_make_batch_request(0, model="claude-sonnet-9")])

        assert "rejects an explicit temperature" in str(exc_info.value)
        assert "claude-sonnet-9" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_hint_names_a_model_we_actually_sent_a_temperature_for(self):
        """A mixed batch must not blame the first request when it was not the culprit."""
        from accrue.steps.providers.anthropic import AnthropicClient
        from accrue.steps.providers.base import LLMAPIError

        mock_inner = MagicMock()
        mock_inner.messages.batches.create = AsyncMock(
            side_effect=RuntimeError("`temperature` is deprecated for this model.")
        )
        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        with pytest.raises(LLMAPIError) as exc_info:
            await client.submit_batch(
                [
                    _make_batch_request(0, model="claude-sonnet-5"),  # temperature omitted
                    _make_batch_request(1, model="claude-sonnet-9"),  # temperature sent
                ]
            )

        assert "claude-sonnet-9" in str(exc_info.value)
        assert "the model 'claude-sonnet-5' rejects" not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_no_hint_when_no_temperature_was_sent(self):
        from accrue.steps.providers.anthropic import AnthropicClient
        from accrue.steps.providers.base import LLMAPIError

        mock_inner = MagicMock()
        mock_inner.messages.batches.create = AsyncMock(
            side_effect=RuntimeError("`temperature` is deprecated for this model.")
        )
        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        with pytest.raises(LLMAPIError) as exc_info:
            await client.submit_batch([_make_batch_request(0, model="claude-sonnet-5")])

        assert "rejects an explicit temperature" not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_new_api_version_omits_temperature_for_every_model(self):
        """#190: batches created on 2026-10-21 reject temperature in any request."""
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        client._client = self._mock_inner()
        client._client.default_headers = {"anthropic-version": "2026-10-21"}
        await client.submit_batch([_make_batch_request(0, model="claude-haiku-4-5")])

        params = client._client.messages.batches.create.call_args.kwargs["requests"][0]["params"]
        assert "temperature" not in params

    @pytest.mark.asyncio
    async def test_extra_headers_pin_applies_to_the_whole_batch(self):
        """The documented 2023-06-01 pin works on the batch path too."""
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        client._client = self._mock_inner()
        client._client.default_headers = {"anthropic-version": "2026-10-21"}
        req = _make_batch_request(0, model="claude-haiku-4-5")
        req.provider_kwargs = {
            "extra_headers": {"anthropic-version": "2023-06-01"},
            "extra_body": {"top_k": 5},
        }
        await client.submit_batch([req])

        create_kwargs = client._client.messages.batches.create.call_args.kwargs
        params = create_kwargs["requests"][0]["params"]
        assert create_kwargs["extra_headers"] == {"anthropic-version": "2023-06-01"}
        assert params["temperature"] == 0.2
        assert params["top_k"] == 5
        assert "extra_headers" not in params and "extra_body" not in params

    @pytest.mark.asyncio
    async def test_mismatched_extra_headers_in_one_batch_raise(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        a, b = _make_batch_request(0), _make_batch_request(1)
        a.provider_kwargs = {"extra_headers": {"anthropic-version": "2023-06-01"}}
        client = AnthropicClient(api_key="test")
        client._client = self._mock_inner()

        with pytest.raises(ValueError, match="extra_headers"):
            await client.submit_batch([a, b])

    @pytest.mark.asyncio
    async def test_output_config_effort_keeps_the_schema(self):
        """#188: provider_kwargs output_config merges with accrue's format."""
        req = _make_batch_request(0)
        req.provider_kwargs = {"output_config": {"effort": "low"}}

        _, params = await self._submit([req])

        assert params[0]["output_config"] == {
            "format": {"type": "json_schema", "schema": {"type": "object"}},
            "effort": "low",
        }


# -- poll_batch --------------------------------------------------------------


class TestAnthropicPollBatch:
    @pytest.mark.asyncio
    async def test_completed_batch(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()
        mock_inner.messages.batches.retrieve = AsyncMock(
            return_value=SimpleNamespace(processing_status="ended")
        )

        # Mock the async iterator for results
        async def mock_results_iter():
            yield _make_succeeded_entry("row-0", '{"market_size": "$5B"}')
            yield _make_succeeded_entry("row-1", '{"market_size": "$3B"}')

        # results() returns an awaitable that yields an async iterator
        async def mock_results(batch_id):
            return mock_results_iter()

        # We need to make the result of .results() be an async iterable
        class MockResultsIterator:
            def __init__(self):
                self.entries = [
                    _make_succeeded_entry("row-0", '{"market_size": "$5B"}'),
                    _make_succeeded_entry("row-1", '{"market_size": "$3B"}'),
                ]
                self.idx = 0

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self.idx >= len(self.entries):
                    raise StopAsyncIteration
                entry = self.entries[self.idx]
                self.idx += 1
                return entry

        mock_inner.messages.batches.results = AsyncMock(return_value=MockResultsIterator())

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        result = await client.poll_batch("msgbatch_abc", poll_interval=0.01)

        assert isinstance(result, BatchResult)
        assert result.batch_id == "msgbatch_abc"
        assert len(result.responses) == 2
        assert result.responses["row-0"].content == '{"market_size": "$5B"}'
        assert result.failed_ids == []

        # Cache tokens flow through the batch usage into total_tokens.
        usage = result.responses["row-0"].usage
        assert usage.cache_write_tokens == 200
        assert usage.cache_read_tokens == 7
        assert usage.total_tokens == 10 + 5 + 200 + 7

    @pytest.mark.asyncio
    async def test_timeout_raises(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()
        mock_inner.messages.batches.retrieve = AsyncMock(
            return_value=SimpleNamespace(processing_status="in_progress")
        )

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        with pytest.raises(StepError, match="timed out"):
            await client.poll_batch("msgbatch_abc", poll_interval=0.01, timeout=0.02)

    @pytest.mark.asyncio
    async def test_partial_failures(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()
        mock_inner.messages.batches.retrieve = AsyncMock(
            return_value=SimpleNamespace(processing_status="ended")
        )

        class MockResultsIterator:
            def __init__(self):
                self.entries = [
                    _make_succeeded_entry("row-0"),
                    _make_failed_entry("row-1", "rate limit"),
                ]
                self.idx = 0

            def __aiter__(self):
                return self

            async def __anext__(self):
                if self.idx >= len(self.entries):
                    raise StopAsyncIteration
                entry = self.entries[self.idx]
                self.idx += 1
                return entry

        mock_inner.messages.batches.results = AsyncMock(return_value=MockResultsIterator())

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        result = await client.poll_batch("msgbatch_abc", poll_interval=0.01)

        assert len(result.responses) == 1
        assert "row-0" in result.responses
        assert result.failed_ids == ["row-1"]
        assert "rate limit" in result.errors["row-1"]


# -- cancel_batch ------------------------------------------------------------


class TestAnthropicCancelBatch:
    @pytest.mark.asyncio
    async def test_cancel_success(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()
        mock_inner.messages.batches.cancel = AsyncMock()

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        await client.cancel_batch("msgbatch_abc")
        mock_inner.messages.batches.cancel.assert_called_once_with("msgbatch_abc")

    @pytest.mark.asyncio
    async def test_cancel_swallows_errors(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()
        mock_inner.messages.batches.cancel = AsyncMock(side_effect=Exception("fail"))

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        # Should not raise
        await client.cancel_batch("msgbatch_abc")


# -- custom_id uniqueness ----------------------------------------------------


class TestAnthropicSubmitBatchCustomIdValidation:
    @pytest.mark.asyncio
    async def test_duplicate_custom_id_raises(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        client._client = MagicMock()

        req_a = _make_batch_request(0)
        req_b = _make_batch_request(0)  # same index → same custom_id "row-0"

        with pytest.raises(ValueError, match="Duplicate custom_id"):
            await client.submit_batch([req_a, req_b])


# -- CancelledError cleanup --------------------------------------------------


class TestAnthropicPollBatchCancelledError:
    @pytest.mark.asyncio
    async def test_cancelled_error_triggers_cancel_batch(self):
        """CancelledError during polling must call cancel_batch before re-raising."""
        import asyncio

        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()
        mock_inner.messages.batches.retrieve = AsyncMock(side_effect=asyncio.CancelledError())
        mock_inner.messages.batches.cancel = AsyncMock()

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        with pytest.raises((asyncio.CancelledError, BaseException)):
            await client.poll_batch("msgbatch_abc", poll_interval=0.01)

        mock_inner.messages.batches.cancel.assert_called_once_with("msgbatch_abc")


# -- grounding + json_schema warning -----------------------------------------


class TestAnthropicGroundingWithSchema:
    @pytest.mark.asyncio
    async def test_grounding_keeps_json_schema(self, caplog):
        """Grounding tools and json_schema go out together, with no warning."""
        import logging

        from accrue.steps.providers.anthropic import AnthropicClient

        mock_inner = MagicMock()

        # Build a minimal successful response object
        mock_response = SimpleNamespace(
            content=[SimpleNamespace(type="text", text='{"result": "ok"}')],
            usage=SimpleNamespace(input_tokens=10, output_tokens=5),
        )
        mock_inner.messages.create = AsyncMock(return_value=mock_response)

        client = AnthropicClient(api_key="test")
        client._client = mock_inner

        tools = [{"type": "web_search"}]
        response_format = {
            "type": "json_schema",
            "json_schema": {"schema": {"type": "object"}, "name": "result"},
        }

        with caplog.at_level(logging.WARNING, logger="accrue.steps.providers.anthropic"):
            await client.complete(
                messages=[{"role": "user", "content": "search for something"}],
                model="claude-sonnet-5-5",
                temperature=0.2,
                max_tokens=1000,
                response_format=response_format,
                tools=tools,
            )

        kwargs = mock_inner.messages.create.call_args.kwargs
        assert kwargs["output_config"]["format"] == {
            "type": "json_schema",
            "schema": {"type": "object"},
        }
        assert kwargs["tools"][0]["type"] == "web_search_20250305"
        warning_messages = [r.message for r in caplog.records if r.levelno == logging.WARNING]
        assert not any("structured output" in msg for msg in warning_messages)


# -- attachments in batch params (#153) --------------------------------------


class TestBatchAttachments:
    @pytest.mark.asyncio
    async def test_submit_batch_converts_document_blocks(self):
        import base64

        from accrue.steps.providers.anthropic import AnthropicClient

        pdf = b"%PDF-1.4 batch"
        req = BatchRequest(
            custom_id="row-0",
            messages=[
                {"role": "system", "content": "sys"},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "media_type": "application/pdf",
                            "data": pdf,
                            "title": "b.pdf",
                        },
                        {"type": "text", "text": "Analyse."},
                    ],
                },
            ],
            model="claude-sonnet-5-5",
            temperature=0.2,
            max_tokens=4000,
        )

        client = AnthropicClient(api_key="test")
        mock_inner = MagicMock()
        mock_inner.messages.batches.create = AsyncMock(return_value=SimpleNamespace(id="batch_1"))
        client._client = mock_inner

        await client.submit_batch([req])

        sent = mock_inner.messages.batches.create.call_args.kwargs["requests"]
        blocks = sent[0]["params"]["messages"][0]["content"]
        assert blocks[0]["type"] == "document"
        assert blocks[0]["source"]["data"] == base64.standard_b64encode(pdf).decode("ascii")
        assert blocks[0]["source"]["media_type"] == "application/pdf"
        assert blocks[0]["title"] == "b.pdf"
        assert blocks[1] == {"type": "text", "text": "Analyse."}
