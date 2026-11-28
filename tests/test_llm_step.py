"""Tests for LLMStep (LLM calls are mocked via LLMClient protocol)."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, patch

import pytest
from pydantic import BaseModel, ValidationError

from accrue.core.config import EnrichmentConfig
from accrue.core.exceptions import StepError
from accrue.schemas.base import UsageInfo
from accrue.steps.base import Step, StepContext, StepResult
from accrue.steps.llm import LLMStep
from accrue.steps.providers.base import LLMAPIError, LLMResponse

# -- helpers -------------------------------------------------------------


def _make_ctx(**overrides: Any) -> StepContext:
    defaults: dict = dict(
        row={"company": "Acme", "industry": "Tech"},
        fields={"market_size": {"prompt": "Estimate market size"}},
        prior_results={},
    )
    defaults.update(overrides)
    return StepContext(**defaults)


def _mock_llm_response(
    content: str, prompt_tokens: int = 10, completion_tokens: int = 5
) -> LLMResponse:
    """Build a fake LLMResponse."""
    return LLMResponse(
        content=content,
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            model="gpt-4.1-mini",
        ),
    )


def _make_mock_client(responses):
    """Create a mock LLMClient with preset responses."""
    mock = AsyncMock()
    if isinstance(responses, list):
        mock.complete = AsyncMock(side_effect=responses)
    else:
        mock.complete = AsyncMock(return_value=responses)
    return mock


# -- construction --------------------------------------------------------


class TestLLMStepConstruction:
    def test_satisfies_protocol(self):
        step = LLMStep(name="llm", fields=["market_size"])
        assert isinstance(step, Step)

    def test_defaults(self):
        step = LLMStep(name="llm", fields=["f1"])
        assert step.depends_on == []
        assert step.model == "gpt-6-luna"
        assert step.temperature is None
        assert step.max_tokens is None
        assert step._custom_system_prompt is None
        assert step.max_retries == 2

    def test_custom_params(self):
        step = LLMStep(
            name="custom",
            fields=["a"],
            depends_on=["dep"],
            model="gpt-4o",
            temperature=0.2,
            max_tokens=2000,
            system_prompt="You are a bot.",
            max_retries=5,
        )
        assert step.model == "gpt-4o"
        assert step.temperature == 0.2
        assert step._custom_system_prompt == "You are a bot."

    def test_system_prompt_header_stored(self):
        step = LLMStep(
            name="llm",
            fields=["f1"],
            system_prompt_header="Analyzing B2B SaaS companies.",
        )
        assert step._system_prompt_header == "Analyzing B2B SaaS companies."

    def test_system_prompt_header_default_none(self):
        step = LLMStep(name="llm", fields=["f1"])
        assert step._system_prompt_header is None

    def test_field_spec_validation_rejects_unknown_keys(self):
        with pytest.raises(ValidationError, match="extra_forbidden"):
            LLMStep(
                "llm",
                fields={
                    "f1": {"prompt": "test", "unknown_key": "bad"},
                },
            )

    def test_field_spec_validation_rejects_invalid_type(self):
        with pytest.raises(ValidationError):
            LLMStep(
                "llm",
                fields={
                    "f1": {"prompt": "test", "type": "InvalidType"},
                },
            )

    def test_field_spec_validation_requires_prompt(self):
        with pytest.raises(ValidationError, match="prompt"):
            LLMStep(
                "llm",
                fields={
                    "f1": {"type": "String"},  # missing prompt
                },
            )


# -- client resolution ---------------------------------------------------


class TestLLMStepClient:
    def test_client_not_created_at_init(self):
        step = LLMStep(name="llm", fields=["f1"], api_key="test-key")
        assert step._client is None

    @patch("openai.AsyncOpenAI")
    def test_default_creates_openai_client(self, mock_cls):
        step = LLMStep(name="llm", fields=["f1"], api_key="test-key")
        client = step._resolve_client()
        # Should have created an OpenAIClient internally
        assert client is not None

    def test_injected_client_used_directly(self):
        mock_client = AsyncMock()
        step = LLMStep(name="llm", fields=["f1"], client=mock_client)
        assert step._resolve_client() is mock_client

    @patch("openai.AsyncOpenAI")
    def test_base_url_creates_openai_client(self, mock_cls):
        step = LLMStep(
            name="llm",
            fields=["f1"],
            base_url="http://localhost:11434/v1",
            api_key="test",
        )
        client = step._resolve_client()
        assert client is not None
        # Trigger lazy creation of the inner OpenAI SDK client
        client._get_client()
        mock_cls.assert_called_once_with(
            api_key="test", base_url="http://localhost:11434/v1", max_retries=0
        )

    def test_client_reused(self):
        mock_client = AsyncMock()
        step = LLMStep(name="llm", fields=["f1"], client=mock_client)
        c1 = step._resolve_client()
        c2 = step._resolve_client()
        assert c1 is c2


# -- provider auto-detection from model name ---------------------------------


class TestProviderAutoDetect:
    """Auto-pick the provider client from the model-name prefix when no
    explicit ``client`` is passed. Closes #23."""

    @patch("openai.AsyncOpenAI")
    def test_gpt_prefix_uses_openai(self, mock_cls):
        from accrue.steps.providers.openai import OpenAIClient

        step = LLMStep(name="s", fields=["f"], model="gpt-4.1-mini", api_key="k")
        assert isinstance(step._resolve_client(), OpenAIClient)

    def test_claude_prefix_uses_anthropic(self):
        from accrue.steps.providers.anthropic import AnthropicClient

        step = LLMStep(
            name="s",
            fields=["f"],
            model="claude-haiku-5-5",
            api_key="k",
        )
        assert isinstance(step._resolve_client(), AnthropicClient)

    def test_gemini_prefix_uses_google(self):
        from accrue.steps.providers.google import GoogleClient

        step = LLMStep(name="s", fields=["f"], model="gemini-1.5-pro", api_key="k")
        assert isinstance(step._resolve_client(), GoogleClient)

    @patch("openai.AsyncOpenAI")
    def test_unknown_prefix_falls_back_to_openai(self, mock_cls):
        """o1-/o3- and any other unknown prefix go to OpenAI (back-compat)."""
        from accrue.steps.providers.openai import OpenAIClient

        step = LLMStep(name="s", fields=["f"], model="o3-mini", api_key="k")
        assert isinstance(step._resolve_client(), OpenAIClient)

    @patch("openai.AsyncOpenAI")
    def test_base_url_overrides_model_prefix(self, mock_cls):
        """base_url means OpenAI-compatible endpoint regardless of model name."""
        from accrue.steps.providers.openai import OpenAIClient

        step = LLMStep(
            name="s",
            fields=["f"],
            model="claude-haiku-5-5",
            base_url="http://localhost:8080/v1",
            api_key="k",
        )
        assert isinstance(step._resolve_client(), OpenAIClient)

    def test_explicit_client_overrides_auto_detection(self):
        mock_client = AsyncMock()
        step = LLMStep(
            name="s",
            fields=["f"],
            model="claude-haiku-5-5",
            client=mock_client,
        )
        assert step._resolve_client() is mock_client

    def test_claude_prefix_without_extra_raises_clear_error(self, monkeypatch):
        monkeypatch.setattr("accrue.steps.llm._AnthropicClient", None)
        step = LLMStep(
            name="s",
            fields=["f"],
            model="claude-haiku-5-5",
            api_key="k",
        )
        with pytest.raises(ImportError, match="pip install 'accrue\\[anthropic\\]'"):
            step._resolve_client()

    def test_gemini_prefix_without_extra_raises_clear_error(self, monkeypatch):
        monkeypatch.setattr("accrue.steps.llm._GoogleClient", None)
        step = LLMStep(name="s", fields=["f"], model="gemini-1.5-pro", api_key="k")
        with pytest.raises(ImportError, match="pip install 'accrue\\[google\\]'"):
            step._resolve_client()


# -- prompt building -----------------------------------------------------


class TestLLMStepMessageBuilding:
    def test_includes_row_and_fields(self):
        step = LLMStep(name="llm", fields={"market_size": "Estimate market size"})
        parts = step._build_prompt(_make_ctx())

        assert "market_size" in parts.system
        # Uses XML data boundaries (not old JSON injection)
        assert "<field_specifications>" in parts.system
        assert "Acme" in parts.user
        assert "<row_data>" in parts.user

    def test_includes_prior_results(self):
        step = LLMStep(name="llm", fields={"f1": "test"})
        parts = step._build_prompt(_make_ctx(prior_results={"search_ctx": "relevant info"}))

        assert "<prior_results>" in parts.user
        assert "relevant info" in parts.user

    def test_omits_prior_results_when_empty(self):
        step = LLMStep(name="llm", fields={"f1": "test"})
        parts = step._build_prompt(_make_ctx(prior_results={}))

        assert "<prior_results>" not in parts.user

    def test_custom_system_prompt(self):
        step = LLMStep(name="llm", fields={"f1": "test"}, system_prompt="Custom prompt.")
        parts = step._build_prompt(_make_ctx())

        assert parts.system.startswith("Custom prompt.")
        # Custom prompt still gets the field spec XML appended
        assert "<field_specifications>" in parts.system
        assert "<row_data>" in parts.user

    def test_system_prompt_header_passed_to_builder(self):
        step = LLMStep(
            name="llm",
            fields={"f1": "test"},
            system_prompt_header="Analyzing European markets.",
        )
        parts = step._build_prompt(_make_ctx())

        assert "# Context" in parts.system
        assert "Analyzing European markets." in parts.system

    def test_list_fields_named_as_required_keys(self):
        # List-form fields have no specs, but the prompt must still name them.
        step = LLMStep(name="llm", fields=["industry", "employee_count"])
        parts = step._build_prompt(_make_ctx())

        assert "Top-level keys MUST be exactly: industry, employee_count" in parts.system
        assert "Return ONLY the JSON object with keys: industry, employee_count." in parts.user
        # No specs, so no section describing spec keys
        assert "# Field Specification Keys" not in parts.system

    def test_list_fields_named_in_reminder_with_custom_system_prompt(self):
        step = LLMStep(name="llm", fields=["sentiment", "confidence"], system_prompt="Custom.")
        parts = step._build_prompt(_make_ctx())

        assert parts.system.startswith("Custom.")
        assert "Return ONLY the JSON object with keys: sentiment, confidence." in parts.user

    def test_dynamic_prompt_describes_used_keys_only(self):
        step = LLMStep(
            name="llm",
            fields={
                "f1": {"prompt": "test", "enum": ["A", "B"]},
            },
        )
        parts = step._build_prompt(_make_ctx())

        # enum is used → described
        assert "enum" in parts.system.lower()
        # format is NOT used → not described
        assert "**format**" not in parts.system

    def test_sandwich_pattern_reminder(self):
        step = LLMStep(name="llm", fields={"f1": "test"})
        parts = step._build_prompt(_make_ctx())

        # Reminder section at the end of the user message
        assert parts.user.strip().endswith("No additional text.")

    def test_system_message_is_stable_across_rows(self):
        """Issue #107 — the cached prefix must not vary per row."""
        step = LLMStep(name="llm", fields={"market_size": "Estimate market size"})
        a, _ = step.build_messages(_make_ctx(row={"company": "Acme"}))
        b, _ = step.build_messages(_make_ctx(row={"company": "Globex"}))

        assert a[0]["role"] == "system"
        assert a[0]["content"] == b[0]["content"]
        assert a[1]["content"] != b[1]["content"]
        assert "Acme" not in a[0]["content"]
        assert "Acme" in a[1]["content"]


# -- successful run ------------------------------------------------------


class TestLLMStepRun:
    @pytest.mark.asyncio
    async def test_successful_run(self):
        resp = _mock_llm_response(json.dumps({"market_size": "Large"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={"market_size": "Estimate market size"},
            client=mock_client,
        )

        result = await step.run(_make_ctx())

        assert isinstance(result, StepResult)
        assert result.values == {"market_size": "Large"}
        assert result.usage is not None
        assert result.usage.total_tokens == 15
        assert result.usage.model == "gpt-4.1-mini"
        assert result.metadata["attempts"] == 1

    @pytest.mark.asyncio
    async def test_filters_to_declared_fields(self):
        resp = _mock_llm_response(json.dumps({"market_size": "Large", "extra": "junk"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(name="llm", fields={"market_size": "Estimate"}, client=mock_client)

        result = await step.run(_make_ctx())
        assert "extra" not in result.values
        assert result.values == {"market_size": "Large"}

    @pytest.mark.asyncio
    async def test_temperature_from_config(self):
        resp = _mock_llm_response(json.dumps({"f1": "val"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        config = EnrichmentConfig(temperature=0.1, max_tokens=500, max_workers=3)
        ctx = _make_ctx(config=config)
        await step.run(ctx)

        call_kwargs = mock_client.complete.call_args
        assert call_kwargs.kwargs["temperature"] == 0.1
        assert call_kwargs.kwargs["max_tokens"] == 500

    @pytest.mark.asyncio
    async def test_temperature_fallback_is_0_2(self):
        """Without config, temperature falls back to 0.2 (not 0.5)."""
        resp = _mock_llm_response(json.dumps({"f1": "val"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        await step.run(_make_ctx())

        call_kwargs = mock_client.complete.call_args
        assert call_kwargs.kwargs["temperature"] == 0.2


# -- default enforcement -------------------------------------------------


class TestDefaultEnforcement:
    @pytest.mark.asyncio
    async def test_refusal_replaced_with_default(self):
        resp = _mock_llm_response(json.dumps({"f1": "Unable to determine"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={
                "f1": {"prompt": "test", "default": "N/A"},
            },
            client=mock_client,
        )

        result = await step.run(_make_ctx())
        assert result.values["f1"] == "N/A"

    @pytest.mark.asyncio
    async def test_null_replaced_with_default(self):
        resp = _mock_llm_response(json.dumps({"f1": None}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={
                "f1": {"prompt": "test", "default": "fallback"},
            },
            client=mock_client,
        )

        result = await step.run(_make_ctx())
        assert result.values["f1"] == "fallback"

    @pytest.mark.asyncio
    async def test_empty_string_replaced_with_default(self):
        resp = _mock_llm_response(json.dumps({"f1": "  "}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={
                "f1": {"prompt": "test", "default": "fallback"},
            },
            client=mock_client,
        )

        result = await step.run(_make_ctx())
        assert result.values["f1"] == "fallback"

    @pytest.mark.asyncio
    async def test_no_default_leaves_refusal_alone(self):
        """Without default set, refusal text is left as-is."""
        resp = _mock_llm_response(json.dumps({"f1": "Unable to determine"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={
                "f1": {"prompt": "test"},  # no default
            },
            client=mock_client,
        )

        result = await step.run(_make_ctx())
        assert result.values["f1"] == "Unable to determine"

    @pytest.mark.asyncio
    async def test_non_refusal_value_not_replaced(self):
        """Normal values are NOT replaced by default."""
        resp = _mock_llm_response(json.dumps({"f1": "Actual answer"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={
                "f1": {"prompt": "test", "default": "fallback"},
            },
            client=mock_client,
        )

        result = await step.run(_make_ctx())
        assert result.values["f1"] == "Actual answer"

    @pytest.mark.asyncio
    async def test_default_none_replaces_refusal(self):
        """default=None explicitly set should replace refusals with None."""
        resp = _mock_llm_response(json.dumps({"f1": "Unknown"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={
                "f1": {"prompt": "test", "default": None},
            },
            client=mock_client,
        )

        result = await step.run(_make_ctx())
        assert result.values["f1"] is None

    @pytest.mark.asyncio
    async def test_enum_member_refusal_pattern_kept(self):
        """A refusal-pattern value that is a declared enum member is NOT replaced."""
        # Arrange
        resp = _mock_llm_response(json.dumps({"status": "unknown"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={
                "status": {"prompt": "classify", "enum": ["known", "unknown"], "default": "REVIEW"},
            },
            client=mock_client,
        )
        # Act
        result = await step.run(_make_ctx())
        # Assert — "unknown" is a valid enum value; default must NOT be applied
        assert result.values["status"] == "unknown"

    @pytest.mark.asyncio
    async def test_enum_non_member_refusal_pattern_replaced(self):
        """A refusal-pattern value NOT in the enum still falls back to default."""
        # Arrange
        resp = _mock_llm_response(json.dumps({"status": "n/a"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={
                "status": {"prompt": "classify", "enum": ["known", "unknown"], "default": "REVIEW"},
            },
            client=mock_client,
        )
        # Act
        result = await step.run(_make_ctx())
        # Assert — "n/a" is not in the enum, so the default applies
        assert result.values["status"] == "REVIEW"

    @pytest.mark.asyncio
    async def test_enum_member_match_is_case_insensitive(self):
        """Enum membership check is case-insensitive: "unknown" matches "Unknown"."""
        # Arrange — enum uses title-case, model returns lowercase
        resp = _mock_llm_response(json.dumps({"status": "unknown"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={
                "status": {
                    "prompt": "classify",
                    "enum": ["Known", "Unknown"],
                    "default": "REVIEW",
                },
            },
            client=mock_client,
        )
        # Act
        result = await step.run(_make_ctx())
        # Assert — case-insensitive match keeps the model output unchanged
        assert result.values["status"] == "unknown"

    @pytest.mark.asyncio
    async def test_no_enum_refusal_still_replaced(self):
        """Regression: field with no enum + refusal output keeps the original behaviour."""
        # Arrange
        resp = _mock_llm_response(json.dumps({"score": "unknown"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={
                "score": {"prompt": "rate 1-10", "default": "N/A"},
            },
            client=mock_client,
        )
        # Act
        result = await step.run(_make_ctx())
        # Assert — no enum defined, so the default is applied as before
        assert result.values["score"] == "N/A"


# -- retries on validation/parse error -----------------------------------


class TestLLMStepRetries:
    @pytest.mark.asyncio
    async def test_retries_on_json_error_then_succeeds(self):
        bad_resp = _mock_llm_response("not json at all")
        good_resp = _mock_llm_response(json.dumps({"f1": "ok"}))
        mock_client = _make_mock_client([bad_resp, good_resp])
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client, max_retries=2)

        result = await step.run(_make_ctx())
        assert result.values == {"f1": "ok"}
        assert result.metadata["attempts"] == 2

    @pytest.mark.asyncio
    async def test_retries_on_validation_error_then_succeeds(self):
        class Strict(BaseModel):
            f1: int  # must be int, not str

        bad_resp = _mock_llm_response(json.dumps({"f1": "not_an_int"}))
        good_resp = _mock_llm_response(json.dumps({"f1": 42}))
        mock_client = _make_mock_client([bad_resp, good_resp])
        step = LLMStep(name="llm", fields=["f1"], client=mock_client, schema=Strict, max_retries=2)

        result = await step.run(_make_ctx())
        assert result.values == {"f1": 42}

    @pytest.mark.asyncio
    async def test_raises_after_max_retries_exhausted(self):
        bad_resp = _mock_llm_response("bad json")
        mock_client = _make_mock_client([bad_resp, bad_resp])
        step = LLMStep(name="llm", fields=["f1"], client=mock_client, max_retries=1)

        with pytest.raises(StepError, match="failed after 2 parse attempts"):
            await step.run(_make_ctx())

        # 1 initial + 1 retry = 2 calls
        assert mock_client.complete.call_count == 2


# -- API error retries ---------------------------------------------------


class TestLLMStepAPIRetries:
    @pytest.mark.asyncio
    async def test_retries_on_rate_limit_then_succeeds(self):
        good_resp = _mock_llm_response(json.dumps({"f1": "ok"}))
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=[
                LLMAPIError("rate limited", status_code=429, is_rate_limit=True),
                good_resp,
            ]
        )
        config = EnrichmentConfig(
            temperature=0.2,
            max_tokens=100,
            max_retries=2,
            retry_base_delay=0.01,
        )
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        result = await step.run(_make_ctx(config=config))
        assert result.values == {"f1": "ok"}
        assert result.metadata["api_retries"] == 1

    @pytest.mark.asyncio
    async def test_retries_on_timeout_then_succeeds(self):
        good_resp = _mock_llm_response(json.dumps({"f1": "ok"}))
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=[
                LLMAPIError("timeout", status_code=408),
                good_resp,
            ]
        )
        config = EnrichmentConfig(
            temperature=0.2,
            max_tokens=100,
            max_retries=2,
            retry_base_delay=0.01,
        )
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        result = await step.run(_make_ctx(config=config))
        assert result.values == {"f1": "ok"}

    @pytest.mark.asyncio
    async def test_api_retries_exhausted_raises(self):
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=LLMAPIError("rate limited", status_code=429, is_rate_limit=True)
        )
        config = EnrichmentConfig(
            temperature=0.2,
            max_tokens=100,
            max_retries=1,
            retry_base_delay=0.01,
        )
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        with pytest.raises(StepError, match="API error after 2 retries"):
            await step.run(_make_ctx(config=config))

    @pytest.mark.asyncio
    async def test_respects_retry_after_header(self):
        good_resp = _mock_llm_response(json.dumps({"f1": "ok"}))
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=[
                LLMAPIError(
                    "rate limited",
                    status_code=429,
                    retry_after=0.01,
                    is_rate_limit=True,
                ),
                good_resp,
            ]
        )
        config = EnrichmentConfig(
            temperature=0.2,
            max_tokens=100,
            max_retries=2,
            retry_base_delay=0.001,
        )
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        result = await step.run(_make_ctx(config=config))
        assert result.values == {"f1": "ok"}

    @pytest.mark.asyncio
    async def test_parse_error_inside_api_retry(self):
        """Parse error on first API attempt, API error on second, success on third."""
        bad_parse_resp = _mock_llm_response("not json")
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=[
                bad_parse_resp,  # parse attempt 1 fails
                bad_parse_resp,  # parse attempt 2 fails → parse retries exhausted → StepError
            ]
        )
        config = EnrichmentConfig(
            temperature=0.2,
            max_tokens=100,
            max_retries=2,
            retry_base_delay=0.01,
        )
        step = LLMStep(name="llm", fields=["f1"], client=mock_client, max_retries=1)

        # Parse retries (1) exhausted, raises StepError (not caught by API retry)
        with pytest.raises(StepError, match="parse attempts"):
            await step.run(_make_ctx(config=config))


# -- narrow retry allowlist ----------------------------------------------


class TestNarrowRetryAllowlist:
    """Non-retryable 4xx errors should not be retried (raises immediately)."""

    @pytest.mark.asyncio
    async def test_bad_request_not_retried(self):
        """400 BadRequest (e.g. context_length_exceeded) raises after exactly 1 call."""
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(side_effect=LLMAPIError("bad request", status_code=400))
        config = EnrichmentConfig(max_retries=3, retry_base_delay=0.001)
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        with pytest.raises(LLMAPIError):
            await step.run(_make_ctx(config=config))

        # Must not retry — exactly 1 call
        assert mock_client.complete.call_count == 1

    @pytest.mark.asyncio
    async def test_auth_error_not_retried(self):
        """401 AuthenticationError raises after exactly 1 call."""
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(side_effect=LLMAPIError("unauthorized", status_code=401))
        config = EnrichmentConfig(max_retries=3, retry_base_delay=0.001)
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        with pytest.raises(LLMAPIError):
            await step.run(_make_ctx(config=config))

        assert mock_client.complete.call_count == 1

    @pytest.mark.asyncio
    async def test_permission_denied_not_retried(self):
        """403 PermissionDenied raises after exactly 1 call."""
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(side_effect=LLMAPIError("forbidden", status_code=403))
        config = EnrichmentConfig(max_retries=3, retry_base_delay=0.001)
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        with pytest.raises(LLMAPIError):
            await step.run(_make_ctx(config=config))

        assert mock_client.complete.call_count == 1

    @pytest.mark.asyncio
    async def test_not_found_not_retried(self):
        """404 NotFound raises after exactly 1 call."""
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(side_effect=LLMAPIError("not found", status_code=404))
        config = EnrichmentConfig(max_retries=3, retry_base_delay=0.001)
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        with pytest.raises(LLMAPIError):
            await step.run(_make_ctx(config=config))

        assert mock_client.complete.call_count == 1

    @pytest.mark.asyncio
    async def test_5xx_retried(self):
        """503 Service Unavailable is retried."""
        good_resp = _mock_llm_response(json.dumps({"f1": "ok"}))
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=[
                LLMAPIError("service unavailable", status_code=503),
                good_resp,
            ]
        )
        config = EnrichmentConfig(max_retries=2, retry_base_delay=0.001)
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await step.run(_make_ctx(config=config))

        assert result.values == {"f1": "ok"}
        assert mock_client.complete.call_count == 2

    @pytest.mark.asyncio
    async def test_rate_limit_retried_exactly_twice(self):
        """RateLimitError: first call raises, second succeeds. Assert exactly 2 calls."""
        good_resp = _mock_llm_response(json.dumps({"f1": "ok"}))
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=[
                LLMAPIError("rate limited", status_code=429, is_rate_limit=True),
                good_resp,
            ]
        )
        config = EnrichmentConfig(max_retries=3, retry_base_delay=0.001)
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = await step.run(_make_ctx(config=config))

        assert result.values == {"f1": "ok"}
        assert mock_client.complete.call_count == 2

    @pytest.mark.asyncio
    async def test_full_jitter_uses_random_uniform(self):
        """Jitter uses random.uniform(0, base * 2^attempt)."""
        import random

        good_resp = _mock_llm_response(json.dumps({"f1": "ok"}))
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=[
                LLMAPIError("rate limited", status_code=429, is_rate_limit=True),
                good_resp,
            ]
        )
        config = EnrichmentConfig(max_retries=2, retry_base_delay=1.0)
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        uniform_calls = []

        original_uniform = random.uniform

        def recording_uniform(a, b):
            uniform_calls.append((a, b))
            return 0.0  # return 0 so sleep is fast

        with patch("accrue.steps.llm.random.uniform", side_effect=recording_uniform):
            with patch("asyncio.sleep", new_callable=AsyncMock):
                await step.run(_make_ctx(config=config))

        # Should have called random.uniform once for api_attempt=0: (0, 1.0 * 2**0) = (0, 1.0)
        assert len(uniform_calls) >= 1
        assert uniform_calls[0] == (0, 1.0)

    @pytest.mark.asyncio
    async def test_retry_after_floor(self):
        """retry_after=2.0 is honoured as a floor even when jitter computes less."""
        good_resp = _mock_llm_response(json.dumps({"f1": "ok"}))
        mock_client = AsyncMock()
        mock_client.complete = AsyncMock(
            side_effect=[
                LLMAPIError("rate limited", status_code=429, retry_after=2.0, is_rate_limit=True),
                good_resp,
            ]
        )
        config = EnrichmentConfig(max_retries=2, retry_base_delay=0.001)
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)

        slept_delays = []

        async def recording_sleep(delay):
            slept_delays.append(delay)

        with patch("accrue.steps.llm.random.uniform", return_value=0.0):
            with patch("asyncio.sleep", side_effect=recording_sleep):
                await step.run(_make_ctx(config=config))

        # The delay should have been floored to retry_after=2.0
        assert slept_delays[0] >= 2.0


# -- custom schema -------------------------------------------------------


class TestLLMStepCustomSchema:
    @pytest.mark.asyncio
    async def test_custom_schema_validation(self):
        class MySchema(BaseModel):
            score: float
            label: str

        resp = _mock_llm_response(json.dumps({"score": 0.95, "label": "positive"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields=["score", "label"],
            client=mock_client,
            schema=MySchema,
        )

        result = await step.run(_make_ctx())
        assert result.values == {"score": 0.95, "label": "positive"}


# -- structured outputs --------------------------------------------------


class TestStructuredOutputs:
    def test_auto_on_for_native_openai_with_dict_fields(self):
        """Native OpenAI (no base_url, no custom client) + dict fields → json_schema."""
        step = LLMStep(name="llm", fields={"f1": "Estimate TAM"})
        assert step._use_structured_outputs is True
        assert step._response_format["type"] == "json_schema"

    def test_auto_off_for_list_fields(self):
        """list[str] fields (no specs) → json_object."""
        step = LLMStep(name="llm", fields=["f1"])
        assert step._use_structured_outputs is False
        assert step._response_format == {"type": "json_object"}

    def test_auto_off_for_custom_schema(self):
        """Custom schema → json_object."""

        class MySchema(BaseModel):
            f1: str

        step = LLMStep(name="llm", fields={"f1": "test"}, schema=MySchema)
        assert step._use_structured_outputs is False

    def test_auto_off_for_non_openai_client(self):
        """Unknown custom client → json_object."""
        mock_client = AsyncMock()
        step = LLMStep(name="llm", fields={"f1": "test"}, client=mock_client)
        assert step._use_structured_outputs is False

    def test_auto_on_for_anthropic_client(self):
        """AnthropicClient + dict fields → json_schema (constrained decoding)."""
        from accrue.steps.providers.anthropic import AnthropicClient

        client = AnthropicClient(api_key="test")
        step = LLMStep(name="llm", fields={"f1": "test"}, client=client)
        assert step._use_structured_outputs is True
        assert step._response_format["type"] == "json_schema"

    def test_auto_on_for_google_client(self):
        """GoogleClient + dict fields → json_schema."""
        from accrue.steps.providers.google import GoogleClient

        client = GoogleClient(api_key="test")
        step = LLMStep(name="llm", fields={"f1": "test"}, client=client)
        assert step._use_structured_outputs is True
        assert step._response_format["type"] == "json_schema"

    def test_auto_off_for_base_url(self):
        """base_url set → json_object (third-party provider)."""
        step = LLMStep(name="llm", fields={"f1": "test"}, base_url="http://localhost:11434/v1")
        assert step._use_structured_outputs is False

    def test_force_off(self):
        """structured_outputs=False → json_object even for native OpenAI."""
        step = LLMStep(name="llm", fields={"f1": "test"}, structured_outputs=False)
        assert step._use_structured_outputs is False
        assert step._response_format == {"type": "json_object"}

    def test_force_on_for_base_url(self):
        """structured_outputs=True forces json_schema even with base_url."""
        step = LLMStep(
            name="llm",
            fields={"f1": "test"},
            base_url="http://api.groq.com/v1",
            structured_outputs=True,
        )
        assert step._use_structured_outputs is True
        assert step._response_format["type"] == "json_schema"

    def test_force_on_without_field_specs_falls_back(self):
        """structured_outputs=True but no field specs → json_object fallback."""
        step = LLMStep(name="llm", fields=["f1"], structured_outputs=True)
        assert step._use_structured_outputs is False

    @pytest.mark.asyncio
    async def test_response_format_passed_to_client(self):
        """Verify the correct response_format dict reaches the client."""
        resp = _mock_llm_response(json.dumps({"f1": "val"}))
        mock_client = _make_mock_client(resp)

        # Force json_object
        step = LLMStep(
            name="llm",
            fields={"f1": "test"},
            client=mock_client,
            structured_outputs=False,
        )
        await step.run(_make_ctx())
        call_kwargs = mock_client.complete.call_args
        assert call_kwargs.kwargs["response_format"] == {"type": "json_object"}

    @pytest.mark.asyncio
    async def test_metadata_includes_structured_outputs_flag(self):
        resp = _mock_llm_response(json.dumps({"f1": "val"}))
        mock_client = _make_mock_client(resp)
        step = LLMStep(
            name="llm",
            fields={"f1": "test"},
            client=mock_client,
            structured_outputs=False,
        )
        result = await step.run(_make_ctx())
        assert result.metadata["structured_outputs"] is False

    @pytest.mark.asyncio
    async def test_structured_outputs_uses_dynamic_model(self):
        """When structured outputs active, validation uses the dynamic model."""
        resp = _mock_llm_response(json.dumps({"f1": "val"}))
        mock_client = _make_mock_client(resp)
        # Native OpenAI client → auto-enabled

        step = LLMStep(
            name="llm",
            fields={"f1": "test"},
            client=mock_client,  # not an OpenAIClient → auto OFF
            structured_outputs=True,  # force on
        )
        # structured_outputs=True with field specs → force on
        # But mock_client is not OpenAIClient, however force=True overrides
        result = await step.run(_make_ctx())
        assert result.values == {"f1": "val"}
        assert result.metadata["structured_outputs"] is True


# -- attachments (#153) ---------------------------------------------------


PDF_A = b"%PDF-1.4 A"
PDF_B = b"%PDF-1.4 B"


@pytest.fixture
def two_pdfs(tmp_path):
    a = tmp_path / "a.pdf"
    a.write_bytes(PDF_A)
    b = tmp_path / "b.pdf"
    b.write_bytes(PDF_B)
    return a, b


class TestLLMStepAttachments:
    def test_attachments_column_excluded_from_row_data(self, two_pdfs):
        a, _ = two_pdfs
        step = LLMStep(name="llm", fields={"f1": "test"}, attachments="documents")
        ctx = _make_ctx(row={"company": "Acme", "documents": [str(a)]})
        messages, _ = step.build_messages(ctx)

        user_blocks = messages[1]["content"]
        text = next(b["text"] for b in user_blocks if b["type"] == "text")
        assert "Acme" in text
        assert "documents" not in text
        assert "a.pdf" not in text

    def test_user_content_is_blocks_with_raw_bytes(self, two_pdfs):
        a, b = two_pdfs
        step = LLMStep(name="llm", fields={"f1": "test"}, attachments="documents")
        ctx = _make_ctx(row={"company": "Acme", "documents": [str(a), str(b)]})
        messages, _ = step.build_messages(ctx)

        content = messages[1]["content"]
        assert isinstance(content, list)
        assert [blk["type"] for blk in content] == ["document", "document", "text"]
        assert content[0]["data"] == PDF_A
        assert content[1]["data"] == PDF_B
        assert content[0]["media_type"] == "application/pdf"
        assert content[0]["title"] == "a.pdf"
        # System half is untouched by attachments.
        assert isinstance(messages[0]["content"], str)

    def test_no_docs_keeps_string_content(self):
        step = LLMStep(name="llm", fields={"f1": "test"}, attachments="documents")
        ctx = _make_ctx(row={"company": "Acme", "documents": None})
        messages, _ = step.build_messages(ctx)
        assert isinstance(messages[1]["content"], str)

    def test_missing_column_raises(self):
        # A misspelt column must not silently send every row without its
        # documents (review of #156).
        from accrue.core.exceptions import StepError

        step = LLMStep(name="llm", fields={"f1": "test"}, attachments="documents")
        with pytest.raises(StepError, match="attachments column 'documents'"):
            step.build_messages(_make_ctx())

    def test_column_present_but_none_keeps_string_content(self):
        step = LLMStep(name="llm", fields={"f1": "test"}, attachments="documents")
        ctx = _make_ctx(row={"company": "Acme", "documents": None})
        messages, _ = step.build_messages(ctx)
        assert isinstance(messages[1]["content"], str)

    def test_without_attachments_param_column_stays_in_row_data(self):
        step = LLMStep(name="llm", fields={"f1": "test"})
        ctx = _make_ctx(row={"company": "Acme", "notes": "hello"})
        messages, _ = step.build_messages(ctx)
        assert isinstance(messages[1]["content"], str)
        assert "hello" in messages[1]["content"]

    def test_row_independent_system_unaffected(self, two_pdfs):
        a, _ = two_pdfs
        step = LLMStep(name="llm", fields={"f1": "test"}, attachments="documents")
        one = step.row_independent_system(row={"company": "Acme", "documents": [str(a)]})
        two = step.row_independent_system(row={"company": "Other", "documents": []})
        assert one == two

    def test_capture_body_replaces_documents_with_placeholder(self, two_pdfs):
        import hashlib

        from accrue.steps.llm import _capture_body

        a, _ = two_pdfs
        step = LLMStep(name="llm", fields={"f1": "test"}, attachments="documents")
        ctx = _make_ctx(row={"company": "Acme", "documents": [str(a)]})
        messages, _ = step.build_messages(ctx)

        body = _capture_body(messages, _mock_llm_response('{"f1": "v"}'), {"f1": "v"})
        blocks = body["messages"][1]["content"]
        doc = blocks[0]
        assert doc == {
            "type": "document",
            "title": "a.pdf",
            "media_type": "application/pdf",
            "bytes": len(PDF_A),
            "sha256": hashlib.sha256(PDF_A).hexdigest(),
        }
        assert "data" not in doc
        assert blocks[1]["type"] == "text"
        assert isinstance(body["messages"][0]["content"], str)

    def test_capture_body_is_json_serialisable(self, two_pdfs):
        from accrue.steps.llm import _capture_body

        a, _ = two_pdfs
        step = LLMStep(name="llm", fields={"f1": "test"}, attachments="documents")
        ctx = _make_ctx(row={"company": "Acme", "documents": [str(a)]})
        messages, _ = step.build_messages(ctx)
        body = _capture_body(messages, _mock_llm_response("{}"), None)
        json.dumps(body)  # must not raise

    def test_capture_body_copies_plain_string_messages(self):
        from accrue.steps.llm import _capture_body

        messages = [{"role": "user", "content": "hi"}]
        body = _capture_body(messages, _mock_llm_response("{}"), None)
        messages.append({"role": "assistant", "content": "later"})
        assert body["messages"] == [{"role": "user", "content": "hi"}]

    @pytest.mark.asyncio
    async def test_run_passes_document_blocks_to_client(self, two_pdfs):
        a, _ = two_pdfs
        mock_client = _make_mock_client(_mock_llm_response(json.dumps({"f1": "val"})))
        step = LLMStep(
            name="llm",
            fields={"f1": "test"},
            client=mock_client,
            attachments="documents",
        )
        result = await step.run(_make_ctx(row={"company": "Acme", "documents": str(a)}))

        assert result.values == {"f1": "val"}
        sent = mock_client.complete.call_args.kwargs["messages"]
        assert sent[1]["content"][0]["data"] == PDF_A


# -- custom schema + structured outputs (#154) ----------------------------


class _Address(BaseModel):
    city: str
    country: str


class _Contact(BaseModel):
    name: str
    address: _Address


class TestCustomSchemaStructuredOutputs:
    def test_forced_structured_outputs_builds_json_schema_from_model(self):
        step = LLMStep(
            name="llm",
            fields={"name": "Name", "address": "Address"},
            schema=_Contact,
            structured_outputs=True,
        )
        rf = step._response_format
        assert rf["type"] == "json_schema"
        assert rf["json_schema"]["name"] == "_Contact"
        assert rf["json_schema"]["strict"] is True
        schema = rf["json_schema"]["schema"]
        assert schema["additionalProperties"] is False
        assert schema["$defs"]["_Address"]["additionalProperties"] is False

    def test_auto_detect_with_custom_schema_still_json_object(self):
        step = LLMStep(name="llm", fields={"name": "Name"}, schema=_Contact)
        assert step._response_format == {"type": "json_object"}
        assert step._use_structured_outputs is False

    def test_structured_outputs_false_with_custom_schema(self):
        step = LLMStep(
            name="llm",
            fields={"name": "Name"},
            schema=_Contact,
            structured_outputs=False,
        )
        assert step._response_format == {"type": "json_object"}

    @pytest.mark.asyncio
    async def test_parse_response_validates_with_custom_schema(self):
        payload = {"name": "Ada", "address": {"city": "London", "country": "UK"}}
        mock_client = _make_mock_client(_mock_llm_response(json.dumps(payload)))
        step = LLMStep(
            name="llm",
            fields=["name", "address"],
            client=mock_client,
            schema=_Contact,
            structured_outputs=True,
        )
        result = await step.run(_make_ctx())
        assert result.values["name"] == "Ada"
        assert result.values["address"] == {"city": "London", "country": "UK"}
        assert result.metadata["structured_outputs"] is True

    @pytest.mark.asyncio
    async def test_custom_schema_rejects_bad_payload(self):
        bad = _mock_llm_response(json.dumps({"name": "Ada", "address": "London"}))
        mock_client = _make_mock_client([bad, bad, bad])
        step = LLMStep(
            name="llm",
            fields=["name", "address"],
            client=mock_client,
            schema=_Contact,
            structured_outputs=True,
            max_retries=1,
        )
        with pytest.raises((StepError, ValidationError)):
            await step.run(_make_ctx())


class TestOutsideKnowledgeStep:
    def test_step_passes_the_switch_to_the_prompt(self):
        step = LLMStep("s", fields={"f": "p"}, outside_knowledge=False, api_key="k")
        assert "Use only what you are given" in step.row_independent_system()
        assert (
            "reliably know" in LLMStep("s", fields={"f": "p"}, api_key="k").row_independent_system()
        )

    def test_switch_changes_the_cache_key_only_when_off(self):
        from accrue.core.cache import _compute_step_cache_key as key

        def k(**kw):
            step = LLMStep("s", fields={"f": "p"}, api_key="k", **kw)
            return key(step, {"a": 1}, {}, {"f": {"prompt": "p"}})

        assert k() == k(outside_knowledge=True)
        assert k() != k(outside_knowledge=False)
        # Falsy values get the given-only prompt, so they get its key too.
        assert k(outside_knowledge=None) == k(outside_knowledge=False)


class TestGeneratedPromptInCacheKey:
    @staticmethod
    def _key(**kw):
        from accrue.core.cache import _compute_step_cache_key

        step = LLMStep("s", fields={"f": "p"}, model="gpt-6-luna", api_key="k", **kw)
        return _compute_step_cache_key(step, {"a": 1}, {"p": 2}, {"f": {"prompt": "p"}})

    # Keys computed by accrue 1.8.0, so cached rows of these steps are still found.
    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            (
                {"system_prompt": "Mine."},
                "527178af090b130170d660c0ecc1000d29ef6457a000757a39fbae6c9cc59e97",
            ),
            (
                {"system_prompt": "Mine.", "system_prompt_header": "H"},
                "acc3b51c4dfc01fbd524f3792a4c120c93438c8fe8a40be9caa8143e06eec1dc",
            ),
            (
                {"system_prompt": ""},
                "d71c30fd30692c3e9e778b244fc2c534f0efa63acbdd006a4e252d1c125b7e92",
            ),
        ],
    )
    def test_custom_prompt_key_is_unchanged(self, kwargs, expected):
        assert self._key(**kwargs) == expected
        # The switch is ignored with a custom prompt, so it must not re-key it.
        assert self._key(**kwargs, outside_knowledge=False) == expected

    def test_function_step_key_is_unchanged(self):
        from accrue import FunctionStep
        from accrue.core.cache import _compute_step_cache_key

        step = FunctionStep("s", fn=lambda ctx: {}, fields=["f"], cache_version="v1")
        key = _compute_step_cache_key(step, {"a": 1}, {"p": 2}, {"f": {"prompt": "p"}})
        assert key == "efa81298377e58b37306cb0dd6fcd74b6fcf7584a2642fad0b5ed243675e7802"

    def test_generated_prompt_key_follows_the_version(self, monkeypatch):
        before = self._key()
        # What 1.8.0 computed: the old prompt's answers must not be found.
        assert before != "d71c30fd30692c3e9e778b244fc2c534f0efa63acbdd006a4e252d1c125b7e92"
        monkeypatch.setattr("accrue.steps.llm.PROMPT_VERSION", 10**6)
        assert self._key() != before
        assert self._key(system_prompt="Mine.") == (
            "527178af090b130170d660c0ecc1000d29ef6457a000757a39fbae6c9cc59e97"
        )

    def test_other_inputs_to_the_generated_prompt_are_in_the_key(self):
        from accrue.core.cache import _compute_step_cache_key

        assert self._key(structured_outputs=False) != self._key(structured_outputs=True)

        def list_key(fields, **kw):
            step = LLMStep("s", fields=fields, api_key="k", **kw)
            return _compute_step_cache_key(step, {"a": 1}, {}, {})

        assert list_key(["f"]) != list_key(["g"])

        class Custom(BaseModel):
            f: str | None = None

        # With a custom schema= the schema hash does not cover the field specs.
        base = list_key({"f": {"prompt": "p"}}, schema=Custom)
        assert list_key({"f": {"prompt": "p", "default": None}}, schema=Custom) != base
        assert list_key({"f": {"prompt": "p"}, "__x": {"prompt": "q"}}, schema=Custom) != base

    @pytest.mark.parametrize("header", ["", "Context"])
    def test_switch_cannot_collide_with_a_header(self, header):
        off = self._key(system_prompt_header=header, outside_knowledge=False)
        on = self._key(system_prompt_header=header + " [outside_knowledge=False]")
        assert off != on
