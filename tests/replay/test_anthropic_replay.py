"""Anthropic, replayed from recordings. See ``README.md``.

Two API versions are covered on purpose. ``2023-06-01`` accepts ``temperature``
on some models; ``2026-10-21``, which the SDK sends by default from 2.0, accepts
it on none. accrue withholds its own temperature wherever it would be rejected
(#109, #190) and never withholds one the user set.
"""

from __future__ import annotations

from enum import Enum
from typing import Any

import pytest
from pydantic import BaseModel, Field

from accrue import LLMStep

from .scenarios import FIELDS, ROWS, anthropic_answer, assert_anthropic_usage, run_step

OLD_VERSION = "2023-06-01"
NEW_VERSION = "2026-10-21"
OLD_HEADERS = {"extra_headers": {"anthropic-version": OLD_VERSION}}

NO_THINKING = {"thinking": {"type": "disabled"}}


def facts(model: str, **kwargs: Any) -> LLMStep:
    from accrue.providers import AnthropicClient

    settings: dict[str, Any] = {"fields": FIELDS, "max_tokens": 300, **kwargs}
    return LLMStep("facts", client=AnthropicClient(), model=model, **settings)


def assert_rows_match(run, tape) -> None:
    """Each output row is the JSON in its recorded response."""
    assert [str(e) for e in run.errors] == []
    assert len(tape.responses) == len(run.rows)
    for row, response in zip(run.rows, tape.responses):
        answer = anthropic_answer(response)
        assert {name: row[name] for name in answer} == answer


def assert_no_temperature(tape) -> None:
    for i, request in enumerate(tape.requests):
        assert "temperature" not in request.raw, (
            f"request {i} sends temperature={request.raw['temperature']} to "
            f"{request.raw['model']} on API version {request.headers['anthropic-version']}, "
            "which rejects it (#109)"
        )


class TestTemperature:
    def test_temperature_sent(self, cassette):
        """The one combination that still takes accrue's default temperature."""
        with cassette("anthropic/temperature_sent") as tape:
            run = run_step(facts("claude-haiku-4-5", provider_kwargs=OLD_HEADERS))
        (request,) = tape.requests
        assert request.headers["anthropic-version"] == OLD_VERSION
        assert request.raw["temperature"] == 0.2
        assert request.raw["output_config"]["format"]["type"] == "json_schema"
        (system,) = request.raw["system"]
        assert system["cache_control"] == {"type": "ephemeral"}
        assert_rows_match(run, tape)
        assert_anthropic_usage(run, tape.responses)

    @pytest.mark.parametrize("set_by", ["default", "config"])
    def test_no_temperature_for_model(self, cassette, set_by):
        """Claude 5 rejects it on every API version. #109 sent it."""
        with cassette("anthropic/no_temperature_for_model") as tape:
            config = {"temperature": 0.7} if set_by == "config" else {}
            run = run_step(
                facts("claude-sonnet-5", provider_kwargs={**OLD_HEADERS, **NO_THINKING}), **config
            )
            assert_no_temperature(tape)
        assert tape.requests[0].headers["anthropic-version"] == OLD_VERSION
        assert_rows_match(run, tape)
        assert_anthropic_usage(run, tape.responses)

    def test_no_temperature_for_api_version(self, cassette):
        """The new API version rejects it on a model that takes it on the old one."""
        with cassette("anthropic/no_temperature_for_api_version") as tape:
            run = run_step(facts("claude-haiku-4-5"))
            assert_no_temperature(tape)
        assert tape.requests[0].headers["anthropic-version"] >= NEW_VERSION
        assert_rows_match(run, tape)
        assert_anthropic_usage(run, tape.responses)

    def test_no_temperature_recommended_model(self, cassette):
        """The Claude model the docs recommend, exactly as a new user runs it."""
        with cassette("anthropic/no_temperature_recommended_model") as tape:
            run = run_step(facts("claude-haiku-5-5", max_tokens=1000))
            assert_no_temperature(tape)
        assert tape.requests[0].headers["anthropic-version"] >= NEW_VERSION
        assert_rows_match(run, tape)
        assert_anthropic_usage(run, tape.responses)

    def test_temperature_override_accepted(self, cassette):
        """A temperature the user sets is sent where accrue's own is withheld."""
        with cassette("anthropic/temperature_override_accepted") as tape:
            run = run_step(
                facts(
                    "claude-haiku-5-5",
                    provider_kwargs={**OLD_HEADERS, **NO_THINKING, "temperature": 1.0},
                )
            )
        (request,) = tape.requests
        assert request.raw["temperature"] == 1.0
        assert_rows_match(run, tape)
        assert_anthropic_usage(run, tape.responses)

    def test_temperature_override_rejected(self, cassette):
        """And it is not retried away when the API refuses it: the row fails, once."""
        with cassette("anthropic/temperature_override_rejected", expect_status=400) as tape:
            run = run_step(
                facts(
                    "claude-haiku-5-5",
                    provider_kwargs={**OLD_HEADERS, **NO_THINKING, "temperature": 0.3},
                )
            )
        (request,) = tape.requests
        assert request.raw["temperature"] == 0.3
        (error,) = run.errors
        assert "temperature" in tape.responses[0]["error"]["message"]
        assert "Remove any temperature set in provider_kwargs" in str(error.error)
        assert run.cost.total_tokens == 0


class Confidence(str, Enum):
    low = "low"
    high = "high"


class Evidence(BaseModel):
    quote: str
    confidence: Confidence


class Profile(BaseModel):
    sector: str = Field(description="One word")
    evidence: list[Evidence]


class TestOutput:
    def test_custom_schema(self, cassette):
        """A nested Pydantic model with an enum, as the decoder's schema."""
        with cassette("anthropic/custom_schema") as tape:
            run = run_step(
                facts(
                    "claude-haiku-5-5",
                    fields={
                        "sector": {"prompt": "The company's sector"},
                        "evidence": {"prompt": "One quote from the row, with your confidence"},
                    },
                    schema=Profile,
                    structured_outputs=True,
                    provider_kwargs=NO_THINKING,
                )
            )
        schema = tape.requests[0].raw["output_config"]["format"]["schema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == {"sector", "evidence"}
        assert schema["$defs"]["Confidence"]["enum"] == ["low", "high"]
        assert_rows_match(run, tape)
        assert_anthropic_usage(run, tape.responses)

    def test_truncated(self, cassette):
        """Cut off at max_tokens: the row fails once and is not retried."""
        with cassette("anthropic/truncated") as tape:
            run = run_step(
                facts("claude-haiku-5-5", max_tokens=8, provider_kwargs=NO_THINKING), ROWS[:1]
            )
        assert tape.responses[0]["stop_reason"] == "max_tokens"
        assert len(tape.requests) == 1
        (error,) = run.errors
        assert "truncated at max_tokens=8" in str(error.error)
