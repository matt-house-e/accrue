"""Anthropic, replayed from recordings. See ``README.md``.

Two API versions are covered on purpose. ``2023-06-01`` accepts ``temperature``
on some models; ``2026-10-21``, which the SDK sends by default from 2.0, accepts
it on none. accrue withholds its own temperature wherever it would be rejected
(#109, #190) and never withholds one the user set.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel, Field

from accrue import LLMStep
from accrue.steps.prompt_builder import SOURCES_RULE_GIVEN_ONLY, SOURCES_RULE_KNOWLEDGE

from .conftest import MODE
from .scenarios import FIELDS, ROWS, anthropic_answer, assert_anthropic_usage, run_step

OLD_VERSION = "2023-06-01"
NEW_VERSION = "2026-10-21"
OLD_HEADERS = {"extra_headers": {"anthropic-version": OLD_VERSION}}

NO_THINKING = {"thinking": {"type": "disabled"}}


def facts(model: str, **kwargs: Any) -> LLMStep:
    from accrue.providers import AnthropicClient

    settings: dict[str, Any] = {"fields": FIELDS, "max_tokens": 300, **kwargs}
    return LLMStep("facts", client=AnthropicClient(), model=model, **settings)


def assert_prompts(tape, rows=ROWS[:1], fields=FIELDS) -> None:
    """Each request carries its own row and every field's instruction.

    The cassette match lets wording vary, so what must not be lost is checked here.
    """
    assert len(tape.requests) == len(rows)
    for i, (request, row) in enumerate(zip(tape.requests, rows)):
        system = request.raw["system"][0]["text"]
        user = request.raw["messages"][0]["content"]
        for column, value in row.items():
            assert value in user, f"request {i}: $.messages[0].content lacks the row's {column!r}"
        for name, spec in fields.items():
            assert name in system and spec["prompt"] in system, (
                f"request {i}: $.system[0].text lacks the field {name!r}"
            )


def assert_rows_match(run, tape, rows=ROWS[:1], fields=FIELDS) -> None:
    """Each request carries its row; each output row is the JSON in its response."""
    assert_prompts(tape, rows, fields)
    assert [str(e) for e in run.errors] == []
    assert len(tape.responses) == len(run.rows) == len(rows)
    for row, response in zip(run.rows, tape.responses):
        answer = anthropic_answer(response)
        assert {name: row[name] for name in answer} == answer


def assert_prefix_is_static(requests, rows) -> None:
    """One cached system block, the same for every row, with no row data in it.

    Checked on the text itself: the cassette match lets wording vary, and a
    recording shows the cache working whatever is sent later (#107).
    """
    assert len(requests) == len(rows)
    systems = [request.raw["system"] for request in requests]
    for system in systems:
        assert len(system) == 1, "$.system must be one block"
        assert system[0]["cache_control"] == {"type": "ephemeral"}, "$.system[0].cache_control"
    for i, (system, request) in enumerate(zip(systems, requests)):
        assert "<row_data>" not in system[0]["text"], (
            f"request {i}: $.system[0].text, the cached prefix, contains <row_data> (#107)"
        )
        for column, value in rows[i].items():
            assert value not in system[0]["text"], (
                f"request {i}: $.system[0].text, the cached prefix, contains "
                f"the row's {column!r} (#107)"
            )
            assert value in request.raw["messages"][0]["content"], (
                f"request {i}: $.messages[0].content does not contain the row's {column!r}"
            )
        assert system == systems[0], (
            f"request {i}: $.system[0].text, the cached prefix, differs from request 0 (#107)"
        )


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
        if set_by != "default" and MODE == "record":
            pytest.skip("the same request again: record it once")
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
        """A model the docs recommend, with no ``provider_kwargs`` at all."""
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
        assert_prompts(tape)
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


PROFILE_FIELDS = {
    "sector": {"prompt": "The company's sector"},
    "evidence": {"prompt": "One quote from the row, with your confidence"},
}


class TestOutput:
    def test_custom_schema(self, cassette):
        """A nested Pydantic model with an enum, as the decoder's schema."""
        with cassette("anthropic/custom_schema") as tape:
            run = run_step(
                facts(
                    "claude-haiku-5-5",
                    fields=PROFILE_FIELDS,
                    schema=Profile,
                    structured_outputs=True,
                    provider_kwargs=NO_THINKING,
                )
            )
        schema = tape.requests[0].raw["output_config"]["format"]["schema"]
        assert schema["additionalProperties"] is False
        assert set(schema["required"]) == {"sector", "evidence"}
        assert schema["$defs"]["Confidence"]["enum"] == ["low", "high"]
        assert_rows_match(run, tape, fields=PROFILE_FIELDS)
        assert_anthropic_usage(run, tape.responses)

    def test_truncated(self, cassette):
        """Cut off at max_tokens: the row fails once and is not retried."""
        with cassette("anthropic/truncated") as tape:
            run = run_step(
                facts("claude-haiku-5-5", max_tokens=8, provider_kwargs=NO_THINKING), ROWS[:1]
            )
        assert tape.responses[0]["stop_reason"] == "max_tokens"
        assert_prompts(tape)
        (error,) = run.errors
        assert "truncated at max_tokens=8" in str(error.error)

    @pytest.mark.skipif(MODE == "record", reason="replays the cassette of test_truncated")
    def test_truncated_usage(self, cassette):
        """The truncated answer was billed, so the cost report has to count it."""
        with cassette("anthropic/truncated") as tape:
            run = run_step(facts("claude-haiku-5-5", max_tokens=8, provider_kwargs=NO_THINKING))
        assert_anthropic_usage(run, tape.responses)


class TestPromptCaching:
    def test_caching(self, cassette):
        """Three rows share one cached prefix: #107 broke it, #108 hid the cost."""
        header = (Path(__file__).parent / "fixtures" / "static_header.txt").read_text("utf-8")
        with cassette("anthropic/caching") as tape:
            run = run_step(
                facts(
                    "claude-haiku-5-5",
                    system_prompt_header=header,
                    provider_kwargs=NO_THINKING,
                ),
                ROWS,
            )
            assert_prefix_is_static(tape.requests, ROWS)
            for i, request in enumerate(tape.requests):
                assert header.strip() in request.raw["system"][0]["text"], (
                    f"request {i}: $.system[0].text, the cached prefix, lacks the static header"
                )
                assert header.strip() not in request.raw["messages"][0]["content"], (
                    f"request {i}: $.messages[0].content repeats the static header, uncached"
                )

        assert_rows_match(run, tape, ROWS)
        # About the recording itself: the cache was cold, then warm.
        first, *rest = [response["usage"] for response in tape.responses]
        assert first["cache_creation_input_tokens"] > 0
        assert first["cache_read_input_tokens"] == 0
        for usage in rest:
            assert usage["cache_creation_input_tokens"] == 0
            assert usage["cache_read_input_tokens"] == first["cache_creation_input_tokens"]
        assert_anthropic_usage(run, tape.responses)

    def test_plan_counts_one_cache_write(self, cassette):
        """``plan()`` on the caching recording: one write, then reads, at full size.

        Replays the same three requests as ``test_caching``, as a plan sample of a
        300-row dataset. The rows past the sample are never sent.
        """
        from accrue import EnrichmentConfig, Pipeline

        header = (Path(__file__).parent / "fixtures" / "static_header.txt").read_text("utf-8")
        extra = [{"company": f"Example {i} Ltd", "about": "Sells things."} for i in range(297)]
        config = EnrichmentConfig(
            max_workers=1,
            enable_caching=False,
            enable_progress_bar=False,
            retry_base_delay=1.0 if MODE == "record" else 0.001,
        )
        step = facts("claude-haiku-5-5", system_prompt_header=header, provider_kwargs=NO_THINKING)
        with cassette("anthropic/caching") as tape:
            plan = Pipeline([step]).plan([dict(r) for r in ROWS] + extra, 3, config)

        assert not plan.sample_errors
        written = tape.responses[0]["usage"]["cache_creation_input_tokens"]
        est = plan.estimated_cost.steps["facts"]
        # A run of 300 rows one at a time writes the prefix once and reads it 299 times.
        assert est.cache_write_tokens == written
        assert est.cache_read_tokens == 299 * written


class TestPrompt:
    def test_outside_knowledge(self, cassette):
        """``outside_knowledge=False`` reaches the API, and changes only the prompt.

        Checked against each other, not only the cassette: wording is loose there.
        """
        with cassette("anthropic/outside_knowledge") as tape:
            runs = [
                run_step(
                    facts(
                        "claude-haiku-5-5",
                        outside_knowledge=allowed,
                        provider_kwargs=NO_THINKING,
                    )
                )
                for allowed in (True, False)
            ]
            allowed, restricted = [request.raw for request in tape.requests]
            before, after = (body["system"][0]["text"] for body in (allowed, restricted))
            assert SOURCES_RULE_KNOWLEDGE in before, "$.system[0].text lacks the default rule"
            assert after == before.replace(SOURCES_RULE_KNOWLEDGE, SOURCES_RULE_GIVEN_ONLY), (
                "$.system[0].text with outside_knowledge=False must swap that rule alone"
            )
            assert {**allowed, "system": None} == {**restricted, "system": None}
        assert_prompts(tape, [ROWS[0], ROWS[0]])
        for run, response in zip(runs, tape.responses):
            assert [str(e) for e in run.errors] == []
            answer = anthropic_answer(response)
            assert {name: run.rows[0][name] for name in answer} == answer
            assert_anthropic_usage(run, [response])
