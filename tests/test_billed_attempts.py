"""Every billed realtime attempt is in the cost report once (#239).

The real provider SDKs build the requests; a fake HTTP client answers them in memory.
"""

from __future__ import annotations

import asyncio
import json
import sys
from collections.abc import Callable
from typing import Any

import pytest

from accrue import EnrichmentConfig, FunctionStep, LLMStep, Pipeline, StepContext
from accrue.core.hooks import EnrichmentHooks
from accrue.schemas.base import UsageInfo
from accrue.steps.base import StepResult
from accrue.steps.providers.base import BatchResult, LLMAPIError, LLMResponse
from accrue.steps.providers.google import GoogleClient
from accrue.steps.providers.openai import OpenAIClient

httpx2 = pytest.importorskip("httpx2")
pytest.importorskip("openai", minversion="3.0")

GOOD = '{"f": "yes"}'
BAD = '{"f": "ye'
WRONG = "{}"
CUT_OFF = "cut off"
NO_USAGE = "no usage"

_real: dict[str, Any] = {}


def _take_sdks() -> dict[str, Any]:
    names = [n for n in sys.modules if n.split(".")[0] in ("anthropic", "google")]
    return {n: sys.modules.pop(n) for n in names}


@pytest.fixture(autouse=True)
def _real_provider_sdks():
    """Use the real SDKs here, and hide them from the unit tests, which fake them."""
    others = _take_sdks()
    sys.modules.update(_real)
    yield
    _real.update(_take_sdks())
    sys.modules.update(others)


def _http_client(answer: Callable[[Any], Any]) -> Any:
    class Fake(httpx2.AsyncClient):
        async def send(self, request: Any, **kwargs: Any) -> Any:
            await request.aread()
            response = answer(request)
            response.request = request
            return response

    return Fake()


class _Fake:
    """Answers realtime calls from a script, then repeats its last entry.

    An entry is a reply's text, ``CUT_OFF`` (billed, stopped at the token limit),
    ``NO_USAGE`` (unusable, and no usage reported) or an HTTP error status.
    """

    # One billed attempt, on every provider.
    ONE = {"prompt": 40, "completion": 5, "read": 10, "write": 0, "total": 55}
    usage_key = "usage"

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.calls = 0

    def answer(self, request: Any) -> Any:
        entry = self.script[min(self.calls, len(self.script) - 1)]
        self.calls += 1
        if isinstance(entry, int):
            return httpx2.Response(entry, json={"error": {"message": "boom", "code": entry}})
        body = self.body(BAD if entry in (CUT_OFF, NO_USAGE) else entry, entry == CUT_OFF)
        if entry == NO_USAGE:
            body[self.usage_key] = None
        return httpx2.Response(200, json=body)


class FakeOpenAI(_Fake):
    model = "gpt-6-luna"

    def client(self) -> Any:
        http_client = _http_client(self.answer)
        return OpenAIClient(api_key="fake", http_client=http_client)

    def body(self, text: str, cut_off: bool) -> dict[str, Any]:
        return {
            "id": "r",
            "object": "response",
            "created_at": 0,
            "status": "incomplete" if cut_off else "completed",
            "incomplete_details": {"reason": "max_output_tokens"} if cut_off else None,
            "model": self.model,
            "output": [
                {
                    "type": "message",
                    "id": "m",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "usage": {
                "input_tokens": 50,
                "output_tokens": 5,
                "total_tokens": 55,
                "input_tokens_details": {"cached_tokens": 10},
                "output_tokens_details": {"reasoning_tokens": 0},
            },
        }


class FakeGateway(FakeOpenAI):
    """An OpenAI-compatible ``base_url``, which uses Chat Completions."""

    no_choices = False

    def client(self) -> Any:
        return OpenAIClient(
            api_key="fake",
            base_url="https://gateway.invalid/v1",
            http_client=_http_client(self.answer),
        )

    def body(self, text: str, cut_off: bool) -> dict[str, Any]:
        choice = {
            "index": 0,
            "message": {"role": "assistant", "content": text},
            "finish_reason": "length" if cut_off else "stop",
        }
        return {
            "id": "c",
            "object": "chat.completion",
            "created": 0,
            "model": self.model,
            "choices": [] if self.no_choices else [choice],
            "usage": {
                "prompt_tokens": 50,
                "completion_tokens": 5,
                "total_tokens": 55,
                "prompt_tokens_details": {"cached_tokens": 10},
            },
        }


class FakeAnthropic(_Fake):
    model = "claude-haiku-4-5"
    PAUSED = "paused"

    def client(self) -> Any:
        pytest.importorskip("anthropic", minversion="2.0")
        from accrue.steps.providers.anthropic import AnthropicClient

        http_client = _http_client(self.answer)
        return AnthropicClient(api_key="fake", http_client=http_client)

    def body(self, text: str, cut_off: bool) -> dict[str, Any]:
        stop = "max_tokens" if cut_off else "pause_turn" if text == self.PAUSED else "end_turn"
        return {
            "id": "m",
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [{"type": "text", "text": text}],
            "stop_reason": stop,
            "usage": {
                "input_tokens": 40,
                "output_tokens": 5,
                "cache_read_input_tokens": 10,
                "cache_creation_input_tokens": 0,
            },
        }


class FakeGoogle(_Fake):
    model = "gemini-3.1-flash-lite"
    usage_key = "usageMetadata"

    def client(self) -> Any:
        pytest.importorskip("google.genai")
        http_client = _http_client(self.answer)
        return GoogleClient(api_key="fake", http_client=http_client)

    def body(self, text: str, cut_off: bool) -> dict[str, Any]:
        return {
            "candidates": [
                {
                    "content": {"role": "model", "parts": [{"text": text}]},
                    "finishReason": "MAX_TOKENS" if cut_off else "STOP",
                }
            ],
            "usageMetadata": {
                "promptTokenCount": 50,
                "cachedContentTokenCount": 10,
                "candidatesTokenCount": 3,
                "thoughtsTokenCount": 2,
                "totalTokenCount": 55,
            },
        }


PROVIDERS = pytest.mark.parametrize("fake", [FakeOpenAI, FakeGateway, FakeAnthropic, FakeGoogle])


def _config(tmp_path: Any, **kw: Any) -> EnrichmentConfig:
    defaults: dict[str, Any] = {
        "enable_caching": False,
        "max_retries": 1,
        "retry_base_delay": 0.0,
        "enable_progress_bar": False,
        "max_workers": 1,
        "cache_dir": str(tmp_path),
    }
    return EnrichmentConfig(**{**defaults, **kw})


def _step(api: Any, max_retries: int = 1) -> LLMStep:
    return LLMStep(
        "s", fields={"f": "p"}, model=api.model, client=api.client(), max_retries=max_retries
    )


def _tokens(usage: Any) -> dict[str, int]:
    return {
        "prompt": usage.prompt_tokens,
        "completion": usage.completion_tokens,
        "read": usage.cache_read_tokens,
        "write": usage.cache_write_tokens,
        "total": usage.total_tokens,
    }


def _billed(n: int) -> dict[str, int]:
    return {k: n * v for k, v in _Fake.ONE.items()}


def _run(api: Any, tmp_path: Any, *, rows: int = 1, max_retries: int = 1, **kw: Any) -> Any:
    """Run *api* over *rows* rows; return the result and each row event's usage."""
    usages: dict[int, Any] = {}
    hooks = EnrichmentHooks(on_row_complete=lambda e: usages.update({e.row_index: e.usage}))
    data = [{"x": i} for i in range(rows)]
    result = Pipeline([_step(api, max_retries)]).run(
        data, config=_config(tmp_path, **kw), hooks=hooks
    )
    return result, usages


def _ids(value: Any) -> str | None:
    return "+".join(map(str, value)) if isinstance(value, tuple) else None


@PROVIDERS
class TestEveryProvider:
    @pytest.mark.parametrize(
        ("script", "calls", "billed", "ok"),
        [
            ((GOOD,), 1, 1, True),
            ((BAD, GOOD), 2, 2, True),
            ((WRONG, GOOD), 2, 2, True),
            ((BAD, BAD), 2, 2, False),
            # An HTTP error reports no usage, and restarts the parse retries.
            ((500, GOOD), 2, 1, True),
            ((BAD, 500, GOOD), 3, 2, True),
            ((BAD, 500, BAD, BAD), 4, 3, False),
            ((BAD, 500, 500), 3, 1, False),
            ((BAD, 400), 2, 1, False),
            ((500, 500), 2, 0, False),
            # Only what the provider reported is counted.
            ((NO_USAGE, GOOD), 2, 1, True),
            ((NO_USAGE, NO_USAGE), 2, 0, False),
        ],
        ids=_ids,
    )
    @pytest.mark.parametrize("caching", [False, True])
    def test_each_billed_attempt_counts_once(
        self, fake, script, calls, billed, ok, caching, tmp_path
    ):
        api = fake(*script)
        result, usages = _run(api, tmp_path, enable_caching=caching)
        assert api.calls == calls
        assert (result.errors == []) is ok
        assert result.cost.total_tokens == _billed(billed)["total"]
        if not billed:
            assert usages[0] is None
            return
        usage = result.cost.steps["s"]
        assert _tokens(usage) == _tokens(usages[0]) == _billed(billed)
        assert usage.rows_processed == (1 if ok else 0)
        assert usage.model == usages[0].model == api.model

    def test_truncated(self, fake, tmp_path):
        api = fake(CUT_OFF)
        result, usages = _run(api, tmp_path, max_retries=0)
        assert len(result.errors) == api.calls == 1
        assert _tokens(result.cost.steps["s"]) == _tokens(usages[0]) == _billed(1)

    def test_truncated_without_usage(self, fake, tmp_path):
        api = fake(CUT_OFF)
        body = api.body
        api.body = lambda text, cut_off: {**body(text, cut_off), api.usage_key: None}
        result, usages = _run(api, tmp_path, max_retries=0)
        assert len(result.errors) == 1
        assert result.cost.steps == {} and usages[0] is None

    def test_rows_do_not_share_usage(self, fake, tmp_path):
        api = fake(BAD, GOOD, GOOD, BAD, BAD, GOOD)
        result, usages = _run(api, tmp_path, rows=4)
        assert [e.row_index for e in result.errors] == [2]
        assert [_tokens(usages[i]) for i in range(4)] == [_billed(n) for n in (2, 1, 2, 1)]
        assert _tokens(result.cost.steps["s"]) == _billed(6)
        assert result.cost.steps["s"].rows_processed == 3

    def test_concurrent_rows(self, fake, tmp_path):
        api = fake(BAD)
        result, usages = _run(api, tmp_path, rows=8, max_workers=8)
        assert api.calls == 16
        assert [_tokens(u) for u in usages.values()] == [_billed(2)] * 8
        assert _tokens(result.cost.steps["s"]) == _billed(16)

    def test_cached_rows_report_no_spend(self, fake, tmp_path):
        _run(fake(BAD, GOOD), tmp_path, enable_caching=True)
        api = fake(GOOD)
        result, usages = _run(api, tmp_path, enable_caching=True)
        assert api.calls == result.cost.total_tokens == 0
        assert usages[0] is None
        assert result.cost.steps["s"].cache_hits == 1

    def test_failed_cache_write_is_still_billed(self, fake, tmp_path, monkeypatch):
        from accrue.core.cache import CacheManager

        def fail(*args: Any) -> None:
            raise OSError("disk full")

        monkeypatch.setattr(CacheManager, "set", fail)
        result, usages = _run(fake(BAD, GOOD), tmp_path, enable_caching=True)
        assert len(result.errors) == 1
        assert _tokens(result.cost.steps["s"]) == _tokens(usages[0]) == _billed(2)

    def test_raise_mode_puts_usage_on_the_row_event(self, fake, tmp_path):
        seen: list[Any] = []
        hooks = EnrichmentHooks(on_row_complete=lambda e: seen.append(e.usage))
        with pytest.raises(Exception, match="parse attempts"):
            Pipeline([_step(fake(BAD))]).run(
                [{"x": 0}], config=_config(tmp_path, on_error="raise"), hooks=hooks
            )
        assert [_tokens(u) for u in seen] == [_billed(2)]

    def test_retry_failed_reports_its_own_spend(self, fake, tmp_path):
        config = _config(tmp_path, enable_checkpointing=True, checkpoint_dir=str(tmp_path / "ckpt"))
        data = [{"x": 0}, {"x": 1}]
        first = Pipeline([_step(fake(GOOD, BAD, BAD))])
        result = first.run(data, config=config)
        assert _tokens(result.cost.steps["s"]) == _billed(3)
        retried = Pipeline([_step(fake(BAD, GOOD))]).retry_failed(data, config=config)
        assert retried.errors == []
        assert _tokens(retried.cost.steps["s"]) == _billed(2)

    @pytest.mark.parametrize("caching", [False, True])
    def test_plan_divides_by_billed_rows(self, fake, caching, tmp_path):
        data = [{"x": i} for i in range(20)]
        config = _config(tmp_path, enable_caching=caching)
        plan = Pipeline([_step(fake(GOOD, BAD, BAD))]).plan(data, sample_size=2, config=config)
        assert _tokens(plan.sample_cost.steps["s"]) == _billed(3)
        assert _tokens(plan.estimated_cost.steps["s"]) == _billed(30)
        assert plan.unestimated_steps == []

    def test_plan_has_no_estimate_when_every_sample_row_fails(self, fake, tmp_path):
        data = [{"x": i} for i in range(20)]
        plan = Pipeline([_step(fake(BAD))]).plan(data, sample_size=1, config=_config(tmp_path))
        assert plan.unestimated_steps == ["s"]
        assert plan.estimated_cost.total_tokens == 0
        assert _tokens(plan.sample_cost.steps["s"]) == _billed(2)

    def test_run_log(self, fake, tmp_path):
        log = tmp_path / "run.jsonl"
        step = _step(fake(CUT_OFF), max_retries=0)
        Pipeline([step]).run([{"x": 0}], config=_config(tmp_path), run_log=str(log))
        records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        by_type = {r["type"]: r for r in records}
        want = {"in": 40, "out": 5, "cache_read_tokens": 10, "cache_write_tokens": 0, "cost": None}
        assert by_type["row_complete"]["status"] == "error"
        assert by_type["row_complete"]["usage"] == want
        assert by_type["step_end"]["usage"] == want
        # Attempt records have no usage field in contract v1.
        assert "usage" not in by_type["row_attempt"]


def test_gateway_reply_without_choices(tmp_path):
    api = FakeGateway(GOOD)
    api.no_choices = True
    result, usages = _run(api, tmp_path)
    assert len(result.errors) == 1
    assert _tokens(result.cost.steps["s"]) == _tokens(usages[0]) == _billed(1)


@pytest.mark.parametrize(
    ("script", "billed", "ok"),
    [
        (("paused", GOOD), 2, True),
        (("paused", "paused", BAD, GOOD), 4, True),
        (("paused", CUT_OFF), 2, False),
        # A continuation fails: what came before it was billed, and is sent again.
        (("paused", 500, GOOD), 2, True),
        (("paused", "paused", 400), 2, False),
        # Still paused after the first request and five continuations.
        (("paused",), 6, False),
    ],
    ids=_ids,
)
def test_anthropic_pause_turn(script, billed, ok, tmp_path):
    result, usages = _run(FakeAnthropic(*script), tmp_path)
    assert (result.errors == []) is ok
    assert _tokens(result.cost.steps["s"]) == _tokens(usages[0]) == _billed(billed)


def _usage(n: int) -> UsageInfo:
    return UsageInfo(prompt_tokens=n, completion_tokens=n, total_tokens=2 * n, model="m")


class ScriptedClient:
    """A custom client: returns or raises each entry in turn."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)

    async def complete(self, **kwargs: Any) -> LLMResponse:
        entry = self.script.pop(0)
        if isinstance(entry, Exception):
            raise entry
        return entry


def _scripted(*script: Any, **kw: Any) -> LLMStep:
    return LLMStep("s", fields={"f": "p"}, client=ScriptedClient(*script), **kw)


class TestCustomCode:
    def _cost(self, step: Any, tmp_path: Any, rows: int = 1) -> Any:
        return Pipeline([step]).run([{"x": i} for i in range(rows)], config=_config(tmp_path))

    def test_two_attempts_of_fifteen_tokens(self, tmp_path):
        usage = UsageInfo(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        step = _scripted(LLMResponse("nope", usage), LLMResponse(GOOD, usage))
        assert self._cost(step, tmp_path).cost.total_tokens == 30

    def test_error_that_is_not_a_parse_error(self, tmp_path):
        """A list where an object was expected raises AttributeError, unretried."""
        step = _scripted(LLMResponse("[]", _usage(1)), structured_outputs=False)
        result = self._cost(step, tmp_path)
        assert len(result.errors) == 1
        assert result.cost.total_tokens == 2

    def test_one_error_instance_raised_for_every_row(self, tmp_path):
        error = LLMAPIError("boom", retryable=False)
        step = _scripted(LLMResponse("nope", _usage(1)), error, error)
        result = self._cost(step, tmp_path, rows=2)
        assert len(result.errors) == 2
        assert result.cost.total_tokens == 2

    def test_one_response_object_returned_for_every_attempt(self, tmp_path):
        """Summing must not change the client's own usage object."""
        response = LLMResponse("nope", _usage(1))
        result = self._cost(_scripted(*[response] * 4, max_retries=1), tmp_path, rows=2)
        assert result.cost.total_tokens == 8
        assert response.usage == _usage(1)

    @pytest.mark.parametrize("fails", [True, False])
    def test_function_step_that_calls_an_llm_step(self, fails, tmp_path):
        """A FunctionStep reports no usage, whether or not the row ends in an error."""
        inner = _scripted(LLMResponse(GOOD, _usage(1)))

        async def fn(ctx: StepContext) -> dict[str, Any]:
            result = await inner.run(ctx)
            if fails:
                raise ValueError("later")
            return result.values

        result = self._cost(FunctionStep("s", fn=fn, fields=["f"]), tmp_path)
        assert len(result.errors) == fails
        assert result.cost.total_tokens == 0

    def test_custom_step_that_fails_after_calling_an_llm_step(self, tmp_path):
        inner = _scripted(LLMResponse(GOOD, _usage(1)))

        class Wrapper:
            name, fields, depends_on = "s", ["f"], []

            async def run(self, ctx: StepContext) -> StepResult:
                await inner.run(ctx)
                raise ValueError("later")

        result = self._cost(Wrapper(), tmp_path)
        assert len(result.errors) == 1
        assert result.cost.total_tokens == 2

    @pytest.mark.parametrize("share", ["sequential", "concurrent"])
    def test_one_adapter_error_shared_by_rows_counts_once(self, share, tmp_path):
        """A circuit breaker, or request de-duplication, around a built-in adapter."""
        api = FakeOpenAI(CUT_OFF)
        adapter = api.client()
        tasks: list[Any] = []

        class Shared:
            async def complete(self, **kwargs: Any) -> LLMResponse:
                if not tasks:
                    tasks.append(asyncio.ensure_future(adapter.complete(**kwargs)))
                return await tasks[0]

        step = LLMStep("s", fields={"f": "p"}, model=api.model, client=Shared())
        config = _config(tmp_path, max_workers=1 if share == "sequential" else 5)
        result = Pipeline([step]).run([{"x": i} for i in range(5)], config=config)
        assert len(result.errors) == 5 and api.calls == 1
        assert result.cost.total_tokens == 55

    @pytest.mark.parametrize("script", [("nope", GOOD), ("nope", "nope"), (GOOD,)])
    def test_usage_that_is_not_usage_info(self, script, tmp_path):
        class Odd:
            prompt_tokens, completion_tokens, total_tokens = 2.0, 3.0, 5.0
            cache_read_tokens = cache_write_tokens = 0
            model = "m"

        step = _scripted(*[LLMResponse(t, Odd()) for t in script], max_retries=1)
        assert self._cost(step, tmp_path).cost.steps["s"].total_tokens == 5 * len(script)

    def test_llm_step_run_by_a_hook_is_not_the_rows(self, tmp_path):
        other = _scripted(*[LLMResponse(GOOD, _usage(100))] * 2)

        async def hook(event: Any) -> None:
            await other.run(StepContext(row={}, fields={}, prior_results={}))

        step = _scripted(*[LLMResponse("nope", _usage(1))] * 2, max_retries=1)
        result = Pipeline([step]).run(
            [{"x": 0}], config=_config(tmp_path), hooks=EnrichmentHooks(on_row_attempt=hook)
        )
        assert other._client.script == []
        assert result.cost.total_tokens == 4

    def test_client_that_runs_an_llm_step_is_counted_once(self, tmp_path):
        inner = _scripted(*[LLMResponse(GOOD, _usage(1))] * 2)

        class Client:
            async def complete(self, **kwargs: Any) -> LLMResponse:
                result = await inner.run(StepContext(row={}, fields={}, prior_results={}))
                return LLMResponse("nope", result.usage)

        step = LLMStep("s", fields={"f": "p"}, client=Client(), max_retries=1)
        assert self._cost(step, tmp_path).cost.total_tokens == 4

    def test_another_librarys_usage_attribute_is_left_alone(self, tmp_path):
        error = ValueError("boom")
        error._usage = {"theirs": 1}  # type: ignore[attr-defined]
        result = self._cost(_scripted(error), tmp_path)
        assert result.cost.steps == {}
        assert error._usage == {"theirs": 1}  # type: ignore[attr-defined]

    def test_two_llm_calls_before_a_custom_step_fails(self, tmp_path):
        inner = _scripted(*[LLMResponse(GOOD, _usage(1))] * 2)

        class Wrapper:
            name, fields, depends_on = "s", ["f"], []

            async def run(self, ctx: StepContext) -> StepResult:
                await inner.run(ctx)
                await inner.run(ctx)
                raise ValueError("later")

        assert self._cost(Wrapper(), tmp_path).cost.total_tokens == 4

    def test_paused_turn_that_a_step_times_out(self, tmp_path):
        api = FakeAnthropic("paused")
        client = api.client()
        inner = LLMStep("i", fields={"f": "p"}, model=api.model, client=client)
        real = client._get_client().messages.create

        async def create(**kwargs: Any) -> Any:
            if api.calls == 2:
                await asyncio.Event().wait()
            return await real(**kwargs)

        client._get_client().messages.create = create

        class Wrapper:
            name, fields, depends_on = "s", ["f"], []

            async def run(self, ctx: StepContext) -> StepResult:
                task = asyncio.ensure_future(inner.run(ctx))
                while api.calls < 2:
                    await asyncio.sleep(0.01)
                return await asyncio.wait_for(task, 0.2)

        result = self._cost(Wrapper(), tmp_path)
        assert len(result.errors) == 1
        assert _tokens(result.cost.steps["s"]) == _billed(2)

    def test_custom_step_usage_is_taken_as_it_is(self, tmp_path):
        inner = _scripted(LLMResponse("nope", _usage(1)), LLMResponse(GOOD, _usage(1)))

        class Wrapper:
            name, fields, depends_on = "s", ["f"], []

            async def run(self, ctx: StepContext) -> StepResult:
                return await inner.run(ctx)

        assert self._cost(Wrapper(), tmp_path).cost.total_tokens == 4

    def test_failing_step_without_usage(self, tmp_path):
        def fn(ctx: StepContext) -> dict[str, Any]:
            raise ValueError("no")

        result = self._cost(FunctionStep("s", fn=fn, fields=["f"]), tmp_path)
        assert len(result.errors) == 1
        assert result.cost.steps == {}

    def test_direct_run_sums_the_attempts(self):
        step = _scripted(LLMResponse("nope", _usage(1)), LLMResponse(GOOD, _usage(10)))
        result = asyncio.run(step.run(StepContext(row={}, fields={}, prior_results={})))
        assert result.usage == _usage(11)


class BatchClient(ScriptedClient):
    """Row 0's batch answer is unusable; its realtime calls come from the script."""

    async def submit_batch(self, requests: Any, metadata: Any = None) -> str:
        return "b"

    async def poll_batch(self, batch_id: str, **kwargs: Any) -> BatchResult:
        answers = {"row-0": ("nope", 1), "row-1": (GOOD, 10)}
        return BatchResult({k: LLMResponse(t, _usage(n)) for k, (t, n) in answers.items()})

    async def cancel_batch(self, batch_id: str) -> None: ...


@pytest.mark.parametrize("caching", [False, True])
@pytest.mark.parametrize("last", [GOOD, "nope"], ids=["recovers", "fails"])
def test_batch_row_that_falls_back(last, caching, tmp_path):
    """The batch attempt and every realtime attempt, once each (#246)."""
    client = BatchClient(LLMResponse("nope", _usage(100)), LLMResponse(last, _usage(1000)))
    step = LLMStep("s", fields={"f": "p"}, client=client, batch=True, max_retries=1)
    config = _config(tmp_path, enable_caching=caching)
    result = Pipeline([step]).run([{"x": 0}, {"x": 1}], config=config)
    usage = result.cost.steps["s"]
    assert usage.prompt_tokens == 1111
    assert usage.rows_processed == (2 if last == GOOD else 1)
    assert usage._billed_failed_rows == (0 if last == GOOD else 1)


def test_batch_fallback_whose_cache_write_fails(tmp_path, monkeypatch):
    from accrue.core.cache import CacheManager

    def fail(*args: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(CacheManager, "set", fail)
    # Both rows' batch answers fail (row 1 only to be stored), then so do both fallbacks.
    script = [LLMResponse("nope", _usage(100)), *[LLMResponse(GOOD, _usage(1000))] * 2]
    step = LLMStep("s", fields={"f": "p"}, client=BatchClient(*script), batch=True, max_retries=1)
    config = _config(tmp_path, enable_caching=True)
    result = Pipeline([step]).run([{"x": 0}, {"x": 1}], config=config)
    assert len(result.errors) == 2
    usage = result.cost.steps["s"]
    assert usage.prompt_tokens == 2111
    assert usage.rows_processed == 0
    assert usage._billed_failed_rows == 2


def test_batch_row_with_no_response_whose_fallback_is_not_cached(tmp_path, monkeypatch):
    from accrue.core.cache import CacheManager

    class NoResponse(BatchClient):
        async def poll_batch(self, batch_id: str, **kwargs: Any) -> BatchResult:
            return BatchResult({}, failed_ids=["row-0"], errors={"row-0": "boom"})

    def fail(*args: Any) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(CacheManager, "set", fail)
    client = NoResponse(LLMResponse(GOOD, _usage(100)))
    step = LLMStep("s", fields={"f": "p"}, client=client, batch=True, max_retries=0)
    result = Pipeline([step]).run([{"x": 0}], config=_config(tmp_path, enable_caching=True))
    usage = result.cost.steps["s"]
    assert usage.prompt_tokens == 100
    assert usage._billed_failed_rows == 1


@pytest.mark.parametrize("usage", [_usage(100), None])
def test_batch_row_with_no_response_whose_fallback_fails(usage, tmp_path):
    """Only a row that was billed counts in plan()'s rows."""

    class NoResponse(BatchClient):
        async def poll_batch(self, batch_id: str, **kwargs: Any) -> BatchResult:
            answers = {"row-1": LLMResponse(GOOD, _usage(10))}
            return BatchResult(answers, failed_ids=["row-0"], errors={"row-0": "boom"})

    client = NoResponse(LLMResponse("nope", usage))
    step = LLMStep("s", fields={"f": "p"}, client=client, batch=True, max_retries=0)
    result = Pipeline([step]).run([{"x": 0}, {"x": 1}], config=_config(tmp_path))
    assert len(result.errors) == 1
    step_usage = result.cost.steps["s"]
    assert step_usage.prompt_tokens == (110 if usage else 10)
    assert step_usage._billed_failed_rows == (1 if usage else 0)
