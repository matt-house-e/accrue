"""A batch row that falls back to realtime: what it costs, and what it sends.

The real provider SDKs build the requests; a fake HTTP client answers them in memory.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Callable
from typing import Any

import pytest

from accrue import EnrichmentConfig, LLMStep, Pipeline, merge_runs
from accrue.steps.providers.base import BatchRequest, LLMAPIError
from accrue.steps.providers.openai import OpenAIClient, _to_chat_kwargs, _to_responses_kwargs

httpx2 = pytest.importorskip("httpx2")
pytest.importorskip("openai", minversion="3.0")

GOOD = '{"f": "yes"}'
CUT_OFF = '{"f": "ye'
ROWS = [{"x": 0}, {"x": 1}]


_real_anthropic: dict[str, Any] = {}


def _take_anthropic_modules() -> dict[str, Any]:
    names = [n for n in sys.modules if n.split(".")[0] == "anthropic"]
    return {n: sys.modules.pop(n) for n in names}


@pytest.fixture(autouse=True)
def _real_anthropic_sdk():
    """Use the real SDK here, as tests/replay does.

    Some unit tests leave a fake ``anthropic`` in ``sys.modules``, and must not
    find the real one there.
    """
    others = _take_anthropic_modules()
    sys.modules.update(_real_anthropic)
    yield
    _real_anthropic.update(_take_anthropic_modules())
    sys.modules.update(others)


class _FakeHTTPClient(httpx2.AsyncClient):
    """Hands each request to *answer*. Overriding ``send`` means it has no way out."""

    def __init__(self, answer: Callable[[Any], Any]) -> None:
        super().__init__()
        self._answer = answer

    async def send(self, request: Any, **kwargs: Any) -> Any:
        await request.aread()
        response = self._answer(request)
        response.request = request
        return response


class _FakeAPI:
    """Answers one provider's batch and realtime endpoints, recording what was sent."""

    def __init__(self, batch: list[Any], realtime: str = GOOD) -> None:
        self.batch = batch
        self.realtime = realtime
        self.batch_bodies: list[dict[str, Any]] = []
        self.realtime_bodies: list[dict[str, Any]] = []

    def http_client(self) -> Any:
        return _FakeHTTPClient(self.answer)


class FakeOpenAI(_FakeAPI):
    # 100 input of which 30 cache reads and 20 cache writes, 7 output, per batch attempt.
    BATCH = {"prompt": 50, "completion": 7, "read": 30, "write": 20, "total": 107}
    REALTIME = {"prompt": 40, "completion": 5, "read": 10, "write": 0, "total": 55}
    model = "gpt-6-luna"

    def client(self) -> Any:
        return OpenAIClient(api_key="fake", http_client=self.http_client())

    def answer(self, request: Any) -> Any:
        path = request.url.path
        ok = lambda body: httpx2.Response(200, json=body)  # noqa: E731
        if path.endswith("/responses"):
            self.realtime_bodies.append(json.loads(request.content))
            return ok(
                {
                    "id": "r",
                    "object": "response",
                    "created_at": 0,
                    "status": "completed",
                    "model": self.model,
                    "output": [
                        {
                            "type": "message",
                            "id": "m",
                            "role": "assistant",
                            "status": "completed",
                            "content": [
                                {"type": "output_text", "text": self.realtime, "annotations": []}
                            ],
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
            )
        if path.endswith("/content"):
            return httpx2.Response(200, text="\n".join(self._lines()))
        if path.endswith("/files"):
            for line in request.content.decode("utf-8").splitlines():
                if line.startswith('{"custom_id"'):
                    self.batch_bodies.append(json.loads(line)["body"])
            return ok({"id": "file-1", "object": "file"})
        status = "completed" if request.method == "GET" else "validating"
        return ok({"id": "b", "object": "batch", "status": status, "output_file_id": "out"})

    def _lines(self) -> list[str]:
        lines = []
        for i, content in enumerate(self.batch):
            if content is Exception:
                response = {"status_code": 500, "body": {"error": {"message": "boom"}}}
            else:
                usage = {
                    "prompt_tokens": 100,
                    "completion_tokens": 7,
                    "total_tokens": 107,
                    "prompt_tokens_details": {"cached_tokens": 30, "cache_write_tokens": 20},
                }
                choices = [{"message": {"content": content}, "finish_reason": "length"}]
                body = {"model": self.model, "choices": choices, "usage": usage}
                response = {"status_code": 200, "body": body}
            lines.append(json.dumps({"custom_id": f"row-{i}", "response": response}))
        return lines


class FakeAnthropic(_FakeAPI):
    BATCH = {"prompt": 50, "completion": 7, "read": 30, "write": 20, "total": 107}
    REALTIME = {"prompt": 40, "completion": 5, "read": 10, "write": 0, "total": 55}
    model = "claude-haiku-4-5"

    def client(self) -> Any:
        pytest.importorskip("anthropic", minversion="2.0")
        from accrue.steps.providers.anthropic import AnthropicClient

        return AnthropicClient(api_key="fake", http_client=self.http_client())

    def _message(self, text: str, usage: dict[str, int]) -> dict[str, Any]:
        return {
            "id": "m",
            "type": "message",
            "role": "assistant",
            "model": self.model,
            "content": [{"type": "text", "text": text}],
            "stop_reason": "end_turn",
            "usage": {
                "input_tokens": usage["prompt"],
                "output_tokens": usage["completion"],
                "cache_read_input_tokens": usage["read"],
                "cache_creation_input_tokens": usage["write"],
            },
        }

    def answer(self, request: Any) -> Any:
        path = request.url.path
        if path.endswith("/messages"):
            self.realtime_bodies.append(json.loads(request.content))
            return httpx2.Response(200, json=self._message(self.realtime, self.REALTIME))
        if path.endswith("/results"):
            lines = []
            for i, content in enumerate(self.batch):
                if content is Exception:
                    error = {"type": "api_error", "message": "boom"}
                    result = {"type": "errored", "error": {"type": "error", "error": error}}
                else:
                    message = self._message(content, self.BATCH)
                    result = {"type": "succeeded", "message": message}
                lines.append(json.dumps({"custom_id": f"row-{i}", "result": result}))
            return httpx2.Response(200, text="\n".join(lines) + "\n")
        if request.method == "POST":
            for r in json.loads(request.content)["requests"]:
                self.batch_bodies.append(r["params"])
        body = {
            "id": "b",
            "type": "message_batch",
            "processing_status": "ended",
            "results_url": "https://api.anthropic.com/v1/messages/batches/b/results",
        }
        return httpx2.Response(200, json=body)


PROVIDERS = pytest.mark.parametrize("provider", [FakeOpenAI, FakeAnthropic])


def _config(tmp_path, **kw) -> EnrichmentConfig:
    kw.setdefault("enable_caching", False)
    return EnrichmentConfig(cache_dir=str(tmp_path), enable_progress_bar=False, **kw)


def _run(api: Any, tmp_path, *, config: EnrichmentConfig | None = None, **run_kw) -> Any:
    step = LLMStep(
        "s", fields={"f": "p"}, model=api.model, client=api.client(), batch=True, max_retries=0
    )
    return Pipeline([step]).run(ROWS, config=config or _config(tmp_path), **run_kw)


def _tokens(usage: Any) -> dict[str, int]:
    return {
        "prompt": usage.prompt_tokens,
        "completion": usage.completion_tokens,
        "read": usage.cache_read_tokens,
        "write": usage.cache_write_tokens,
        "total": usage.total_tokens,
    }


def _expected(api: Any, *, batch: int, realtime: int) -> dict[str, int]:
    return {k: batch * api.BATCH[k] + realtime * api.REALTIME[k] for k in api.BATCH}


@PROVIDERS
class TestCost:
    # (row 0's batch answer, batch attempts billed)
    @pytest.mark.parametrize(
        ("answer", "billed"),
        [(CUT_OFF, 2), ("", 2), ("[]", 2), (Exception, 1)],
        ids=["truncated", "empty", "wrong shape", "failed request"],
    )
    @pytest.mark.parametrize("caching", [False, True])
    def test_each_billed_attempt_counts_once(self, provider, answer, billed, caching, tmp_path):
        api = provider([answer, GOOD])
        config = _config(tmp_path, enable_caching=caching)
        result = _run(api, tmp_path, config=config)

        assert [row["f"] for row in result.data] == ["yes", "yes"]
        usage = result.cost.steps["s"]
        assert _tokens(usage) == _expected(api, batch=billed, realtime=1)
        # Two rows, however many attempts they took.
        assert usage.rows_processed == 2
        assert usage.execution_mode == "batch"

    def test_no_fallback_is_unchanged(self, provider, tmp_path):
        api = provider([GOOD, GOOD])
        result = _run(api, tmp_path)
        assert _tokens(result.cost.steps["s"]) == _expected(api, batch=2, realtime=0)

    def test_batch_attempt_counts_when_the_fallback_fails_too(self, provider, tmp_path):
        api = provider([CUT_OFF, CUT_OFF], realtime=CUT_OFF)
        result = _run(api, tmp_path)
        assert len(result.errors) == 2
        usage = result.cost.steps["s"]
        assert _tokens(usage) == _expected(api, batch=2, realtime=0)
        assert usage.rows_processed == 0

    def test_failed_cache_write_counts_both_attempts(self, provider, tmp_path, monkeypatch):
        """The batch answer parsed, the cache write raised, and the row was re-sent."""
        from accrue.core.cache import CacheManager

        writes = []
        real = CacheManager.set

        def flaky(self, *args):
            writes.append(args)
            if len(writes) == 1:
                raise OSError("disk full")
            return real(self, *args)

        monkeypatch.setattr(CacheManager, "set", flaky)
        api = provider([GOOD, GOOD])
        result = _run(api, tmp_path, config=_config(tmp_path, enable_caching=True))
        usage = result.cost.steps["s"]
        assert _tokens(usage) == _expected(api, batch=2, realtime=1)
        assert usage.rows_processed == 2

    @pytest.mark.parametrize("realtime", [GOOD, CUT_OFF], ids=["recovers", "fails"])
    @pytest.mark.parametrize("caching", [False, True])
    def test_plan_divides_by_the_rows_that_were_billed(self, provider, realtime, caching, tmp_path):
        api = provider([CUT_OFF, GOOD], realtime=realtime)
        step = LLMStep(
            "s", fields={"f": "p"}, model=api.model, client=api.client(), batch=True, max_retries=0
        )
        config = _config(tmp_path, enable_caching=caching)
        plan = Pipeline([step]).plan(ROWS * 50, sample_size=2, config=config)
        sample, full = plan.sample_cost.steps["s"], plan.estimated_cost.steps["s"]
        assert _tokens(full) == {k: 50 * v for k, v in _tokens(sample).items()}

    def test_plan_with_a_cached_row_and_a_billed_failure(self, provider, tmp_path):
        config = _config(tmp_path, enable_caching=True)
        api = provider([GOOD], realtime=CUT_OFF)

        def plan(rows, total):
            step = LLMStep(
                "s",
                fields={"f": "p"},
                model=api.model,
                client=api.client(),
                batch=True,
                max_retries=0,
            )
            return Pipeline([step]).plan(rows * total, sample_size=len(rows), config=config)

        plan(ROWS[:1], 1)
        api.batch = [GOOD, CUT_OFF]  # row-0 is cached, so not sent
        est = plan(ROWS, 5).estimated_cost.steps["s"]
        # Only the failed row spent anything, so it alone sets the cost per row.
        assert _tokens(est) == {k: 10 * v for k, v in api.BATCH.items()}

    def test_plan_has_no_estimate_when_every_sample_row_fails(self, provider, tmp_path):
        api = provider([CUT_OFF, CUT_OFF], realtime=CUT_OFF)
        step = LLMStep(
            "s", fields={"f": "p"}, model=api.model, client=api.client(), batch=True, max_retries=0
        )
        plan = Pipeline([step]).plan(ROWS * 50, sample_size=2, config=_config(tmp_path))
        assert plan.unestimated_steps == ["s"]
        assert plan.estimated_cost.total_tokens == 0
        assert _tokens(plan.sample_cost.steps["s"]) == _expected(api, batch=2, realtime=0)

    def test_run_log_and_merge_runs(self, provider, tmp_path):
        api = provider([CUT_OFF, GOOD])
        log = tmp_path / "run.jsonl"
        result = _run(api, tmp_path, run_log=str(log))
        want = _expected(api, batch=2, realtime=1)
        records = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]

        step = next(r for r in records if r["type"] == "step_end")["usage"]
        end = next(r for r in records if r["type"] == "pipeline_end")["cost"]
        for got in (step, end):
            assert got["in"] == want["prompt"]
            assert got["out"] == want["completion"]
            assert got["cache_read_tokens"] == want["read"]
            assert got["cache_write_tokens"] == want["write"]

        merged = merge_runs([result, _run(provider([CUT_OFF, GOOD]), tmp_path)])
        assert _tokens(merged.cost.steps["s"]) == {k: 2 * v for k, v in want.items()}


class TestOpenAISpellings:
    @staticmethod
    def _sent(provider_kwargs: dict[str, Any], model: str = "gpt-6-luna") -> tuple[dict, dict]:
        api = FakeOpenAI([Exception, Exception])
        step = LLMStep(
            "s",
            fields={"f": "p"},
            model=model,
            client=api.client(),
            batch=True,
            provider_kwargs=provider_kwargs,
            cache=False,
        )
        result = Pipeline([step]).run(ROWS[:1], config=EnrichmentConfig(enable_progress_bar=False))
        assert result.errors == []
        return api.batch_bodies[0], api.realtime_bodies[0]

    @pytest.mark.parametrize("kw", [{"reasoning_effort": "low"}, {"reasoning": {"effort": "low"}}])
    def test_effort(self, kw):
        batch, realtime = self._sent(kw)
        assert batch["reasoning_effort"] == "low" and "reasoning" not in batch
        assert realtime["reasoning"] == {"effort": "low"} and "reasoning_effort" not in realtime

    @pytest.mark.parametrize("kw", [{"verbosity": "low"}, {"text": {"verbosity": "low"}}])
    def test_verbosity_keeps_the_schema(self, kw):
        batch, realtime = self._sent(kw)
        assert batch["verbosity"] == "low" and "text" not in batch
        assert batch["response_format"]["type"] == "json_schema"
        assert realtime["text"]["verbosity"] == "low"
        assert realtime["text"]["format"]["type"] == "json_schema"

    @pytest.mark.parametrize("name", ["max_tokens", "max_completion_tokens", "max_output_tokens"])
    @pytest.mark.parametrize(
        ("model", "native"), [("gpt-6-luna", "max_completion_tokens"), ("gpt-4.1", "max_tokens")]
    )
    def test_token_limit(self, name, model, native):
        batch, realtime = self._sent({name: 77}, model)
        # gpt-4.1 takes either, so an explicit max_completion_tokens is kept.
        native = "max_completion_tokens" if name == "max_completion_tokens" else native
        limits = {k: v for k, v in batch.items() if k.startswith("max_")}
        assert limits == {native: 77}
        assert realtime["max_output_tokens"] == 77
        assert "max_tokens" not in realtime and "max_completion_tokens" not in realtime

    def test_output_format_keeps_every_key(self):
        schema = {"type": "object", "properties": {"f": {"type": "string"}}}
        chat = {
            "type": "json_schema",
            "json_schema": {"name": "n", "description": "d", "strict": False, "schema": schema},
        }
        responses = {
            "type": "json_schema",
            "name": "n",
            "description": "d",
            "strict": False,
            "schema": schema,
        }
        for kw in ({"response_format": chat}, {"text": {"format": responses}}):
            batch, realtime = self._sent(kw)
            assert batch["response_format"] == chat and "text" not in batch
            assert realtime["text"]["format"] == responses

    def test_other_settings_pass_through_and_nothing_is_dropped(self):
        kw = {"reasoning": {"effort": "low", "summary": "auto"}, "store": False, "seed": 1}
        assert _to_chat_kwargs(kw, "gpt-6-luna") == {
            "reasoning_effort": "low",
            "reasoning": {"summary": "auto"},
            "store": False,
            "seed": 1,
        }
        kw = {"reasoning_effort": "low", "reasoning": {"summary": "auto"}, "store": False}
        assert _to_responses_kwargs(kw) == {
            "reasoning": {"summary": "auto", "effort": "low"},
            "store": False,
        }

    @pytest.mark.parametrize("empty", [None, {}])
    def test_empty_parents_are_left_out_of_batch(self, empty):
        kw = {"reasoning": empty, "text": empty, "reasoning_effort": "low"}
        assert _to_chat_kwargs(kw, "gpt-6-luna") == {"reasoning_effort": "low"}

    def test_provider_kwargs_are_not_mutated(self):
        kw = {"reasoning": {"effort": "low"}, "text": {"verbosity": "low"}, "max_tokens": 5}
        before = json.dumps(kw)
        _to_chat_kwargs(kw, "gpt-6-luna")
        _to_responses_kwargs({**kw, "reasoning": {}, "reasoning_effort": "low"})
        assert json.dumps(kw) == before

    def test_equal_values_in_both_spellings(self):
        kw = {"reasoning_effort": "low", "reasoning": {"effort": "low"}}
        batch, realtime = self._sent(kw)
        assert batch["reasoning_effort"] == "low" and "reasoning" not in batch
        assert realtime["reasoning"] == {"effort": "low"}

    @pytest.mark.parametrize(
        "kw",
        [
            {"reasoning_effort": "low", "reasoning": {"effort": "high"}},
            {"verbosity": "low", "text": {"verbosity": "high"}},
            {"max_output_tokens": 1, "max_completion_tokens": 2},
            {"max_tokens": 1, "max_completion_tokens": 2},
            {"response_format": {"type": "json_object"}, "text": {"format": {"type": "text"}}},
        ],
    )
    @pytest.mark.asyncio
    async def test_conflicting_values_are_refused_before_sending(self, kw):
        api = FakeOpenAI([])
        client = api.client()
        messages = [{"role": "user", "content": "hi"}]
        with pytest.raises(LLMAPIError, match="different values") as info:
            await client.complete(messages, api.model, 0.2, 10, provider_kwargs=kw)
        assert info.value.retryable is False
        request = BatchRequest("row-0", messages, api.model, 0.2, 10, provider_kwargs=kw)
        with pytest.raises(LLMAPIError, match="different values"):
            await client.submit_batch([request])
        assert api.batch_bodies == api.realtime_bodies == []

    def test_cache_key_is_unchanged(self):
        """The key hashes provider_kwargs as given, so the spelling still matters to it."""
        from accrue.core.cache import _compute_step_cache_key

        def key(kw):
            step = LLMStep("s", fields={"f": "p"}, system_prompt="P", provider_kwargs=kw)
            return _compute_step_cache_key(step, {"a": 1}, {}, {"f": {"prompt": "p"}})

        # Computed before spellings were converted.
        assert (
            key({"reasoning_effort": "low"})
            == "0772044a5a4dfea988b35bcb1b4bc63ffc938afb2fc0af26bcde297e710bc716"
        )
        assert (
            key({"reasoning": {"effort": "low"}})
            == "2444cbad6af564a49c3b04eea69bf2e8baf7b69f199468154f397f0cab260f5a"
        )


class TestAnthropicBodyFields:
    """Batch takes any body field; the SDK's create() refuses some as arguments."""

    @staticmethod
    def _sent(provider_kwargs: dict[str, Any]) -> tuple[dict, dict]:
        api = FakeAnthropic([Exception, Exception])
        step = LLMStep(
            "s",
            fields={"f": "p"},
            model=api.model,
            client=api.client(),
            batch=True,
            provider_kwargs=provider_kwargs,
            cache=False,
        )
        result = Pipeline([step]).run(ROWS[:1], config=EnrichmentConfig(enable_progress_bar=False))
        assert result.errors == []
        return api.batch_bodies[0], api.realtime_bodies[0]

    @pytest.mark.parametrize("kw", [{"top_p": 0.5}, {"top_k": 3}, {"future_field": {"a": 1}}])
    def test_same_body_field_on_both_routes(self, kw):
        batch, realtime = self._sent(kw)
        ((name, value),) = kw.items()
        assert batch[name] == realtime[name] == value

    def test_named_fields_and_extra_body_still_work(self):
        kw = {"thinking": {"type": "adaptive"}, "top_p": 0.5, "extra_body": {"x": 1}}
        batch, realtime = self._sent(kw)
        for body in (batch, realtime):
            assert body["thinking"] == {"type": "adaptive"}
            assert (body["top_p"], body["x"]) == (0.5, 1)
            assert "extra_body" not in body

    @pytest.mark.asyncio
    async def test_conflicting_values_are_refused_before_sending(self):
        api = FakeAnthropic([])
        client = api.client()
        kw = {"top_p": 0.5, "extra_body": {"top_p": 0.9}}
        messages = [{"role": "user", "content": "hi"}]
        with pytest.raises(LLMAPIError, match="different values"):
            await client.complete(messages, api.model, 0.2, 10, provider_kwargs=kw)
        request = BatchRequest("row-0", messages, api.model, 0.2, 10, provider_kwargs=kw)
        with pytest.raises(LLMAPIError, match="different values"):
            await client.submit_batch([request])
        assert api.batch_bodies == api.realtime_bodies == []
