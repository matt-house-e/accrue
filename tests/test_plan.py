"""Tests for Pipeline.plan() — dry-run preview + cost extrapolation (issue #12)."""

from __future__ import annotations

from typing import Any
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from accrue.core.config import EnrichmentConfig
from accrue.pipeline.pipeline import Pipeline
from accrue.pipeline.plan import PipelinePlan, extrapolate_cost
from accrue.schemas.base import CostSummary, StepUsage, UsageInfo
from accrue.steps.base import StepContext
from accrue.steps.function import FunctionStep
from accrue.steps.llm import LLMStep
from accrue.steps.providers.base import LLMResponse

# -- helpers -------------------------------------------------------------


def _double_step() -> FunctionStep:
    def fn(ctx: StepContext) -> dict[str, Any]:
        return {"v": ctx.row["i"] * 2}

    return FunctionStep("double", fn=fn, fields=["v"])


def _mock_client(content: str, prompt_tokens: int = 10, completion_tokens: int = 5):
    resp = LLMResponse(
        content=content,
        usage=UsageInfo(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            model="gpt-4.1-mini",
        ),
    )
    client = AsyncMock()
    client.complete = AsyncMock(return_value=resp)
    return client


def _fresh_config(tmp_path) -> EnrichmentConfig:
    """Caching on, but pointed at an empty cache dir so every sample row misses."""
    return EnrichmentConfig(cache_dir=str(tmp_path / "cache"))


# -- cost extrapolation math --------------------------------------------


class TestExtrapolateCost:
    def test_scales_by_executed_rows(self):
        sample = CostSummary(
            total_prompt_tokens=300,
            total_completion_tokens=150,
            total_tokens=450,
            total_cache_write_tokens=1000,
            total_cache_read_tokens=200,
        )
        sample.steps["s"] = StepUsage(
            prompt_tokens=300,
            completion_tokens=150,
            total_tokens=450,
            rows_processed=3,
            cache_misses=3,
            cache_write_tokens=1000,
            cache_read_tokens=200,
        )
        est = extrapolate_cost(sample, total_rows=30)
        # 3 executed rows → 100/50 per row → ×30
        assert est.total_prompt_tokens == 3000
        assert est.total_completion_tokens == 1500
        assert est.total_tokens == 4500
        # Cache tokens scale with the same factor: 1000/3 → ×30
        assert est.total_cache_write_tokens == 10000
        assert est.total_cache_read_tokens == 2000
        assert est.steps["s"].cache_write_tokens == 10000
        assert est.steps["s"].cache_read_tokens == 2000

    def test_cached_rows_not_double_charged(self):
        # 3 rows processed but only 2 actually called the API (1 cache hit).
        sample = CostSummary(total_prompt_tokens=200, total_tokens=200)
        sample.steps["s"] = StepUsage(
            prompt_tokens=200,
            total_tokens=200,
            rows_processed=3,
            cache_hits=1,
            cache_misses=2,
        )
        est = extrapolate_cost(sample, total_rows=20)
        # Divide by executed=2 (misses), not 3 → 100/row → ×20 = 2000
        assert est.total_prompt_tokens == 2000

    def test_caching_off_falls_back_to_rows_processed(self):
        # Caching off: misses reported as 0, rows_processed is the executed count.
        sample = CostSummary(total_prompt_tokens=100, total_tokens=100)
        sample.steps["s"] = StepUsage(
            prompt_tokens=100, total_tokens=100, rows_processed=2, cache_misses=0
        )
        est = extrapolate_cost(sample, total_rows=10)
        assert est.total_prompt_tokens == 500

    def test_zero_token_step_contributes_nothing(self):
        sample = CostSummary()
        sample.steps["fn"] = StepUsage(rows_processed=3, cache_misses=3)
        est = extrapolate_cost(sample, total_rows=99)
        assert est.total_tokens == 0


def _cached_sample(rows: int, write: int, read: int, **usage: Any) -> CostSummary:
    """A one-step sample whose rows sent 100 uncached input tokens each."""
    sample = CostSummary()
    sample.steps["s"] = StepUsage(
        prompt_tokens=100 * rows,
        completion_tokens=10 * rows,
        total_tokens=110 * rows + write + read,
        cache_write_tokens=write,
        cache_read_tokens=read,
        rows_processed=rows,
        cache_misses=rows,
        **usage,
    )
    return sample


class TestExtrapolateProviderCache:
    """Cache writes on a shared system prompt happen once per wave, not per row."""

    def test_one_write_then_reads(self):
        # Sample of 5, one at a time: the first row wrote 1,000 tokens, four read them.
        sample = _cached_sample(5, write=1000, read=4000)
        est = extrapolate_cost(sample, 1000, max_workers=1, shared_prefix_steps={"s"})
        assert est.total_cache_write_tokens == 1000
        assert est.total_cache_read_tokens == 999_000
        # Other token counts still scale with the rows.
        assert est.total_prompt_tokens == 100_000
        assert est.total_tokens == 110_000 + 1_000_000
        # Scaled linearly, the writes would have been 200 rows' worth.
        linear = extrapolate_cost(sample, 1000)
        assert linear.total_cache_write_tokens == 200_000

    def test_first_wave_counts_as_writes(self):
        # Five rows started together and all wrote: the full run's first wave of
        # ten will write too, and the rows after it read.
        sample = _cached_sample(5, write=5000, read=0)
        est = extrapolate_cost(sample, 1000, max_workers=10, shared_prefix_steps={"s"})
        assert est.total_cache_write_tokens == 10_000
        assert est.total_cache_read_tokens == 990_000

    def test_wave_wider_than_dataset_writes_every_row(self):
        sample = _cached_sample(3, write=3000, read=0)
        est = extrapolate_cost(sample, 8, max_workers=10, shared_prefix_steps={"s"})
        assert est.total_cache_write_tokens == 8000
        assert est.total_cache_read_tokens == 0

    def test_writes_after_the_first_wave_recur(self):
        # Every row after the first wave still wrote: nothing to save, so the
        # estimate is the same as scaling linearly.
        sample = _cached_sample(5, write=5000, read=0)
        est = extrapolate_cost(sample, 1000, max_workers=1, shared_prefix_steps={"s"})
        assert est.total_cache_write_tokens == 1_000_000
        assert est.total_cache_read_tokens == 0

    def test_some_writes_after_the_first_wave(self):
        # One write in the first wave, then one of the four later rows wrote
        # again: a quarter of the remaining rows are counted as writes.
        sample = _cached_sample(5, write=2000, read=3000)
        est = extrapolate_cost(sample, 1001, max_workers=1, shared_prefix_steps={"s"})
        assert est.total_cache_write_tokens == 1000 + 250_000
        assert est.total_cache_read_tokens == 1_001_000 - 251_000

    def test_step_without_shared_prefix_scales_linearly(self):
        sample = _cached_sample(5, write=1000, read=4000)
        est = extrapolate_cost(sample, 1000, max_workers=1, shared_prefix_steps=set())
        assert est.total_cache_write_tokens == 200_000
        assert est.total_cache_read_tokens == 800_000

    def test_batch_step_scales_linearly(self):
        sample = _cached_sample(5, write=1000, read=4000, execution_mode="batch")
        est = extrapolate_cost(sample, 1000, max_workers=1, shared_prefix_steps={"s"})
        assert est.total_cache_write_tokens == 200_000


def _cache_client(write: int, read: int):
    """A client whose first call writes the cache and later calls read it."""
    calls = 0

    async def complete(**kwargs):
        nonlocal calls
        calls += 1
        first = calls == 1
        return LLMResponse(
            content='{"x": "y"}',
            usage=UsageInfo(
                prompt_tokens=10,
                completion_tokens=5,
                total_tokens=15 + (write if first else read),
                cache_write_tokens=write if first else 0,
                cache_read_tokens=0 if first else read,
                model="claude-haiku-5-5",
            ),
        )

    client = AsyncMock()
    client.complete = AsyncMock(side_effect=complete)
    return client


class _RowInSystem(LLMStep):
    """Puts row data in the system prompt, which breaks the shared cache."""

    def _build_prompt(self, ctx):
        parts = super()._build_prompt(ctx)
        return type(parts)(system=f"{parts.system}\n{ctx.row}", user=parts.user)


class TestPlanProviderCache:
    def test_one_off_write_on_shared_prompt(self, tmp_path):
        data = [{"company": f"c{i}"} for i in range(1000)]
        step = LLMStep(
            name="enrich", fields={"x": "do"}, client=_cache_client(write=2000, read=2000)
        )
        config = EnrichmentConfig(cache_dir=str(tmp_path / "cache"), max_workers=1)
        plan = Pipeline([step]).plan(data, sample_size=5, config=config)
        assert plan.sample_cost.total_cache_write_tokens == 2000
        assert plan.sample_cost.total_cache_read_tokens == 8000
        assert plan.estimated_cost.total_cache_write_tokens == 2000
        assert plan.estimated_cost.total_cache_read_tokens == 999 * 2000

    def test_row_data_in_system_prompt_scales_linearly(self, tmp_path):
        data = [{"company": f"c{i}"} for i in range(1000)]
        step = _RowInSystem(
            name="enrich", fields={"x": "do"}, client=_cache_client(write=2000, read=2000)
        )
        config = EnrichmentConfig(cache_dir=str(tmp_path / "cache"), max_workers=1)
        plan = Pipeline([step]).plan(data, sample_size=5, config=config)
        assert plan.estimated_cost.total_cache_write_tokens == 200 * 2000


# -- sample selection + structure ----------------------------------------


class TestPlanSampling:
    def test_selects_first_n_rows_list(self):
        data = [{"i": i} for i in range(10)]
        plan = Pipeline([_double_step()]).plan(data, sample_size=3)
        assert isinstance(plan, PipelinePlan)
        assert plan.total_rows == 10
        assert plan.sample_size == 3
        assert plan.sample_rows == [{"i": 0}, {"i": 1}, {"i": 2}]

    def test_selects_first_n_rows_dataframe(self):
        df = pd.DataFrame({"i": list(range(8))})
        plan = Pipeline([_double_step()]).plan(df, sample_size=2)
        assert plan.total_rows == 8
        assert [r["i"] for r in plan.sample_rows] == [0, 1]

    def test_sample_size_clamped_to_dataset(self):
        plan = Pipeline([_double_step()]).plan([{"i": 1}], sample_size=5)
        assert plan.sample_size == 1
        assert len(plan.sample_outputs) == 1

    def test_sample_outputs_are_real(self):
        plan = Pipeline([_double_step()]).plan([{"i": 4}, {"i": 5}, {"i": 6}], sample_size=2)
        assert [r["v"] for r in plan.sample_outputs] == [8, 10]


# -- schema + prompt rendering (LLM step, mocked) ------------------------


class TestPlanSchemaRendering:
    def test_captures_schema_fields_and_prompt(self, tmp_path):
        step = LLMStep(
            name="enrich",
            fields={"market_size": "Estimate TAM"},
            structured_outputs=True,
            client=_mock_client('{"market_size": "42"}'),
        )
        plan = Pipeline([step]).plan(
            [{"company": "Acme"}, {"company": "Beta"}],
            sample_size=2,
            config=_fresh_config(tmp_path),
        )
        sp = next(s for s in plan.steps if s.name == "enrich")
        assert sp.kind == "llm"
        assert sp.model == "gpt-6-luna"
        assert sp.response_format["type"] == "json_schema"
        assert "market_size" in sp.response_format["json_schema"]["schema"]["properties"]
        assert sp.system_prompt  # resolved, non-empty
        # And it surfaces in the rendered summary
        text = plan.summary()
        assert "market_size" in text

    def test_extrapolates_llm_cost_to_full_dataset(self, tmp_path):
        # 6-row dataset, sample 2 → each mock call is 10/5 tokens, 2 misses.
        data = [{"company": f"c{i}"} for i in range(6)]
        step = LLMStep(
            name="enrich",
            fields={"x": "do"},
            structured_outputs=True,
            client=_mock_client('{"x": "y"}', prompt_tokens=10, completion_tokens=5),
        )
        plan = Pipeline([step]).plan(data, sample_size=2, config=_fresh_config(tmp_path))
        # sample: 2 rows × 10 prompt = 20; extrapolate ×(6/2) = 60
        assert plan.sample_cost.total_prompt_tokens == 20
        assert plan.estimated_cost.total_prompt_tokens == 60
        assert plan.estimated_cost.total_completion_tokens == 30


# -- summary rendering ---------------------------------------------------


class TestPlanSummary:
    def test_summary_includes_all_sections(self):
        plan = Pipeline([_double_step()]).plan([{"i": i} for i in range(5)], sample_size=2)
        text = plan.summary()
        assert "Pipeline Plan" in text
        assert "double" in text  # step name
        assert "Sample outputs" in text
        assert "full run (est.)" in text
        assert "5" in text  # total rows mentioned


# -- run(confirm=True) ---------------------------------------------------


class TestRunConfirm:
    def test_confirm_yes_proceeds(self, monkeypatch, capsys):
        monkeypatch.setattr("builtins.input", lambda _prompt="": "y")
        result = Pipeline([_double_step()]).run([{"i": 3}], confirm=True)
        assert result.data[0]["v"] == 6
        # The plan preview was printed
        assert "Pipeline Plan" in capsys.readouterr().out

    def test_confirm_no_aborts(self, monkeypatch):
        monkeypatch.setattr("builtins.input", lambda _prompt="": "n")
        with pytest.raises(RuntimeError, match="aborted"):
            Pipeline([_double_step()]).run([{"i": 3}], confirm=True)


# -- failed samples ------------------------------------------------------


def _failing_client(message: str = "Missing credentials"):
    client = AsyncMock()
    client.complete = AsyncMock(side_effect=RuntimeError(message))
    return client


def _flaky_client(fail_on: set[int]):
    """Fails on the given call numbers (0-based); otherwise 10/5 tokens."""
    ok = _mock_client('{"x": "y"}').complete.return_value
    calls = {"n": 0}

    async def complete(*_args, **_kwargs):
        n = calls["n"]
        calls["n"] += 1
        if n in fail_on:
            raise RuntimeError("bad row")
        return ok

    client = AsyncMock()
    client.complete = AsyncMock(side_effect=complete)
    return client


def _llm_step(client, name: str = "enrich", **kwargs) -> LLMStep:
    return LLMStep(name=name, fields={"x": "do"}, structured_outputs=True, client=client, **kwargs)


def _no_retry_config(tmp_path) -> EnrichmentConfig:
    return EnrichmentConfig(cache_dir=str(tmp_path / "cache"), max_retries=0, max_workers=1)


class TestPlanFailedSample:
    def test_all_rows_failed_has_no_estimate(self, tmp_path):
        data = [{"company": f"c{i}"} for i in range(50)]
        plan = Pipeline([_llm_step(_failing_client())]).plan(
            data, sample_size=5, config=_no_retry_config(tmp_path)
        )
        assert len(plan.sample_errors) == 5
        assert plan.unestimated_steps == ["enrich"]
        text = plan.summary()
        # The warning comes first, before the step details.
        assert text.index("WARNING") < text.index("• enrich")
        assert "every sample row failed for step 'enrich'" in text
        assert "Missing credentials" in text
        full_run = next(line for line in text.splitlines() if "full run (est.)" in line)
        assert "no estimate" in full_run
        assert "tokens" not in full_run

    def test_partial_failure_estimates_from_successful_rows(self, tmp_path):
        data = [{"company": f"c{i}"} for i in range(20)]
        plan = Pipeline([_llm_step(_flaky_client(fail_on={0, 1}))]).plan(
            data, sample_size=4, config=_no_retry_config(tmp_path)
        )
        assert plan.unestimated_steps == []
        # 2 successful rows at 10 prompt tokens each: 10 per row, times 20 rows.
        assert plan.estimated_cost.total_prompt_tokens == 200
        text = plan.summary()
        assert "WARNING" not in text
        assert "enrich: 2 of 4 sample row(s) failed" in text

    def test_dependent_skipped_by_upstream_failure_has_no_estimate(self, tmp_path):
        def boom(ctx: StepContext) -> dict[str, Any]:
            raise ValueError("no input")

        prep = FunctionStep("prep", fn=boom, fields=["p"])
        enrich = _llm_step(_mock_client('{"x": "y"}'), depends_on=["prep"])
        plan = Pipeline([prep, enrich]).plan(
            [{"i": i} for i in range(5)], sample_size=3, config=_no_retry_config(tmp_path)
        )
        assert plan.unestimated_steps == ["enrich"]
        assert "first error (prep): ValueError: no input" in plan.summary()

    def test_cached_sample_does_not_warn(self, tmp_path):
        data = [{"company": f"c{i}"} for i in range(6)]
        config = _fresh_config(tmp_path)
        pipeline = Pipeline([_llm_step(_mock_client('{"x": "y"}'))])
        pipeline.plan(data, sample_size=2, config=config)
        again = pipeline.plan(data, sample_size=2, config=config)
        # Cached rows cost nothing, as documented. That is not a failure.
        assert again.estimated_cost.total_tokens == 0
        assert again.unestimated_steps == []
        assert "WARNING" not in again.summary()

    def test_function_only_pipeline_never_unestimated(self):
        def boom(ctx: StepContext) -> dict[str, Any]:
            raise ValueError("nope")

        plan = Pipeline([FunctionStep("f", fn=boom, fields=["v"])]).plan([{"i": 1}])
        assert plan.sample_errors
        assert plan.unestimated_steps == []

    def test_confirm_warns_and_defaults_to_no(self, tmp_path, monkeypatch, capsys):
        prompts: list[str] = []

        def fake_input(prompt: str = "") -> str:
            prompts.append(prompt)
            return ""

        monkeypatch.setattr("builtins.input", fake_input)
        pipeline = Pipeline([_llm_step(_failing_client())])
        with pytest.raises(RuntimeError, match="aborted"):
            pipeline.run([{"company": "a"}], config=_no_retry_config(tmp_path), confirm=True)
        assert "WARNING" in capsys.readouterr().out
        assert prompts == ["The sample failed and there is no estimate. Proceed anyway? [y/N] "]
