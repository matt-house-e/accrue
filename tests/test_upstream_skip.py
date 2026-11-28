"""Dependents skip a row whose upstream step failed or was skipped there.  Issue #167.

When a step errors (or is skipped) on a row, every step that ``depends_on`` it
is skipped for that row by default: it is never invoked, writes ``None`` to
its fields, and reads ``"skipped"`` in ``row_status`` and the run log.  A step
built with ``run_on_upstream_error=True`` opts out and runs as before.

Deterministic only: FunctionSteps, plus ``LLMStep`` over a mocked client.
Every step records the rows it was invoked with, so "never called" is
asserted by counting calls, not by reading a blank cell.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from accrue import EnrichmentConfig, FunctionStep, Pipeline, merge_runs
from accrue.core.checkpoint import DEFAULT_CATEGORY, CheckpointManager, derive_data_identifier
from accrue.core.enricher import Enricher
from accrue.core.exceptions import StepError
from accrue.core.hooks import EnrichmentHooks, RowCompleteEvent
from accrue.schemas.base import UsageInfo
from accrue.steps.llm import LLMStep
from accrue.steps.providers.base import BatchResult, LLMResponse

# --------------------------------------------------------------------------
# Harness
# --------------------------------------------------------------------------


class Tracker:
    """Records step invocations by row, and which rows the upstream fails on."""

    def __init__(self, failing: set[int] | None = None) -> None:
        self.calls: dict[str, list[int]] = {}
        self.failing: set[int] = set(failing or ())

    def record(self, step: str, idx: int) -> None:
        self.calls.setdefault(step, []).append(idx)

    def rows(self, step: str) -> list[int]:
        return sorted(self.calls.get(step, []))

    def reset(self) -> None:
        self.calls = {}


def _extract(tracker: Tracker):
    def extract(ctx):
        idx = ctx.row["idx"]
        tracker.record("extract", idx)
        if idx in tracker.failing:
            raise RuntimeError(f"extract failed on row {idx}")
        return {"value": f"v{idx}"}

    return extract


def _recording(tracker: Tracker, name: str, field: str, source: str):
    def fn(ctx):
        tracker.record(name, ctx.row["idx"])
        return {field: f"{name}({ctx.prior_results.get(source)})"}

    return fn


def _chain(tracker: Tracker, **verify_kwargs) -> Pipeline:
    """extract -> verify -> summarise.  ``extract`` fails on ``tracker.failing``."""
    return Pipeline(
        [
            FunctionStep("extract", _extract(tracker), fields=["value"]),
            FunctionStep(
                "verify",
                _recording(tracker, "verify", "checked", "value"),
                fields=["checked"],
                depends_on=["extract"],
                **verify_kwargs,
            ),
            FunctionStep(
                "summarise",
                _recording(tracker, "summarise", "summary", "checked"),
                fields=["summary"],
                depends_on=["verify"],
            ),
        ]
    )


def _rows(n: int = 4) -> list[dict]:
    return [{"idx": i} for i in range(n)]


def _config(**overrides) -> EnrichmentConfig:
    defaults = dict(enable_progress_bar=False, enable_caching=False, max_workers=2)
    defaults.update(overrides)
    return EnrichmentConfig(**defaults)


def _cp_config(tmp_path: Path, **overrides) -> EnrichmentConfig:
    return _config(enable_checkpointing=True, checkpoint_dir=str(tmp_path / "cp"), **overrides)


def _response(content: str) -> LLMResponse:
    return LLMResponse(
        content=content,
        usage=UsageInfo(prompt_tokens=1, completion_tokens=1, total_tokens=2, model="m"),
    )


def _llm_client(content: str = '{"label": "x"}') -> AsyncMock:
    client = AsyncMock(spec=["complete"])
    client.complete = AsyncMock(return_value=_response(content))
    return client


def _load_log(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# --------------------------------------------------------------------------
# Default: skip the dependent on a failed upstream row (realtime path)
# --------------------------------------------------------------------------


class TestDefaultSkip:
    def test_dependent_not_invoked_on_failed_row(self):
        tracker = Tracker(failing={1})
        result = _chain(tracker).run(_rows(), config=_config())

        assert tracker.rows("verify") == [0, 2, 3]
        assert result.row_status["extract"].tolist() == ["ok", "error", "ok", "ok"]
        assert result.row_status["verify"].tolist() == ["ok", "skipped", "ok", "ok"]

    def test_skipped_cell_writes_none(self):
        tracker = Tracker(failing={1})
        result = _chain(tracker).run(_rows(), config=_config())

        assert result.data[1]["checked"] is None
        assert result.data[0]["checked"] == "verify(v0)"

    def test_none_not_field_spec_default(self):
        """A skip on a failed upstream is 'unknown', not the run_if fallback answer."""
        tracker = Tracker(failing={1})
        client = _llm_client()
        pipeline = Pipeline(
            [
                FunctionStep("extract", _extract(tracker), fields=["value"]),
                LLMStep(
                    "label",
                    fields={"label": {"prompt": "Label it", "default": "n/a"}},
                    depends_on=["extract"],
                    client=client,
                ),
            ]
        )
        result = pipeline.run(_rows(2), config=_config())
        assert result.data[1]["label"] is None

    def test_dataframe_input(self):
        tracker = Tracker(failing={1})
        df = pd.DataFrame({"idx": range(4)}, index=list("abcd"))
        result = _chain(tracker).run(df, config=_config())

        assert result.row_status.loc["b"].tolist() == ["error", "skipped", "skipped"]
        assert result.data.loc["b", "checked"] is None
        assert result.data.loc["b", "summary"] is None

    def test_transitive_chain_skips_all_the_way_down(self):
        tracker = Tracker(failing={1})
        result = _chain(tracker).run(_rows(), config=_config())

        assert tracker.rows("summarise") == [0, 2, 3]
        assert result.row_status["summarise"].tolist() == ["ok", "skipped", "ok", "ok"]
        assert result.data[1]["summary"] is None

    def test_only_one_failed_parent_is_enough(self):
        tracker = Tracker(failing={1})
        pipeline = Pipeline(
            [
                FunctionStep("extract", _extract(tracker), fields=["value"]),
                FunctionStep("other", lambda ctx: {"other": 1}, fields=["other"]),
                FunctionStep(
                    "combine",
                    _recording(tracker, "combine", "combined", "value"),
                    fields=["combined"],
                    depends_on=["extract", "other"],
                ),
            ]
        )
        result = pipeline.run(_rows(), config=_config())

        assert tracker.rows("combine") == [0, 2, 3]
        assert result.row_status["combine"].tolist() == ["ok", "skipped", "ok", "ok"]

    def test_independent_sibling_still_runs(self):
        """Only dependents skip — a step with no edge to the failure is untouched."""
        tracker = Tracker(failing={1})
        pipeline = Pipeline(
            [
                FunctionStep("extract", _extract(tracker), fields=["value"]),
                FunctionStep(
                    "independent",
                    _recording(tracker, "independent", "ind", "value"),
                    fields=["ind"],
                ),
            ]
        )
        result = pipeline.run(_rows(), config=_config())

        assert tracker.rows("independent") == [0, 1, 2, 3]
        assert result.row_status["independent"].tolist() == ["ok"] * 4

    def test_errors_list_holds_only_the_real_failure(self):
        tracker = Tracker(failing={1})
        result = _chain(tracker).run(_rows(), config=_config())

        assert [(e.step_name, e.row_index) for e in result.errors] == [("extract", 1)]

    def test_skips_count_in_step_usage(self):
        tracker = Tracker(failing={1, 2})
        result = _chain(tracker).run(_rows(), config=_config())

        assert result.cost.steps["verify"].rows_skipped == 2
        assert result.cost.steps["summarise"].rows_skipped == 2

    def test_on_error_raise_still_raises(self):
        tracker = Tracker(failing={1})
        with pytest.raises(RuntimeError, match="extract failed"):
            _chain(tracker).run(_rows(), config=_config(on_error="raise"))
        assert tracker.rows("verify") == []


# --------------------------------------------------------------------------
# An upstream run_if / skip_if skip propagates too
# --------------------------------------------------------------------------


class TestUpstreamPredicateSkip:
    def test_dependent_of_run_if_skipped_step_is_skipped(self):
        tracker = Tracker()
        pipeline = Pipeline(
            [
                FunctionStep(
                    "classify",
                    lambda ctx: {"label": "relevant"},
                    fields=["label"],
                    run_if=lambda row, prior: row["idx"] != 2,
                ),
                FunctionStep(
                    "detail",
                    _recording(tracker, "detail", "info", "label"),
                    fields=["info"],
                    depends_on=["classify"],
                ),
            ]
        )
        result = pipeline.run(_rows(), config=_config())

        assert tracker.rows("detail") == [0, 1, 3]
        assert result.row_status["detail"].tolist() == ["ok", "ok", "skipped", "ok"]
        assert result.data[2]["info"] is None


# --------------------------------------------------------------------------
# Opt-out: run_on_upstream_error=True
# --------------------------------------------------------------------------


class TestOptOut:
    def test_opted_out_step_runs_and_sees_none(self):
        tracker = Tracker(failing={1})
        result = _chain(tracker, run_on_upstream_error=True).run(_rows(), config=_config())

        assert tracker.rows("verify") == [0, 1, 2, 3]
        assert result.data[1]["checked"] == "verify(None)"
        assert result.row_status["verify"].tolist() == ["ok"] * 4

    def test_opted_out_step_that_succeeds_unblocks_its_dependents(self):
        """summarise depends only on verify, which ran ok — so summarise runs."""
        tracker = Tracker(failing={1})
        result = _chain(tracker, run_on_upstream_error=True).run(_rows(), config=_config())

        assert tracker.rows("summarise") == [0, 1, 2, 3]
        assert result.row_status["summarise"].tolist() == ["ok"] * 4

    def test_opt_out_sees_predicate_skips_too(self):
        tracker = Tracker()
        pipeline = Pipeline(
            [
                FunctionStep(
                    "classify",
                    lambda ctx: {"label": "relevant"},
                    fields=["label"],
                    run_if=lambda row, prior: row["idx"] != 2,
                ),
                FunctionStep(
                    "detail",
                    _recording(tracker, "detail", "info", "label"),
                    fields=["info"],
                    depends_on=["classify"],
                    run_on_upstream_error=True,
                ),
            ]
        )
        result = pipeline.run(_rows(), config=_config())
        assert tracker.rows("detail") == [0, 1, 2, 3]
        assert result.data[2]["info"] == "detail(None)"

    def test_attribute_defaults(self):
        assert FunctionStep("f", lambda ctx: {}, fields=["x"]).run_on_upstream_error is False
        assert LLMStep("l", fields=["x"], client=_llm_client()).run_on_upstream_error is False
        assert LLMStep(
            "l", fields=["x"], client=_llm_client(), run_on_upstream_error=True
        ).run_on_upstream_error

    def test_custom_step_without_attribute_gets_default(self):
        """Step is a Protocol: a hand-written step without the attribute skips."""
        tracker = Tracker(failing={1})

        class Custom:
            name = "custom"
            fields = ["c"]
            depends_on = ["extract"]

            async def run(self, ctx):
                tracker.record("custom", ctx.row["idx"])
                from accrue.steps.base import StepResult

                return StepResult(values={"c": 1})

        pipeline = Pipeline(
            [FunctionStep("extract", _extract(tracker), fields=["value"]), Custom()]
        )
        result = pipeline.run(_rows(), config=_config())
        assert tracker.rows("custom") == [0, 2, 3]
        assert result.row_status["custom"].tolist() == ["ok", "skipped", "ok", "ok"]


# --------------------------------------------------------------------------
# run_if / skip_if on the dependent
# --------------------------------------------------------------------------


class TestDependentPredicate:
    def test_predicate_not_evaluated_on_blocked_row(self):
        tracker = Tracker(failing={1})
        seen: list[int] = []

        def run_if(row, prior):
            seen.append(row["idx"])
            return True

        pipeline = _chain(tracker, run_if=run_if)
        result = pipeline.run(_rows(), config=_config())

        assert sorted(seen) == [0, 2, 3]
        assert result.row_status["verify"].tolist() == ["ok", "skipped", "ok", "ok"]

    def test_predicate_evaluated_on_blocked_row_when_opted_out(self):
        tracker = Tracker(failing={1})
        seen: list[int] = []

        def skip_if(row, prior):
            seen.append(row["idx"])
            return prior.get("value") is None

        result = _chain(tracker, skip_if=skip_if, run_on_upstream_error=True).run(
            _rows(), config=_config()
        )
        assert sorted(seen) == [0, 1, 2, 3]
        assert tracker.rows("verify") == [0, 2, 3]
        assert result.row_status["verify"].tolist() == ["ok", "skipped", "ok", "ok"]

    def test_blocked_row_gets_none_not_skip_default(self):
        """The predicate's skip default is for 'not applicable', not 'upstream failed'."""
        tracker = Tracker(failing={1})
        client = _llm_client()
        pipeline = Pipeline(
            [
                FunctionStep("extract", _extract(tracker), fields=["value"]),
                LLMStep(
                    "label",
                    fields={"label": {"prompt": "Label it", "default": "n/a"}},
                    depends_on=["extract"],
                    client=client,
                    run_if=lambda row, prior: row["idx"] != 2,
                ),
            ]
        )
        result = pipeline.run(_rows(), config=_config())
        assert [r["label"] for r in result.data] == ["x", None, "n/a", "x"]
        assert result.row_status["label"].tolist() == ["ok", "skipped", "skipped", "ok"]


# --------------------------------------------------------------------------
# Mixed FunctionStep / LLMStep — the paid call is the point
# --------------------------------------------------------------------------


class TestMixedSteps:
    def test_llm_dependent_of_failed_function_step_makes_no_call(self):
        tracker = Tracker(failing={1, 3})
        client = _llm_client()
        pipeline = Pipeline(
            [
                FunctionStep("extract", _extract(tracker), fields=["value"]),
                LLMStep("label", fields={"label": "Label"}, depends_on=["extract"], client=client),
            ]
        )
        result = pipeline.run(_rows(), config=_config())

        assert client.complete.await_count == 2
        assert result.row_status["label"].tolist() == ["ok", "skipped", "ok", "skipped"]
        assert result.cost.steps["label"].rows_skipped == 2

    def test_function_dependent_of_failed_llm_step_is_skipped(self):
        tracker = Tracker()
        client = AsyncMock(spec=["complete"])

        async def complete(**kwargs):
            text = json.dumps(kwargs["messages"])
            if '\\"idx\\": 1' in text or '"idx": 1' in text:
                raise StepError("provider down", step_name="label")
            return _response('{"label": "x"}')

        client.complete = AsyncMock(side_effect=complete)
        pipeline = Pipeline(
            [
                LLMStep("label", fields={"label": "Label"}, client=client, max_retries=0),
                FunctionStep(
                    "use",
                    _recording(tracker, "use", "used", "label"),
                    fields=["used"],
                    depends_on=["label"],
                ),
            ]
        )
        result = pipeline.run(_rows(3), config=_config(max_retries=0, retry_base_delay=0.0))

        assert result.row_status["label"].tolist() == ["ok", "error", "ok"]
        assert tracker.rows("use") == [0, 2]
        assert result.row_status["use"].tolist() == ["ok", "skipped", "ok"]


# --------------------------------------------------------------------------
# Cache
# --------------------------------------------------------------------------


class TestCache:
    def test_blocked_row_neither_reads_nor_writes_cache(self, tmp_path: Path):
        tracker = Tracker(failing={1})
        config = _config(enable_caching=True, cache_dir=str(tmp_path / "cache"))
        first = _chain(tracker).run(_rows(), config=config)

        usage = first.cost.steps["verify"]
        assert (usage.cache_hits, usage.cache_misses, usage.rows_skipped) == (0, 3, 1)

        # Heal the upstream: the blocked row was never cached, so it is a
        # miss now and really runs — not a replay of a None-input answer.
        tracker.failing.clear()
        tracker.reset()
        second = _chain(tracker).run(_rows(), config=config)
        usage = second.cost.steps["verify"]
        assert (usage.cache_hits, usage.cache_misses) == (3, 1)
        assert second.data[1]["checked"] == "verify(v1)"
        assert second.row_status["verify"].tolist() == ["ok"] * 4

    def test_cached_upstream_error_does_not_unblock(self, tmp_path: Path):
        """An upstream failure is never cached, so a rerun blocks the dependent again."""
        tracker = Tracker(failing={1})
        config = _config(enable_caching=True, cache_dir=str(tmp_path / "cache"))
        _chain(tracker).run(_rows(), config=config)
        tracker.reset()
        second = _chain(tracker).run(_rows(), config=config)

        assert tracker.rows("verify") == []  # every other row served from cache
        assert second.row_status["verify"].tolist() == ["ok", "skipped", "ok", "ok"]


# --------------------------------------------------------------------------
# Batch path
# --------------------------------------------------------------------------


def _batch_client(responses: dict[str, str]) -> AsyncMock:
    client = AsyncMock(spec=["complete", "submit_batch", "poll_batch", "cancel_batch"])
    client.submit_batch = AsyncMock(return_value="b1")
    client.poll_batch = AsyncMock(
        return_value=BatchResult(
            responses={cid: _response(body) for cid, body in responses.items()},
            failed_ids=[],
            batch_id="b1",
            errors={},
        )
    )
    client.complete = AsyncMock(return_value=_response('{"label": "fallback"}'))
    client.cancel_batch = AsyncMock()
    return client


class TestBatchPath:
    @pytest.mark.asyncio
    async def test_blocked_rows_left_out_of_the_batch(self):
        tracker = Tracker(failing={1})
        client = _batch_client({"row-0": '{"label": "a"}', "row-2": '{"label": "c"}'})
        pipeline = Pipeline(
            [
                FunctionStep("extract", _extract(tracker), fields=["value"]),
                LLMStep(
                    "label",
                    # A default, so a blocked None is told apart from a skip default.
                    fields={"label": {"prompt": "Label", "default": "n/a"}},
                    depends_on=["extract"],
                    client=client,
                    batch=True,
                ),
            ]
        )
        result = await pipeline.run_async(_rows(3), config=_config())

        (submitted,) = client.submit_batch.await_args.args[:1]
        assert [r.custom_id for r in submitted] == ["row-0", "row-2"]
        client.complete.assert_not_awaited()
        assert result.row_status["label"].tolist() == ["ok", "skipped", "ok"]
        assert result.data[1]["label"] is None
        assert result.cost.steps["label"].rows_skipped == 1

    @pytest.mark.asyncio
    async def test_every_row_blocked_submits_nothing(self):
        tracker = Tracker(failing={0, 1})
        client = _batch_client({})
        pipeline = Pipeline(
            [
                FunctionStep("extract", _extract(tracker), fields=["value"]),
                LLMStep(
                    "label",
                    fields={"label": "Label"},
                    depends_on=["extract"],
                    client=client,
                    batch=True,
                ),
            ]
        )
        events: list[RowCompleteEvent] = []

        async def on_row(event):
            events.append(event)

        result = await pipeline.run_async(
            _rows(2), config=_config(), hooks=EnrichmentHooks(on_row_complete=on_row)
        )

        client.submit_batch.assert_not_awaited()
        assert result.row_status["label"].tolist() == ["skipped", "skipped"]
        label_events = [e for e in events if e.step_name == "label"]
        assert all(e.skipped and e.error is None for e in label_events)

    @pytest.mark.asyncio
    async def test_batch_opt_out_sends_every_row(self):
        tracker = Tracker(failing={1})
        client = _batch_client({f"row-{i}": '{"label": "a"}' for i in range(3)})
        pipeline = Pipeline(
            [
                FunctionStep("extract", _extract(tracker), fields=["value"]),
                LLMStep(
                    "label",
                    fields={"label": "Label"},
                    depends_on=["extract"],
                    client=client,
                    batch=True,
                    run_on_upstream_error=True,
                ),
            ]
        )
        result = await pipeline.run_async(_rows(3), config=_config())

        (submitted,) = client.submit_batch.await_args.args[:1]
        assert len(submitted) == 3
        assert result.row_status["label"].tolist() == ["ok"] * 3

    def test_batch_dependent_unskips_on_retry(self, tmp_path: Path):
        tracker = Tracker(failing={1})
        client = _batch_client({f"row-{i}": f'{{"label": "l{i}"}}' for i in range(3)})

        def pipeline() -> Pipeline:
            return Pipeline(
                [
                    FunctionStep("extract", _extract(tracker), fields=["value"]),
                    LLMStep(
                        "label",
                        fields={"label": "Label"},
                        depends_on=["extract"],
                        client=client,
                        batch=True,
                    ),
                    FunctionStep(
                        "use",
                        _recording(tracker, "use", "used", "label"),
                        fields=["used"],
                        depends_on=["label"],
                    ),
                ]
            )

        config = _cp_config(tmp_path)
        first = pipeline().run(_rows(3), config=config)
        assert first.row_status.loc[1].tolist() == ["error", "skipped", "skipped"]

        tracker.failing.clear()
        tracker.reset()
        client.submit_batch.reset_mock()
        healed = pipeline().retry_failed(_rows(3), config=config)

        (submitted,) = client.submit_batch.await_args.args[:1]
        assert [r.custom_id for r in submitted] == ["row-1"]
        assert tracker.rows("use") == [1]
        assert healed.row_status.loc[1].tolist() == ["ok", "ok", "ok"]
        assert healed.data[1]["label"] == "l1"


# --------------------------------------------------------------------------
# Hooks and the run log
# --------------------------------------------------------------------------


class TestHooksAndRunLog:
    def test_row_complete_event_marks_skip(self):
        tracker = Tracker(failing={1})
        events: list[RowCompleteEvent] = []

        async def on_row(event):
            events.append(event)

        _chain(tracker).run(
            _rows(), config=_config(), hooks=EnrichmentHooks(on_row_complete=on_row)
        )
        (verify_1,) = [e for e in events if e.step_name == "verify" and e.row_index == 1]
        assert verify_1.skipped is True
        assert verify_1.error is None
        assert verify_1.from_cache is False
        assert verify_1.values == {"checked": None}

    def test_run_log_row_complete_status_skipped(self, tmp_path: Path):
        tracker = Tracker(failing={1})
        log = tmp_path / "run.jsonl"
        _chain(tracker).run(_rows(), config=_config(), run_log=str(log))

        records = [r for r in _load_log(log) if r["type"] == "row_complete"]
        by_cell = {(r["step"], r["row"]): r for r in records}
        assert by_cell[("extract", 1)]["status"] == "error"
        assert by_cell[("verify", 1)]["status"] == "skipped"
        assert by_cell[("verify", 1)]["error"] is None
        assert by_cell[("summarise", 1)]["status"] == "skipped"
        assert by_cell[("verify", 0)]["status"] == "ok"
        # Every executed cell still gets exactly one record.
        assert len(records) == 3 * 4


# --------------------------------------------------------------------------
# retry_failed() — a healed upstream un-skips its dependents
# --------------------------------------------------------------------------


class TestRetryFailed:
    def test_healed_upstream_runs_its_dependents(self, tmp_path: Path):
        tracker = Tracker(failing={1})
        config = _cp_config(tmp_path)
        first = _chain(tracker).run(_rows(), config=config)
        assert first.row_status.loc[1].tolist() == ["error", "skipped", "skipped"]

        tracker.failing.clear()
        tracker.reset()
        healed = _chain(tracker).retry_failed(_rows(), config=config)

        # Exactly the blocked cells ran — nothing else was paid for again.
        assert tracker.rows("extract") == [1]
        assert tracker.rows("verify") == [1]
        assert tracker.rows("summarise") == [1]
        assert healed.row_status.loc[1].tolist() == ["ok", "ok", "ok"]
        assert healed.data[1]["summary"] == "summarise(verify(v1))"
        assert healed.errors == []
        assert list((tmp_path / "cp").glob("*_checkpoint.json")) == []

    def test_still_failing_upstream_keeps_dependents_skipped(self, tmp_path: Path):
        tracker = Tracker(failing={1})
        config = _cp_config(tmp_path)
        _chain(tracker).run(_rows(), config=config)

        tracker.reset()
        again = _chain(tracker).retry_failed(_rows(), config=config)

        assert tracker.rows("verify") == []
        assert again.row_status.loc[1].tolist() == ["error", "skipped", "skipped"]
        # The failure is still recorded, so the checkpoint is kept for later.
        assert len(list((tmp_path / "cp").glob("*_checkpoint.json"))) == 1

        tracker.failing.clear()
        healed = _chain(tracker).retry_failed(_rows(), config=config)
        assert healed.row_status.loc[1].tolist() == ["ok", "ok", "ok"]

    def test_retry_restricted_to_upstream_step_still_unskips(self, tmp_path: Path):
        tracker = Tracker(failing={1})
        config = _cp_config(tmp_path)
        _chain(tracker).run(_rows(), config=config)

        tracker.failing.clear()
        tracker.reset()
        healed = _chain(tracker).retry_failed(_rows(), config=config, steps=["extract"])

        assert tracker.rows("summarise") == [1]
        assert healed.row_status["summarise"].tolist() == ["ok"] * 4

    def test_failure_left_out_by_rows_keeps_dependents_skipped(self, tmp_path: Path):
        tracker = Tracker(failing={1, 2})
        config = _cp_config(tmp_path)
        _chain(tracker).run(_rows(), config=config)

        tracker.failing.clear()
        tracker.reset()
        partial = _chain(tracker).retry_failed(_rows(), config=config, rows=[1])

        assert tracker.rows("verify") == [1]
        assert partial.row_status["verify"].tolist() == ["ok", "ok", "skipped", "ok"]
        assert partial.row_status["extract"].tolist() == ["ok", "ok", "error", "ok"]

    def test_retry_run_log_records_unskipped_cells(self, tmp_path: Path):
        tracker = Tracker(failing={1})
        config = _cp_config(tmp_path)
        log = tmp_path / "run.jsonl"
        _chain(tracker).run(_rows(), config=config, run_log=str(log))

        tracker.failing.clear()
        _chain(tracker).retry_failed(_rows(), config=config, run_log=str(log))

        records = _load_log(log)
        start = next(i for i, r in enumerate(records) if r["type"] == "retry_start")
        retried = {
            (r["step"], r["row"]): r["status"]
            for r in records[start:]
            if r["type"] == "row_complete"
        }
        assert retried == {("extract", 1): "ok", ("verify", 1): "ok", ("summarise", 1): "ok"}


# --------------------------------------------------------------------------
# Checkpoint resume — the upstream outcome comes from the checkpoint
# --------------------------------------------------------------------------


def _checkpoint_extract_only(
    tmp_path: Path, pipeline: Pipeline, data: list[dict], errors, skipped=()
):
    """Write a checkpoint in which only ``extract`` finished.

    ``errors`` are recorded as failed cells, ``skipped`` as predicate skips.
    """
    config = _cp_config(tmp_path)
    manager = CheckpointManager(config)
    manager.save_step(
        data_identifier=derive_data_identifier(["idx"], len(data), data),
        category=DEFAULT_CATEGORY,
        step_name="extract",
        step_row_results=[
            {"value": None if i in errors or i in skipped else f"v{i}"} for i in range(len(data))
        ],
        total_rows=len(data),
        fields_dict=pipeline._collect_field_specs(),
        existing_completed=[],
        existing_results={},
        step_row_errors={i: {"type": "RuntimeError", "msg": "boom"} for i in errors} or None,
        step_row_skipped=sorted(skipped) or None,
    )
    return config


class TestCheckpointResume:
    def test_resume_blocks_dependents_of_a_checkpointed_failure(self, tmp_path: Path):
        """retry_failed(rows=[2]) re-runs only row 2 of extract; row 1's failure
        comes from the checkpoint and must still block the fresh dependents."""
        tracker = Tracker()
        pipeline = _chain(tracker)
        data = _rows()
        config = _checkpoint_extract_only(tmp_path, pipeline, data, errors={1, 2})

        result = pipeline.retry_failed(data, config=config, rows=[2])

        assert tracker.rows("extract") == [2]
        assert tracker.rows("verify") == [0, 2, 3]
        assert result.row_status["verify"].tolist() == ["ok", "skipped", "ok", "ok"]
        assert result.row_status["summarise"].tolist() == ["ok", "skipped", "ok", "ok"]

    def test_auto_resume_with_still_failing_upstream(self, tmp_path: Path):
        tracker = Tracker(failing={1})
        pipeline = _chain(tracker)
        data = _rows()
        config = _checkpoint_extract_only(tmp_path, pipeline, data, errors={1})

        result = pipeline.run(data, config=config)

        assert tracker.rows("extract") == [1]  # the failed cell is retried
        assert tracker.rows("verify") == [0, 2, 3]
        assert result.row_status["verify"].tolist() == ["ok", "skipped", "ok", "ok"]

    def test_checkpoint_records_upstream_skips(self, tmp_path: Path):
        tracker = Tracker(failing={1})
        _chain(tracker).run(_rows(), config=_cp_config(tmp_path))

        (cp_file,) = (tmp_path / "cp").glob("*_checkpoint.json")
        payload = json.loads(cp_file.read_text(encoding="utf-8"))
        assert payload["row_skipped"] == {"verify": [1], "summarise": [1]}

    # A recorded *skip* is never re-run on resume (only errors are), so the
    # dependent can only be blocked by the outcome seeded from the checkpoint.

    def test_run_resume_uses_checkpointed_skip(self, tmp_path: Path):
        tracker = Tracker()
        pipeline = _chain(tracker)
        data = _rows()
        config = _checkpoint_extract_only(tmp_path, pipeline, data, errors=(), skipped={1})

        result = pipeline.run(data, config=config)

        assert tracker.rows("extract") == []
        assert tracker.rows("verify") == [0, 2, 3]
        assert result.row_status["verify"].tolist() == ["ok", "skipped", "ok", "ok"]

    def test_enricher_resume_uses_checkpointed_skip(self, tmp_path: Path):
        tracker = Tracker()
        pipeline = _chain(tracker)
        data = _rows()
        config = _checkpoint_extract_only(tmp_path, pipeline, data, errors=(), skipped={1})

        out = Enricher(pipeline, config).run(pd.DataFrame(data))

        assert tracker.rows("extract") == []
        assert tracker.rows("verify") == [0, 2, 3]
        assert out.loc[1, "checked"] is None

    def test_blocked_retry_drops_stale_dependent_error(self, tmp_path: Path):
        """A dependent error recorded where its upstream also failed (an opted-in
        earlier run, or a pre-1.6 checkpoint) is dropped once the cell is blocked.
        The upstream error still holds the failure, so the checkpoint is kept."""
        tracker = Tracker(failing={1})

        def explode(ctx):
            tracker.record("verify", ctx.row["idx"])
            if ctx.prior_results.get("value") is None:
                raise RuntimeError("nothing to verify")
            return {"checked": "ok"}

        def pipeline(**kw) -> Pipeline:
            return Pipeline(
                [
                    FunctionStep("extract", _extract(tracker), fields=["value"]),
                    FunctionStep(
                        "verify", explode, fields=["checked"], depends_on=["extract"], **kw
                    ),
                ]
            )

        config = _cp_config(tmp_path)
        first = pipeline(run_on_upstream_error=True).run(_rows(), config=config)
        assert first.row_status.loc[1].tolist() == ["error", "error"]

        again = pipeline().retry_failed(_rows(), config=config)
        assert again.row_status.loc[1].tolist() == ["error", "skipped"]

        (cp_file,) = (tmp_path / "cp").glob("*_checkpoint.json")
        payload = json.loads(cp_file.read_text(encoding="utf-8"))
        assert set(payload["row_errors"]) == {"extract"}
        assert payload["row_skipped"] == {"verify": [1]}

        tracker.failing.clear()
        healed = pipeline().retry_failed(_rows(), config=config)
        assert healed.row_status.loc[1].tolist() == ["ok", "ok"]
        assert list((tmp_path / "cp").glob("*_checkpoint.json")) == []

    def test_stale_error_under_predicate_skipped_upstream_clears(self, tmp_path: Path):
        """With a predicate-skipped upstream there is no failure left: the stale
        dependent error is dropped and the checkpoint is removed."""
        tracker = Tracker()

        def explode(ctx):
            if ctx.prior_results.get("value") is None:
                raise RuntimeError("nothing to verify")
            return {"checked": "ok"}

        def pipeline(**kw) -> Pipeline:
            return Pipeline(
                [
                    FunctionStep(
                        "extract",
                        _extract(tracker),
                        fields=["value"],
                        run_if=lambda row, prior: row["idx"] != 1,
                    ),
                    FunctionStep(
                        "verify", explode, fields=["checked"], depends_on=["extract"], **kw
                    ),
                ]
            )

        config = _cp_config(tmp_path)
        first = pipeline(run_on_upstream_error=True).run(_rows(), config=config)
        assert first.row_status.loc[1].tolist() == ["skipped", "error"]

        again = pipeline().retry_failed(_rows(), config=config)
        assert again.row_status.loc[1].tolist() == ["skipped", "skipped"]
        assert list((tmp_path / "cp").glob("*_checkpoint.json")) == []

    def test_positional_only_callback_is_not_given_the_keyword(self):
        from accrue.pipeline.pipeline import _accepts_kwarg

        def positional(a, b, c, d, blocked_rows=None, /):
            pass

        def keyword(a, b, c, d, blocked_rows=None):
            pass

        assert not _accepts_kwarg(positional, "blocked_rows")
        assert _accepts_kwarg(keyword, "blocked_rows")

    def test_four_argument_step_callback_still_works(self):
        """execute()'s on_step_complete predates blocked_rows; old callbacks keep working."""
        import asyncio

        tracker = Tracker(failing={1})
        seen: list[tuple[str, set[int]]] = []

        def callback(name, results, errors, skipped):
            seen.append((name, set(skipped)))

        asyncio.run(
            _chain(tracker).execute(
                _rows(), all_fields={}, config=_config(), on_step_complete=callback
            )
        )
        assert seen == [("extract", set()), ("verify", {1}), ("summarise", {1})]


# --------------------------------------------------------------------------
# merge_runs — a blocked cell never votes
# --------------------------------------------------------------------------


class TestMergeRuns:
    def test_merge_unchanged_row_with_failed_upstream_is_excluded_from_vote(self):
        """merge_runs needs no change: the upstream error already excludes the row."""
        failing = Tracker(failing={1})
        clean = Tracker()
        df = pd.DataFrame({"idx": range(3)})
        runs = [
            _chain(failing).run(df, config=_config()),
            _chain(clean).run(df, config=_config()),
            _chain(Tracker()).run(df, config=_config()),
        ]
        merged = merge_runs(runs, fields=["checked", "summary"])

        assert merged.data.loc[1, "checked"] == "verify(v1)"
        assert merged.errored_rows == {1: [0]}
