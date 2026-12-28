"""Pipeline — DAG-based, column-oriented step execution engine."""

from __future__ import annotations

import asyncio
import inspect
import time as _time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable

import pandas as pd
from tqdm.auto import tqdm

from ..core.config import EnrichmentConfig
from ..core.exceptions import PipelineError, RowError, StepError
from ..core.hooks import (
    EnrichmentHooks,
    PipelineEndEvent,
    PipelineStartEvent,
    RowCompleteEvent,
    StepEndEvent,
    StepStartEvent,
    _fire_hook,
)
from ..schemas.base import CostSummary, StepUsage, UsageInfo
from ..steps.base import Step, StepContext, StepResult
from ..steps.billing import collect_billed, sum_usage
from ..utils.logger import get_logger
from .plan import PipelinePlan

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Conditional step helpers
# ---------------------------------------------------------------------------


async def _evaluate_predicate(predicate: Callable, row: dict, prior_results: dict) -> bool:
    """Call a sync or async predicate, returning its bool result."""
    result = predicate(row, prior_results)
    if inspect.isawaitable(result):
        result = await result
    return bool(result)


def _make_attempt_emitter(
    hooks: EnrichmentHooks,
) -> Callable[[Any], Any] | None:
    """Build the per-attempt emitter a step calls once per provider attempt (#134).

    Returns an async callable that dispatches a
    :class:`~accrue.core.hooks.RowAttemptEvent` through ``on_row_attempt`` via
    the same ``_fire_hook`` path used for every other lifecycle event — or
    ``None`` when no ``on_row_attempt`` hook is registered, so the step's retry
    loop skips attempt bookkeeping entirely.  Awaited inline inside the step's
    ``run()`` (not a background task) so the attempt records for a row always
    land before its ``row_complete``.
    """
    if hooks.on_row_attempt is None:
        return None

    async def _emit(event: Any) -> None:
        await _fire_hook(hooks.on_row_attempt, event)

    return _emit


async def _should_skip_row(step: Any, row: dict, prior_results: dict) -> bool:
    """Evaluate run_if/skip_if on a step.  Returns True if row should be skipped."""
    run_if = getattr(step, "run_if", None)
    skip_if = getattr(step, "skip_if", None)
    if run_if is not None:
        return not await _evaluate_predicate(run_if, row, prior_results)
    if skip_if is not None:
        return await _evaluate_predicate(skip_if, row, prior_results)
    return False


def _build_skip_values(step: Any) -> dict[str, Any]:
    """Build default values for skipped rows using FieldSpec defaults where available."""
    field_specs = getattr(step, "_field_specs", {})
    values: dict[str, Any] = {}
    for field_name in step.fields:
        spec = field_specs.get(field_name)
        if spec is not None and "default" in spec.model_fields_set:
            values[field_name] = spec.default
        else:
            values[field_name] = None
    return values


#: Upstream outcomes that block a dependent cell (#167).
_BLOCKING_STATUSES = frozenset({"error", "skipped"})


def _upstream_blocked_rows(step: Any, row_status: dict[str, list[str]], num_rows: int) -> set[int]:
    """Rows where a step must not run because an upstream cell produced no value.

    A row is blocked when any step in ``step.depends_on`` ended ``"error"`` or
    ``"skipped"`` on it (#167): running the dependent there would feed it
    ``None`` inputs, and for an ``LLMStep`` that is a paid call on nothing.
    Blocking propagates, because a blocked cell reads ``"skipped"`` and so
    blocks its own dependents in turn.  A step with
    ``run_on_upstream_error=True`` opts out and gets an empty set.  An
    upstream with no recorded outcome counts as ``"ok"``.
    """
    if getattr(step, "run_on_upstream_error", False):
        return set()
    blocked: set[int] = set()
    for dep in step.depends_on:
        cells = row_status.get(dep)
        if not cells:
            continue
        blocked.update(i for i, cell in enumerate(cells[:num_rows]) if cell in _BLOCKING_STATUSES)
    return blocked


def _accepts_kwarg(fn: Callable, name: str) -> bool:
    """True when ``fn`` can be called with keyword argument ``name``."""
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return False
    return any(
        (p.name == name and p.kind is not inspect.Parameter.POSITIONAL_ONLY)
        or p.kind is inspect.Parameter.VAR_KEYWORD
        for p in params
    )


def _record_row_status(
    row_status: dict[str, list[str]],
    step_name: str,
    num_rows: int,
    *,
    ran: list[int] | None,
    errored: set[int],
    skipped: set[int],
) -> None:
    """Write the fresh outcome of the cells a step just executed into ``row_status``.

    ``ran`` is the row subset a retry re-executed (``None`` = every row);
    cells outside it keep whatever outcome ``row_status`` was seeded with.
    """
    cells = list(row_status.get(step_name) or ["ok"] * num_rows)
    for idx in range(num_rows) if ran is None else ran:
        if idx in errored:
            cells[idx] = "error"
        elif idx in skipped:
            cells[idx] = "skipped"
        else:
            cells[idx] = "ok"
    row_status[step_name] = cells


def _dataset_columns(data: pd.DataFrame | list[dict[str, Any]]) -> list[Any]:
    """Column names of a DataFrame, or the first row's keys for ``list[dict]``.

    Feeds :func:`~accrue.core.checkpoint.derive_data_identifier` so a run and
    its later ``retry_failed()`` land on the same checkpoint file.
    """
    if isinstance(data, pd.DataFrame):
        return list(data.columns)
    return list(data[0].keys()) if data else []


def _result_column(values: list[Any], index: pd.Index) -> pd.Series:
    """Build one enriched column, keeping a step's ``None`` as ``None``.

    pandas 3 infers its ``str`` dtype for a column of strings, and that dtype
    stores a missing value as ``NaN`` — so one row returning ``"x"`` turns
    every other row's ``None`` into ``NaN``, which is truthy.  pandas 2 keeps
    such a column as ``object`` with its ``None``s, and the ``list[dict]``
    path never coerces at all.  Falling back to ``object`` exactly when the
    ``str`` dtype would swallow a ``None`` makes the DataFrame output agree
    across pandas versions and with the list path.  Numeric columns keep
    their ``NaN`` (``[None, 3]`` is ``float64`` on both versions).
    """
    series = pd.Series(values, index=index)
    if isinstance(series.dtype, pd.StringDtype) and any(v is None for v in values):
        series = pd.Series(values, index=index, dtype=object)
    return series


def _list_rows_for_steps(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Match DataFrame missing values without changing output or checkpoint inputs."""
    # pd.isna returns an array for list and array cells. Leave containers intact.
    return [
        {
            key: None if pd.api.types.is_scalar(value) and pd.isna(value) else value
            for key, value in row.items()
        }
        for row in rows
    ]


def _has_value(value: Any) -> bool:
    """Whether an existing input cell counts as set under ``overwrite_fields=False``.

    ``None``, NaN/``pd.NA``/``NaT`` and the empty string count as unset, so a
    produced value fills them; anything else (including ``0``, ``False`` and
    empty containers) is kept.  This is the single rule both the DataFrame and
    the ``list[dict]`` result paths apply (#148).
    """
    if value is None:
        return False
    if isinstance(value, str):
        return value != ""
    if pd.api.types.is_scalar(value):
        return not pd.isna(value)
    return True


def _result_field_names(accumulated: list[dict[str, Any]]) -> list[str]:
    """Every non-internal field across all rows, in first-seen order."""
    field_names: list[str] = []
    seen: set[str] = set()
    for row in accumulated:
        for k in row:
            if not k.startswith("__") and k not in seen:
                seen.add(k)
                field_names.append(k)
    return field_names


def _merge_results_into_rows(
    rows: list[dict[str, Any]],
    accumulated: list[dict[str, Any]],
    *,
    overwrite_fields: bool,
) -> list[dict[str, Any]]:
    """Merge per-row accumulated results into copies of ``rows``.

    The ``list[dict]`` counterpart of :func:`_merge_results_into_df`, with the
    same semantics: every produced field is written to every row (``None``
    where a row's result lacks it), internal ``__`` fields are dropped, and
    with ``overwrite_fields=False`` an existing value that passes
    :func:`_has_value` wins over the produced one.  Input rows are not mutated.
    """
    field_names = _result_field_names(accumulated)
    merged_rows: list[dict[str, Any]] = []
    for row, row_result in zip(rows, accumulated):
        merged = dict(row)
        for f in field_names:
            if not overwrite_fields and f in merged and _has_value(merged[f]):
                continue
            merged[f] = row_result.get(f)
        merged_rows.append(merged)
    return merged_rows


def _merge_results_into_df(
    df: pd.DataFrame,
    accumulated: list[dict[str, Any]],
    *,
    overwrite_fields: bool,
) -> pd.DataFrame:
    """Merge per-row accumulated results into a copy of df, column-wise.

    accumulated: list of dicts, one per row, possibly missing keys.
    overwrite_fields: True => new value wins; False => an existing value that
                      passes :func:`_has_value` wins.
    Filters out keys starting with "__" (internal fields).
    Preserves df.index and untouched-column dtypes, and keeps a step's
    ``None`` as ``None`` in string columns (see :func:`_result_column`).

    Raises ValueError if df has duplicate column names.
    """
    # Detect duplicate column names upfront
    col_counts: dict[str, int] = {}
    for col in df.columns:
        col_counts[col] = col_counts.get(col, 0) + 1
    dups = [col for col, count in col_counts.items() if count > 1]
    if dups:
        raise ValueError(f"DataFrame contains duplicate column names: {dups}")

    field_names = _result_field_names(accumulated)
    if not field_names:
        return df.copy()

    # Build a new-columns dict[str, list], aligned to df.index
    n = len(df)
    new_cols: dict[str, list[Any]] = {f: [None] * n for f in field_names}
    for i, row_result in enumerate(accumulated):
        for k in field_names:
            if k in row_result:
                new_cols[k][i] = row_result[k]

    df_out = df.copy()
    for col in field_names:
        new_series = _result_column(new_cols[col], df.index)
        if col in df_out.columns and not overwrite_fields:
            existing = df_out[col]
            if existing.dtype == object:
                # Object cells can hold arrays or lists, which the vectorised
                # comparison cannot; _has_value() is the reference rule.
                keep = pd.Series([_has_value(v) for v in existing], index=df.index, dtype=bool)
            else:
                # Typed columns: the vectorised form of _has_value().
                keep = (existing.notna() & (existing != "")).fillna(False).astype(bool)
            df_out[col] = existing.where(keep, other=new_series)
        else:
            df_out[col] = new_series
    return df_out


@dataclass
class PipelineResult:
    """Result from Pipeline.run() / Pipeline.run_async().

    Attributes:
        data: Enriched DataFrame or list[dict] (matches input type).
        cost: Aggregated token usage across all steps and rows.
        errors: Per-row errors (empty if all rows succeeded).
        pipeline_elapsed_seconds: Wall time for the whole run, in seconds.
        step_elapsed_seconds: Per-step wall time keyed by step name.
        field_specs: Field-spec dicts collected from steps, used by
            :meth:`report` to drive heuristics (enum collapse, length
            anomaly, …).  Empty for FunctionStep-only pipelines.
        row_status: How every ``(step, row)`` cell ended — a DataFrame with
            one column per step (execution order), aligned to ``data``'s
            index (a ``RangeIndex`` for ``list[dict]`` input).  Values are
            ``"ok"`` (the step produced values, fresh or from cache or
            checkpoint), ``"error"`` (it raised, or the checkpoint still
            records it as failed), or ``"skipped"`` (``run_if`` /
            ``skip_if``, or a step it depends on ended ``"error"`` or
            ``"skipped"`` on that row; see ``run_on_upstream_error``).
            Covers the whole dataset, including after
            :meth:`Pipeline.retry_failed`.  A row holds a failure when any of
            its cells errored::

                ok = ~result.row_status.eq("error").any(axis=1)
    """

    data: pd.DataFrame | list[dict[str, Any]]
    cost: CostSummary = field(default_factory=CostSummary)
    errors: list[RowError] = field(default_factory=list)
    pipeline_elapsed_seconds: float = 0.0
    step_elapsed_seconds: dict[str, float] = field(default_factory=dict)
    field_specs: dict[str, dict[str, Any]] = field(default_factory=dict)
    row_status: pd.DataFrame = field(default_factory=pd.DataFrame)

    @property
    def success_rate(self) -> float:
        """Fraction of rows that completed without error."""
        total = len(self.data)
        if total == 0:
            return 1.0
        return 1.0 - len(self.errors) / total

    @property
    def has_errors(self) -> bool:
        """True if any rows produced errors during pipeline execution."""
        return len(self.errors) > 0

    def summary(self) -> str:
        """Return a formatted summary of the pipeline run."""
        DIM = "\033[2m"
        BOLD = "\033[1m"
        GREEN = "\033[32m"
        RED = "\033[31m"
        YELLOW = "\033[33m"
        CYAN = "\033[36m"
        RESET = "\033[0m"

        total = len(self.data)
        errors = len(self.errors)
        ok = total - errors

        lines: list[str] = []
        lines.append("")
        lines.append(f"{DIM}{'─' * 50}{RESET}")
        lines.append(f"{BOLD}  Pipeline Complete{RESET}")
        lines.append(f"{DIM}{'─' * 50}{RESET}")

        # Rows
        status_color = GREEN if errors == 0 else YELLOW
        lines.append(
            f"  {status_color}{BOLD}{ok}{RESET}/{total} rows enriched"
            + (f"  {RED}{errors} errors{RESET}" if errors else "")
        )

        # Per-step breakdown
        if self.cost.steps:
            lines.append("")
            for name, usage in self.cost.steps.items():
                mode = f" {DIM}(batch){RESET}" if usage.execution_mode == "batch" else ""
                cache_info = ""
                has_cache_tokens = usage.cache_write_tokens > 0 or usage.cache_read_tokens > 0
                if usage.cache_hits > 0 or has_cache_tokens:
                    pct = usage.cache_hit_rate * 100
                    cache_info = f"  {DIM}cache: {pct:.0f}%"
                    if has_cache_tokens:
                        cache_info += (
                            f"  {usage.cache_write_tokens:,} write / "
                            f"{usage.cache_read_tokens:,} read"
                        )
                    cache_info += RESET
                skip_info = ""
                if usage.rows_skipped > 0:
                    skip_info = f"  {DIM}skipped: {usage.rows_skipped}{RESET}"
                lines.append(
                    f"  {CYAN}{name}{RESET}  "
                    f"{DIM}{usage.model or 'cached'}{RESET}{mode}"
                    f"  {usage.rows_processed} rows"
                    f"{cache_info}{skip_info}"
                )

        # Tokens
        lines.append("")
        tokens = self.cost.total_tokens
        if tokens >= 1_000_000:
            token_str = f"{tokens / 1_000_000:.1f}M"
        elif tokens >= 1_000:
            token_str = f"{tokens / 1_000:.1f}k"
        else:
            token_str = str(tokens)
        lines.append(
            f"  {DIM}tokens:{RESET} {token_str} total  "
            f"{DIM}({self.cost.total_prompt_tokens:,} in / "
            f"{self.cost.total_completion_tokens:,} out / "
            f"{self.cost.total_cache_write_tokens:,} cache write / "
            f"{self.cost.total_cache_read_tokens:,} cache read){RESET}"
        )

        # Errors
        if self.errors:
            lines.append("")
            shown = self.errors[:5]
            for err in shown:
                lines.append(f"  {RED}✗{RESET} Row {err.row_index}: {err.error}")
            if errors > 5:
                lines.append(f"  {DIM}... and {errors - 5} more{RESET}")

        lines.append(f"{DIM}{'─' * 50}{RESET}")
        lines.append("")
        return "\n".join(lines)

    def report(
        self,
        output_format: str = "markdown",
        path: str | None = None,
        disable: list[str] | None = None,
    ) -> str:
        """Build a heuristic-driven run report — the kind you paste into Slack.

        Unlike :meth:`summary` (a terminal-friendly one-liner), ``report``
        runs each builtin heuristic over the result and headlines any
        suspicious patterns: enum collapse, numeric clipping, refusal
        phrases, retry storms, cache thrash, length anomalies, cost
        outliers.  Each finding names a probable cause and a suggested
        action — heuristics, not statistics.

        Args:
            output_format: ``"markdown"`` (default) or ``"html"``.  Markdown is
                pasteable into Slack/GitHub; HTML is a self-contained
                document for sharing or saving.
            path: If given, also write the rendered report to this path.
            disable: Heuristic codes to skip (e.g.
                ``["cache_thrash", "cost_outlier"]``).  Builtin codes:
                ``enum_collapse``, ``numeric_clipping``, ``length_anomaly``,
                ``retry_storm``, ``cache_thrash``, ``refusal_pattern``,
                ``cost_outlier``.

        Returns:
            The rendered report as a string.
        """
        from .report import ReportContext, render_html, render_markdown, run_heuristics

        ctx = ReportContext(
            data=self.data,
            cost=self.cost,
            errors=self.errors,
            field_specs=self.field_specs,
            pipeline_elapsed_seconds=self.pipeline_elapsed_seconds,
            step_elapsed_seconds=self.step_elapsed_seconds,
        )
        findings = run_heuristics(ctx, disable=disable)

        fmt = output_format.lower()
        if fmt == "markdown":
            text = render_markdown(ctx, findings)
        elif fmt == "html":
            text = render_html(ctx, findings)
        else:
            raise ValueError(
                f"Unknown report format {output_format!r}; expected 'markdown' or 'html'."
            )

        if path is not None:
            Path(path).write_text(text, encoding="utf-8")
        return text

    def save(self, path: str | Path) -> Path:
        """Persist the enriched data to disk, inferring format from the extension.

        Supported extensions: ``.csv``, ``.json``, ``.parquet``.  Parent
        directories are created if they don't exist.

        This is what ``Pipeline.run(..., output_file=...)`` calls internally,
        before ``run`` returns — so a crash in your own post-processing can't
        lose a completed (and already paid-for) run.  Calling it yourself is
        handy when you want to save conditionally or to multiple formats.

        Args:
            path: Destination file.  The suffix selects the writer
                (``.csv`` / ``.json`` / ``.parquet``).

        Returns:
            The :class:`~pathlib.Path` that was written.

        Raises:
            ValueError: If the extension isn't one of the supported formats.
            ImportError: If ``.parquet`` is requested but no parquet engine
                (e.g. pyarrow) is installed.
        """
        dest = Path(path)
        suffix = dest.suffix.lower()
        df = self.data if isinstance(self.data, pd.DataFrame) else pd.DataFrame(self.data)
        dest.parent.mkdir(parents=True, exist_ok=True)

        if suffix == ".csv":
            df.to_csv(dest, index=False)
        elif suffix == ".json":
            df.to_json(dest, orient="records", indent=2)
        elif suffix == ".parquet":
            try:
                df.to_parquet(dest, index=False)
            except ImportError as exc:
                raise ImportError(
                    "Writing .parquet requires a parquet engine; "
                    "install one with `pip install pyarrow`."
                ) from exc
        else:
            raise ValueError(
                f"Cannot infer output format from {dest.name!r}; "
                "expected a .csv, .json, or .parquet extension."
            )
        return dest


class Pipeline:
    """Orchestrates a DAG of steps with column-oriented execution.

    Construction validates: no duplicate step names, no missing
    dependencies, no cycles.  Execution runs steps level-by-level
    (topological order).  Steps within a level run in parallel;
    rows within a step run concurrently (bounded by semaphore).
    """

    def __init__(self, steps: list[Step]):
        """Build a pipeline from an ordered list of steps.

        Args:
            steps: Steps (LLMStep, FunctionStep, or any Step-protocol object)
                to execute.  Dependencies between steps are declared via each
                step's ``depends_on`` list; independent steps at the same
                topological level run in parallel.

        Raises:
            PipelineError: If step names are duplicated, a dependency references
                a step that doesn't exist, or the dependency graph contains a
                cycle.
        """
        self._steps = list(steps)
        self._step_map: dict[str, Step] = {}
        self._execution_levels: list[list[str]] = []
        self._validate_and_build()

    # -- public helpers --------------------------------------------------

    @property
    def step_names(self) -> list[str]:
        """All step names in execution order."""
        return [name for level in self._execution_levels for name in level]

    @property
    def execution_levels(self) -> list[list[str]]:
        """Topological execution levels (read-only copy)."""
        return [list(level) for level in self._execution_levels]

    def get_step(self, name: str) -> Step:
        """Look up a step by name.

        Args:
            name: The step name as passed to LLMStep/FunctionStep constructor.

        Returns:
            The Step instance.

        Raises:
            KeyError: If no step with the given name exists in this pipeline.
        """
        return self._step_map[name]

    # -- primary API -----------------------------------------------------

    def plan(
        self,
        data: pd.DataFrame | list[dict[str, Any]],
        sample_size: int = 3,
        config: EnrichmentConfig | None = None,
    ) -> PipelinePlan:
        """Preview what a run will do and estimate its cost — a dry run.

        Runs the pipeline over the first ``sample_size`` rows (real calls, but
        capped) and extrapolates the measured token usage to the full dataset,
        alongside each step's resolved prompt and JSON schema.  Use it to catch
        a mis-built prompt or an accidental \\$50 run before committing.

        Args:
            data: The full dataset (DataFrame or ``list[dict]``).  Only the
                first ``sample_size`` rows are actually executed.
            sample_size: Rows to run for the preview (clamped to the dataset
                size).
            config: Optional :class:`EnrichmentConfig` — the same one you'd
                pass to :meth:`run`, so the preview reflects your settings.

        Returns:
            A :class:`PipelinePlan`; call ``.summary()`` for a readable preview.
        """
        from ..steps.function import FunctionStep
        from ..steps.llm import LLMStep
        from .plan import StepPlan, extrapolate_cost

        # Normalize input to rows and count the full dataset.
        if isinstance(data, list):
            all_rows = data
        else:
            all_rows = data.astype(object).where(pd.notna(data), None).to_dict(orient="records")
        total_rows = len(all_rows)
        n = max(0, min(sample_size, total_rows))
        sample_rows = [dict(r) for r in all_rows[:n]]

        # Introspect each step's resolved prompt + schema (off the first row).
        first_row = sample_rows[0] if sample_rows else {}
        # Rows to check the system prompt over: the sample, and one more so a
        # one-row sample is still compared with something.
        prompt_rows = all_rows[: max(n, 2)]
        shared_prefix_steps: set[str] = set()
        step_plans: list[StepPlan] = []
        for name in self.step_names:
            step = self._step_map[name]
            depends_on = list(getattr(step, "depends_on", []) or [])
            if isinstance(step, LLMStep):
                # A system prompt that is the same on every row shares one
                # provider cache entry, so its cache writes are mostly one-off.
                systems = {step.row_independent_system(dict(r)) for r in prompt_rows}
                if len(systems) == 1:
                    shared_prefix_steps.add(name)
                ctx = StepContext(row=first_row, fields={}, prior_results={})
                step_plans.append(
                    StepPlan(
                        name=name,
                        kind="llm",
                        depends_on=depends_on,
                        model=step.model,
                        system_prompt=step._build_prompt(ctx).system,
                        response_format=step._build_response_format(),
                    )
                )
            else:
                kind = "function" if isinstance(step, FunctionStep) else "other"
                step_plans.append(StepPlan(name=name, kind=kind, depends_on=depends_on))

        # Run the capped sample (real calls) to get outputs + measured cost.
        # Checkpointing is forced off: a dry run over a slice of the data must
        # never write (or resume from) the real run's checkpoint.
        sample_config = config
        if sample_config is not None and sample_config.enable_checkpointing:
            sample_config = replace(sample_config, enable_checkpointing=False)
        sample_result = self.run(sample_rows, config=sample_config) if sample_rows else None
        if sample_result is not None:
            sample_outputs = list(sample_result.data)
            sample_cost = sample_result.cost
            sample_errors = sample_result.errors
        else:
            sample_outputs, sample_cost, sample_errors = [], CostSummary(), []

        return PipelinePlan(
            steps=step_plans,
            sample_rows=sample_rows,
            sample_outputs=sample_outputs,
            sample_errors=sample_errors,
            total_rows=total_rows,
            sample_size=n,
            sample_cost=sample_cost,
            estimated_cost=extrapolate_cost(
                sample_cost,
                total_rows,
                max_workers=(config or EnrichmentConfig()).max_workers,
                shared_prefix_steps=shared_prefix_steps,
            ),
        )

    def run(
        self,
        data: pd.DataFrame | list[dict[str, Any]],
        config: EnrichmentConfig | None = None,
        hooks: EnrichmentHooks | None = None,
        output_file: str | Path | None = None,
        confirm: bool = False,
        *,
        run_log: bool | str | Path = False,
        display_key: str | None = None,
        capture: str = "metadata",
    ) -> PipelineResult:
        """Synchronous entry point — the ONE way to use Accrue.

        Accepts a DataFrame or ``list[dict]``. Output type matches input type.

        If ``output_file`` is given, the enriched data is written to it (format
        inferred from the extension — ``.csv`` / ``.json`` / ``.parquet``) before
        ``run`` returns, so an error in your own post-processing can't lose a
        completed, paid-for run.  ``result.data`` is still returned in memory.

        If ``confirm=True``, a :meth:`plan` preview is printed first and you're
        prompted ``y/n`` before the full run proceeds; answering no raises
        ``RuntimeError`` without running the rest of the dataset.  If every
        sample row failed for an LLM step, the preview opens with a warning and
        the prompt says there is no estimate; the default is still no.

        If ``run_log`` is set, an append-only JSONL event stream describing the
        run is written — ``True`` for ``.accrue/runs/<run_id>.jsonl`` under the
        CWD, or a ``str`` / ``Path`` for an explicit file.  ``display_key``
        names the label column recorded in the log (defaults to the first
        string column).  See ``docs/guides/run-log.md`` for the contract.

        ``capture`` sets how much of each LLM attempt the run log persists:
        ``"metadata"`` (default) writes attempt metadata only; ``"prompts"``
        also writes the rendered prompt/response to a ``<run>.prompts.jsonl``
        sidecar (bodies are often PII, hence off by default); ``"full"``
        behaves as ``"prompts"`` today.

        Raises ``RuntimeError`` if called from inside a running event loop
        (use ``await pipeline.run_async(data)`` in that case).
        """
        if confirm:
            preview = self.plan(data, config=config)
            print(preview.summary())
            question = "Proceed with the full run? [y/N] "
            if preview.unestimated_steps:
                question = "The sample failed and there is no estimate. Proceed anyway? [y/N] "
            answer = input(question).strip().lower()
            if answer not in {"y", "yes"}:
                raise RuntimeError("Pipeline run aborted at confirmation prompt.")
        try:
            asyncio.get_running_loop()
            raise RuntimeError(
                "Pipeline.run() cannot be called from inside an async context. "
                "Use 'await pipeline.run_async(...)' instead."
            )
        except RuntimeError as exc:
            if "run_async" in str(exc):
                raise
        return asyncio.run(
            self.run_async(
                data,
                config,
                hooks=hooks,
                output_file=output_file,
                run_log=run_log,
                display_key=display_key,
                capture=capture,
            )
        )

    async def run_async(
        self,
        data: pd.DataFrame | list[dict[str, Any]],
        config: EnrichmentConfig | None = None,
        hooks: EnrichmentHooks | None = None,
        output_file: str | Path | None = None,
        *,
        run_log: bool | str | Path = False,
        display_key: str | None = None,
        capture: str = "metadata",
    ) -> PipelineResult:
        """Async entry point — ``await pipeline.run_async(data)``.

        Args:
            data: Input rows as a DataFrame or ``list[dict]``.  Output type
                matches the input type.
            config: Optional :class:`EnrichmentConfig` controlling concurrency,
                retries, caching, and progress display.  Defaults are sensible
                for most workloads.
            hooks: Optional :class:`EnrichmentHooks` for lifecycle callbacks
                (pipeline start/end, step start/end, row complete).
            output_file: If given, the enriched data is saved here (format
                inferred from the extension — ``.csv`` / ``.json`` /
                ``.parquet``) before this method returns, guarding a completed
                run against errors in downstream user code.  See
                :meth:`PipelineResult.save`.
            run_log: If set, write an append-only JSONL event stream for this
                run (schema v1, see ``docs/guides/run-log.md``).  ``True``
                writes to ``.accrue/runs/<run_id>.jsonl`` relative to the CWD;
                a ``str`` / ``Path`` names the file explicitly.  User ``hooks``
                still fire — the log's hooks are merged, not substituted.
            display_key: Label column recorded in the run log's
                ``pipeline_start`` record (for UIs).  Defaults to the first
                string/object column, else the first column, else null.
            capture: Run-log capture tier — ``"metadata"`` (default),
                ``"prompts"``, or ``"full"``.  Controls whether the rendered
                LLM prompt/response bodies are persisted to the run's
                ``<run>.prompts.jsonl`` sidecar.  See ``docs/guides/run-log.md``.

        Returns:
            A :class:`PipelineResult` containing the enriched data, aggregated
            cost/usage info, and any per-row errors.
        """
        return await self._run(
            data,
            config,
            hooks,
            output_file,
            run_log=run_log,
            display_key=display_key,
            capture=capture,
        )

    def retry_failed(
        self,
        data: pd.DataFrame | list[dict[str, Any]],
        config: EnrichmentConfig | None = None,
        hooks: EnrichmentHooks | None = None,
        output_file: str | Path | None = None,
        *,
        rows: list[int] | None = None,
        steps: list[str] | None = None,
        run_log: bool | str | Path = False,
        display_key: str | None = None,
        data_identifier: str | None = None,
    ) -> PipelineResult:
        """Re-run only the cells that failed last time — synchronous entry point.

        The "retry failed rows" button: everything that succeeded is served
        from the checkpoint without re-invoking a single step, so you pay for
        exactly the cells you are healing.

        Raises ``RuntimeError`` if called from inside a running event loop
        (use ``await pipeline.retry_failed_async(data)`` in that case).
        See :meth:`retry_failed_async` for the full argument reference.
        """
        try:
            asyncio.get_running_loop()
            raise RuntimeError(
                "Pipeline.retry_failed() cannot be called from inside an async context. "
                "Use 'await pipeline.retry_failed_async(...)' instead."
            )
        except RuntimeError as exc:
            if "retry_failed_async" in str(exc):
                raise
        return asyncio.run(
            self.retry_failed_async(
                data,
                config,
                hooks=hooks,
                output_file=output_file,
                rows=rows,
                steps=steps,
                run_log=run_log,
                display_key=display_key,
                data_identifier=data_identifier,
            )
        )

    async def retry_failed_async(
        self,
        data: pd.DataFrame | list[dict[str, Any]],
        config: EnrichmentConfig | None = None,
        hooks: EnrichmentHooks | None = None,
        output_file: str | Path | None = None,
        *,
        rows: list[int] | None = None,
        steps: list[str] | None = None,
        run_log: bool | str | Path = False,
        display_key: str | None = None,
        data_identifier: str | None = None,
    ) -> PipelineResult:
        """Re-run only the cells that failed last time — ``await`` entry point (#129).

        Reads the checkpoint the previous run left behind, re-executes the
        ``(step, row)`` cells it recorded as errored, and serves every cell
        that succeeded straight from the checkpoint — those steps are never
        re-invoked, so a 5-failure retry over 10,000 rows costs 5 calls.  Any
        step the previous run never *finished* still runs in full: without it
        there is no result to return.

        Requires ``EnrichmentConfig(enable_checkpointing=True)`` — the same
        config the original run used, so both resolve the same checkpoint file.

        Args:
            data: The same input rows the failed run used.  Its shape is
                validated against the checkpoint; a mismatch is refused.
            config: The run's :class:`EnrichmentConfig`.  Must have
                ``enable_checkpointing=True``.
            hooks: Optional :class:`EnrichmentHooks`, as for :meth:`run_async`.
            output_file: Optional destination for the healed data.
            rows: Restrict the retry to these row indices.  ``None`` (default)
                retries every failed row.  Failures left out stay recorded in
                the checkpoint for a later retry.
            steps: Restrict the retry to these step names.  ``None`` (default)
                retries failures in every step.
            run_log: Path of the failed run's log to append to.  The retry
                keeps that run's ``run_id`` and ``display_key`` and appends a
                ``retry_start`` … ``retry_end`` segment, so recovered cells
                arrive as ordinary ``row_complete`` records a dashboard can
                apply directly.  ``True`` (or a path with no existing log)
                starts a fresh log instead.
            display_key: Override the label column; defaults to the one
                recorded in the run log being appended to.
            data_identifier: Explicit checkpoint identifier, matching the one
                the original run used.  Defaults to the same shape-derived id
                (columns + row count).

        Returns:
            A :class:`PipelineResult` over the whole dataset — healed cells
            merged with the checkpointed ones.  ``errors`` holds the failures
            of *this* pass (a cell that fails again surfaces normally); prior
            failures excluded by ``rows`` / ``steps`` are not repeated there.

        Raises:
            PipelineError: If checkpointing is disabled, or no valid
                checkpoint exists for this dataset.
        """
        return await self._run(
            data,
            config,
            hooks,
            output_file,
            run_log=run_log,
            display_key=display_key,
            retry=True,
            rows=rows,
            steps=steps,
            data_identifier=data_identifier,
        )

    async def _run(
        self,
        data: pd.DataFrame | list[dict[str, Any]],
        config: EnrichmentConfig | None,
        hooks: EnrichmentHooks | None,
        output_file: str | Path | None,
        *,
        run_log: bool | str | Path,
        display_key: str | None,
        capture: str = "metadata",
        retry: bool = False,
        rows: list[int] | None = None,
        steps: list[str] | None = None,
        data_identifier: str | None = None,
    ) -> PipelineResult:
        """Shared implementation of :meth:`run_async` and :meth:`retry_failed_async`.

        The two differ only in how the run is seeded: a normal run starts from
        an auto-resume checkpoint (when checkpointing is on), a retry starts
        from the failed cells recorded in that checkpoint.
        """
        if capture not in ("metadata", "prompts", "full"):
            raise ValueError(f"capture must be 'metadata', 'prompts', or 'full', got {capture!r}.")
        config = config or EnrichmentConfig()

        # Collect field specs from steps
        all_fields = self._collect_field_specs()

        # Convert input to rows
        if isinstance(data, list):
            rows_data = data
            input_is_list = True
        else:
            rows_data = data.astype(object).where(pd.notna(data), None).to_dict(orient="records")
            input_is_list = False

        # Checkpoint session — seeds prior results and, for a retry, the set
        # of failed cells to re-execute (#129).
        session = None
        if retry or config.enable_checkpointing:
            session = self._open_checkpoint_session(
                data,
                rows_data,
                all_fields,
                config,
                data_identifier,
                retry=retry,
                rows=rows,
                steps=steps,
            )
        prior_step_results: dict[str, list[dict[str, Any]]] | None = None
        retry_cells: dict[str, list[int]] | None = None
        # Per-cell outcome, seeded with what the checkpoint recorded for the
        # steps it already holds; execute() overwrites the cells it runs.
        row_status: dict[str, list[str]] = {}
        if session is not None:
            prior_step_results = session.prior_step_results or None
            row_status = session.prior_row_status(len(rows_data))
            # Resolve the requested cells into the work this run will really
            # do — dropping what has no prior result, adding the downstream
            # cells a healed value invalidates — before anything reports on
            # it.  The run log records these cells, and the checkpoint's
            # write-back has to agree with them.
            retry_cells = (
                self._resolve_retry_map(
                    session.retry_cells, prior_step_results or {}, len(rows_data)
                )
                or None
            )
            if retry_cells:
                session.note_retried_cells(retry_cells)

        if run_log:
            from ..core.runlog import (
                JsonlRunLogger,
                _merge_hooks,
                default_display_key,
                new_run_id,
                read_run_context,
                resolve_run_log_path,
            )

            prev_run_id: str | None = None
            prev_display_key: str | None = None
            t_offset = 0.0
            if run_log is not True:
                # Read the context whenever the target file already exists —
                # not only on a retry.  ``t`` is a within-file ordering clock,
                # so a second run appended to the same log has to continue it
                # rather than restart at zero.
                prev_run_id, prev_display_key, t_offset = read_run_context(Path(run_log))

            appending = retry and prev_run_id is not None
            run_id = prev_run_id if appending else new_run_id()
            if display_key is not None:
                resolved_key = display_key
            elif appending:
                # The run being healed already decided this — including when
                # it decided "no display key".  Re-deriving one would key the
                # retry's rows differently from the rows above them.
                resolved_key = prev_display_key
            else:
                resolved_key = default_display_key(data)
            run_logger = JsonlRunLogger(
                resolve_run_log_path(run_log, run_id),
                run_id=run_id,
                display_key=resolved_key,
                pipeline=self,
                data=data,
                segment="retry" if appending else "run",
                t_offset=t_offset,
                retry_cells=retry_cells,
                capture=capture,
                config=config,
            )
            hooks = _merge_hooks(run_logger.hooks, hooks)
        hooks = hooks or EnrichmentHooks()

        # Set up cache manager
        cache_manager = None
        if config.enable_caching:
            from ..core.cache import CacheManager

            cache_manager = CacheManager(
                cache_dir=config.cache_dir,
                ttl=config.cache_ttl,
            )

        on_partial_checkpoint = None
        if session is not None and config.checkpoint_interval > 0:
            on_partial_checkpoint = session.on_partial_checkpoint

        # Fire on_pipeline_start
        await _fire_hook(
            hooks.on_pipeline_start,
            PipelineStartEvent(
                step_names=self.step_names,
                num_rows=len(rows_data),
                config=config,
            ),
        )

        pipeline_start = _time.monotonic()
        accumulated = None
        errors: list[RowError] = []
        cost = CostSummary()
        step_elapsed: dict[str, float] = {}

        try:
            # Execute
            accumulated, errors, cost, step_elapsed = await self.execute(
                rows=_list_rows_for_steps(rows_data) if input_is_list else rows_data,
                all_fields=all_fields,
                config=config,
                prior_step_results=prior_step_results,
                on_step_complete=session.on_step_complete if session else None,
                cache_manager=cache_manager,
                on_partial_checkpoint=on_partial_checkpoint,
                hooks=hooks,
                retry_cells=retry_cells,
                capture=capture,
                row_status=row_status,
            )
        finally:
            if cache_manager is not None:
                cache_manager.close()
            # Fire on_pipeline_end even on error
            elapsed = _time.monotonic() - pipeline_start
            await _fire_hook(
                hooks.on_pipeline_end,
                PipelineEndEvent(
                    num_rows=len(rows_data),
                    total_errors=len(errors),
                    cost=cost,
                    elapsed_seconds=elapsed,
                ),
            )

        # Keep the checkpoint while any cell is still failing — that is what
        # retry_failed() reads.  Clean it up once nothing is left to heal.
        if session is not None:
            session.finish()

        status_index = data.index if not input_is_list else pd.RangeIndex(len(rows_data))
        status_df = pd.DataFrame(
            {name: row_status[name] for name in self.step_names}, index=status_index
        )

        # Build output matching input type
        if input_is_list:
            result_rows = _merge_results_into_rows(
                rows_data, accumulated, overwrite_fields=config.overwrite_fields
            )
            result = PipelineResult(
                data=result_rows,
                cost=cost,
                errors=errors,
                pipeline_elapsed_seconds=elapsed,
                step_elapsed_seconds=step_elapsed,
                field_specs=all_fields,
                row_status=status_df,
            )
        else:
            df_out = self._build_result_df(data, accumulated, config)
            result = PipelineResult(
                data=df_out,
                cost=cost,
                errors=errors,
                pipeline_elapsed_seconds=elapsed,
                step_elapsed_seconds=step_elapsed,
                field_specs=all_fields,
                row_status=status_df,
            )

        # Persist before returning so downstream user errors can't lose a
        # completed run (see issue #10).
        if output_file is not None:
            result.save(output_file)
        return result

    def _open_checkpoint_session(
        self,
        data: pd.DataFrame | list[dict[str, Any]],
        rows_data: list[dict[str, Any]],
        all_fields: dict[str, dict[str, Any]],
        config: EnrichmentConfig,
        data_identifier: str | None,
        *,
        retry: bool,
        rows: list[int] | None,
        steps: list[str] | None,
    ) -> Any:
        """Open the checkpoint for this run — resuming, or selecting failed cells.

        Returns a :class:`~accrue.core.checkpoint.CheckpointSession`.  For a
        retry it raises :class:`PipelineError` rather than silently running
        the whole dataset when there is nothing to resume from.
        """
        from ..core.checkpoint import (
            DEFAULT_CATEGORY,
            CheckpointManager,
            CheckpointSession,
            derive_data_identifier,
        )

        if retry and not config.enable_checkpointing:
            raise PipelineError(
                "retry_failed() needs the checkpoint the failed run wrote. "
                "Pass the run's EnrichmentConfig(enable_checkpointing=True)."
            )

        if retry and steps is not None:
            unknown = [name for name in steps if name not in self._step_map]
            if unknown:
                raise PipelineError(
                    f"retry_failed(steps={steps!r}) names steps this pipeline does not "
                    f"have: {unknown}. Known steps: {self.step_names}."
                )

        num_rows = len(rows_data)
        manager = CheckpointManager(config)
        identifier = data_identifier or derive_data_identifier(
            _dataset_columns(data), num_rows, rows_data
        )
        validation = {
            "expected_total_rows": num_rows,
            "expected_fields": all_fields,
            "expected_steps": self.step_names,
        }

        failed_cells: dict[str, list[int]] | None = None
        if retry:
            resumed = manager.resume_failed(
                identifier, DEFAULT_CATEGORY, rows=rows, steps=steps, **validation
            )
            if resumed is None:
                raise PipelineError(
                    f"No usable checkpoint for '{identifier}' — nothing to retry. "
                    "The run may have completed without errors (the checkpoint is "
                    "removed once nothing is left to heal), or the data shape / "
                    "pipeline steps no longer match the saved run."
                )
            checkpoint, failed_cells = resumed
        else:
            checkpoint = manager.load(identifier, DEFAULT_CATEGORY, **validation)
            if checkpoint is not None:
                logger.info("Resuming from checkpoint: skipping %s", checkpoint.completed_steps)

        return CheckpointSession(
            manager,
            data_identifier=identifier,
            category=DEFAULT_CATEGORY,
            total_rows=num_rows,
            fields_dict=all_fields,
            checkpoint=checkpoint,
            retry_cells=failed_cells,
        )

    def runner(self, config: EnrichmentConfig | None = None) -> Any:
        """Create a reusable :class:`Enricher` runner for this pipeline.

        Use when you need repeated execution with checkpointing, or want to
        manage the runner lifecycle yourself (e.g. in a server context).

        Args:
            config: Optional :class:`EnrichmentConfig`.  Passed to the
                Enricher and used for every subsequent ``run()`` call.

        Returns:
            An :class:`Enricher` instance bound to this pipeline and config.
        """
        from ..core.enricher import Enricher

        return Enricher(pipeline=self, config=config)

    def clear_cache(self, step: str | None = None, cache_dir: str | None = None) -> int:
        """Delete cached step results from the SQLite cache.

        Args:
            step: If provided, only delete entries for this step name.
                If ``None``, delete all cached entries.
            cache_dir: Directory containing the cache database.  ``None``
                (the default) means ``EnrichmentConfig``'s default,
                ``$XDG_CACHE_HOME/accrue`` or ``~/.cache/accrue``.

        Returns:
            Number of cache entries deleted.
        """
        from ..core.cache import CacheManager

        if cache_dir is None:
            cache_dir = EnrichmentConfig().cache_dir
        mgr = CacheManager(cache_dir=cache_dir, ttl=0)
        try:
            return mgr.delete_step(step) if step else mgr.delete_all()
        finally:
            mgr.close()

    def _collect_field_specs(self) -> dict[str, dict[str, Any]]:
        """Collect field specs from all steps.

        LLMSteps with inline field specs (FieldSpec objects) contribute their
        specs serialised as dicts.  FunctionSteps and LLMSteps with list fields
        contribute empty specs.
        """
        all_fields: dict[str, dict[str, Any]] = {}
        for step in self._steps:
            # Check if step has inline field specs (_field_specs from dict fields)
            field_specs = getattr(step, "_field_specs", {})
            for field_name in step.fields:
                if field_name.startswith("__"):
                    continue
                if field_name in field_specs:
                    spec = field_specs[field_name]
                    # FieldSpec objects → dict; plain dicts pass through
                    if hasattr(spec, "model_dump"):
                        all_fields[field_name] = spec.model_dump(exclude_none=True)
                    else:
                        all_fields[field_name] = spec
                elif field_name not in all_fields:
                    all_fields[field_name] = {}
        return all_fields

    def _build_result_df(
        self,
        df: pd.DataFrame,
        accumulated: list[dict[str, Any]],
        config: EnrichmentConfig | None = None,
    ) -> pd.DataFrame:
        """Build result DataFrame from accumulated step outputs."""
        overwrite_fields = True
        if config is not None:
            overwrite_fields = config.overwrite_fields
        return _merge_results_into_df(df, accumulated, overwrite_fields=overwrite_fields)

    # -- validation & DAG build -----------------------------------------

    def _validate_and_build(self) -> None:
        names = [s.name for s in self._steps]

        # Duplicate names
        seen: set[str] = set()
        dupes: set[str] = set()
        for n in names:
            if n in seen:
                dupes.add(n)
            seen.add(n)
        if dupes:
            raise PipelineError(
                f"Duplicate step names: {dupes}. Each step must have a unique name."
            )

        self._step_map = {s.name: s for s in self._steps}

        # Missing dependencies
        for step in self._steps:
            for dep in step.depends_on:
                if dep not in self._step_map:
                    raise PipelineError(f"Step '{step.name}' depends on unknown step '{dep}'")

        self._execution_levels = self._topological_sort()

    def _topological_sort(self) -> list[list[str]]:
        """Kahn's algorithm returning grouped execution levels."""
        in_degree: dict[str, int] = {s.name: len(s.depends_on) for s in self._steps}

        # Reverse adjacency: step -> list of steps that depend on it
        dependents: dict[str, list[str]] = {s.name: [] for s in self._steps}
        for step in self._steps:
            for dep in step.depends_on:
                dependents[dep].append(step.name)

        current_level = [name for name, deg in in_degree.items() if deg == 0]
        if not current_level:
            step_names = list(in_degree.keys())
            raise PipelineError(
                f"Cycle detected: no steps without dependencies. "
                f"All steps have unresolved dependencies: {step_names}"
            )

        levels: list[list[str]] = []
        processed: set[str] = set()

        while current_level:
            levels.append(sorted(current_level))
            next_level: list[str] = []
            for name in current_level:
                processed.add(name)
                for dependent in dependents[name]:
                    in_degree[dependent] -= 1
                    if in_degree[dependent] == 0:
                        next_level.append(dependent)
            current_level = next_level

        if len(processed) != len(self._steps):
            remaining = {s.name for s in self._steps} - processed
            raise PipelineError(f"Cycle detected involving steps: {remaining}")

        return levels

    # -- execution -------------------------------------------------------

    def _resolve_retry_map(
        self,
        retry_cells: dict[str, list[int]] | None,
        prior_step_results: dict[str, list[dict[str, Any]]],
        num_rows: int,
    ) -> dict[str, list[int]]:
        """Turn requested failed cells into the cells a run will re-execute.

        Two things happen here:

        1. **Filtering.**  A cell is only meaningful for a step whose prior
           results we hold; a step with none runs in full anyway.  Row indices
           outside the dataset are dropped.
        2. **Cascade.**  Re-running a cell changes the value its dependents
           consumed.  Every downstream step of a retried step is re-run for
           the same rows, walked transitively through the DAG, so a healed
           upstream value is never left paired with the output a poisoned one
           produced.  Dependents with no prior results are skipped — they run
           in full regardless.

        Idempotent: resolving an already-resolved map returns it unchanged.
        """
        retry_map: dict[str, list[int]] = {}
        for step_name, indices in (retry_cells or {}).items():
            if step_name not in prior_step_results:
                continue
            selected = sorted({i for i in indices if 0 <= i < num_rows})
            if selected:
                retry_map[step_name] = selected
        if not retry_map:
            return retry_map

        dependents: dict[str, list[str]] = {step.name: [] for step in self._steps}
        for step in self._steps:
            for dep in step.depends_on:
                if dep in dependents:
                    dependents[dep].append(step.name)

        pending = [(name, set(indices)) for name, indices in retry_map.items()]
        while pending:
            name, indices = pending.pop()
            for dependent in dependents.get(name, []):
                if dependent not in prior_step_results:
                    continue  # not checkpointed — it re-runs in full
                current = set(retry_map.get(dependent, ()))
                widened = current | indices
                if widened != current:
                    retry_map[dependent] = sorted(widened)
                    pending.append((dependent, widened - current))
        return retry_map

    async def execute(
        self,
        rows: list[dict[str, Any]],
        all_fields: dict[str, dict[str, Any]],
        config: EnrichmentConfig | None = None,
        prior_step_results: dict[str, list[dict[str, Any]]] | None = None,
        on_step_complete: (
            Callable[[str, list[dict[str, Any]], list[RowError], set[int]], None] | None
        ) = None,
        cache_manager: Any = None,
        on_partial_checkpoint: Callable[[str, list[dict], int], None] | None = None,
        hooks: EnrichmentHooks | None = None,
        retry_cells: dict[str, list[int]] | None = None,
        capture: str = "metadata",
        row_status: dict[str, list[str]] | None = None,
    ) -> tuple[list[dict[str, Any]], list[RowError], CostSummary, dict[str, float]]:
        """Execute the pipeline across all rows (column-oriented).

        Args:
            rows: Row dicts (converted from DataFrame at the Enricher boundary).
            all_fields: field_name -> field_spec dict.
            config: Optional EnrichmentConfig.
            prior_step_results: Pre-populated results for checkpoint resume.
            on_step_complete: Sync callback fired after each step completes,
                with ``(step_name, step_row_results, step_row_errors,
                skipped_row_indices)``, plus ``blocked_rows=`` (the skipped
                rows an upstream failure or skip caused, #167) when the
                callback accepts that keyword.  Exceptions it raises are logged and
                the callback is dropped for the rest of the run — a failed
                checkpoint write must not discard work already paid for.
            cache_manager: Optional CacheManager for input-hash caching.
            on_partial_checkpoint: Callback(step_name, results, completed_count)
                fired every checkpoint_interval rows.
            hooks: Optional EnrichmentHooks for lifecycle events.
            retry_cells: Failed cells to re-run within steps that are already
                present in ``prior_step_results`` (``{step: [row_index, ...]}``,
                #129).  Listed steps re-execute only those row indices, *plus*
                the same rows of every downstream step that holds prior
                results — a healed value invalidates whatever consumed the
                broken one.  Every other row keeps its prior result without
                re-invocation.  Steps absent from ``prior_step_results`` run
                in full as usual.
            row_status: Optional in/out mapping of step name to per-row
                outcome (``"ok"`` / ``"error"`` / ``"skipped"``).  Seed it with
                the recorded outcome of checkpointed steps; every cell this
                call executes is overwritten with its fresh outcome, and a step
                with no seed starts as all ``"ok"``.  The seed also decides
                which rows a dependent of a checkpointed step skips (#167); a
                checkpointed step with no seed counts as ``"ok"`` everywhere.

        Returns:
            Tuple of (accumulated results, row errors, cost summary,
            step_elapsed_seconds dict).
        """
        hooks = hooks or EnrichmentHooks()
        step_elapsed: dict[str, float] = {}
        # Per-cell outcomes are always tracked: a step skips the rows its
        # upstream failed or skipped on (#167), which needs them even when
        # the caller does not ask for them back.
        if row_status is None:
            row_status = {}

        max_workers = config.max_workers if config is not None else 3
        on_error = config.on_error if config is not None else "continue"
        show_progress = config.enable_progress_bar if config is not None else True
        checkpoint_interval = config.checkpoint_interval if config is not None else 0

        semaphore = asyncio.Semaphore(max_workers)
        num_rows = len(rows)

        # Pre-populate step_values from checkpoint data
        step_values: dict[str, list[dict[str, Any]]] = {}
        if prior_step_results:
            step_values.update(prior_step_results)

        all_errors: list[RowError] = []
        step_usage_map: dict[str, StepUsage] = {}

        # Failed cells to re-run inside already-checkpointed steps (#129),
        # plus the downstream cells their healed values invalidate.
        retry_map = self._resolve_retry_map(retry_cells, step_values, num_rows)

        total_steps = sum(len(level) for level in self._execution_levels)
        step_bar = tqdm(
            total=total_steps,
            desc="Pipeline",
            unit="step",
            disable=not show_progress,
        )

        for level_idx, level in enumerate(self._execution_levels):
            # Execute steps not already in step_values (i.e. not resumed), plus
            # checkpointed steps holding failed cells this run is retrying.
            steps_to_run = [name for name in level if name not in step_values or name in retry_map]
            skipped = [name for name in level if name in step_values and name not in retry_map]

            # Advance bar for checkpointed/skipped steps
            if skipped:
                step_bar.update(len(skipped))

            if steps_to_run:
                step_bar.set_postfix(step=", ".join(steps_to_run))

                # Rows each step will actually process (all of them, unless
                # this step is only re-running a set of failed cells).
                step_row_counts = {
                    name: len(retry_map[name]) if name in retry_map else num_rows
                    for name in steps_to_run
                }

                # Fire on_step_start for each step in this level
                for step_name in steps_to_run:
                    is_batch = getattr(self._step_map[step_name], "is_batch_eligible", False)
                    await _fire_hook(
                        hooks.on_step_start,
                        StepStartEvent(
                            step_name=step_name,
                            num_rows=step_row_counts[step_name],
                            level=level_idx,
                            execution_mode="batch" if is_batch else "realtime",
                        ),
                    )

                # Rows each step skipped via run_if/skip_if, filled in as the
                # step runs.  The checkpoint needs them: a retried cell that
                # got skipped produced no result, so it is not healed.
                skipped_by_step: dict[str, set[int]] = {name: set() for name in steps_to_run}
                # Rows each step must not run on because a step it depends
                # on errored or was skipped there (#167).  Dependencies sit
                # in earlier levels, so their outcomes are already recorded.
                blocked_by_step: dict[str, set[int]] = {
                    name: _upstream_blocked_rows(self._step_map[name], row_status, num_rows)
                    for name in steps_to_run
                }

                level_coros = [
                    self._execute_step(
                        self._step_map[step_name],
                        rows,
                        all_fields,
                        config,
                        step_values,
                        semaphore,
                        num_rows,
                        on_error,
                        cache_manager=cache_manager,
                        checkpoint_interval=checkpoint_interval,
                        on_partial_checkpoint=on_partial_checkpoint,
                        hooks=hooks,
                        show_progress=show_progress,
                        max_workers=max_workers,
                        only_rows=retry_map.get(step_name),
                        seed_results=(
                            step_values.get(step_name) if step_name in retry_map else None
                        ),
                        skipped_rows=skipped_by_step[step_name],
                        blocked_rows=blocked_by_step[step_name],
                        capture=capture,
                    )
                    for step_name in steps_to_run
                ]
                gathered = await asyncio.gather(*level_coros, return_exceptions=True)

                # Surface the first exception (after siblings have been awaited)
                exceptions = [r for r in gathered if isinstance(r, BaseException)]
                if exceptions:
                    if len(exceptions) > 1:
                        for extra in exceptions[1:]:
                            logger.warning(
                                "Sibling step in same level also raised "
                                "(suppressed by primary): %s: %s",
                                type(extra).__name__,
                                extra,
                            )
                    raise exceptions[0]

                step_results_list = gathered

                errors_by_step: dict[str, list[RowError]] = {}
                for step_name, (step_errors, usage, elapsed_s) in zip(
                    steps_to_run, step_results_list
                ):
                    all_errors.extend(step_errors)
                    errors_by_step[step_name] = step_errors
                    step_elapsed[step_name] = elapsed_s
                    _record_row_status(
                        row_status,
                        step_name,
                        num_rows,
                        ran=retry_map.get(step_name),
                        errored={e.row_index for e in step_errors},
                        skipped=skipped_by_step[step_name],
                    )
                    if usage:
                        step_usage_map[step_name] = usage

                    # Fire on_step_end
                    await _fire_hook(
                        hooks.on_step_end,
                        StepEndEvent(
                            step_name=step_name,
                            num_rows=step_row_counts[step_name],
                            num_errors=len(step_errors),
                            usage=usage,
                            elapsed_seconds=elapsed_s,
                            execution_mode=usage.execution_mode if usage else "realtime",
                            batch_id=usage.batch_id if usage else None,
                            batch_ids=list(usage.batch_ids) if usage else [],
                        ),
                    )

                step_bar.update(len(steps_to_run))

                # Fire callback for each newly-executed step.  A checkpoint
                # write must never take the run down with it: the API spend
                # has already happened, so a failure here degrades to running
                # without checkpointing rather than raising.
                if on_step_complete is not None:
                    # A callback written before #167 takes four arguments;
                    # only pass the blocked rows to one that accepts them.
                    pass_blocked = _accepts_kwarg(on_step_complete, "blocked_rows")
                    for step_name in steps_to_run:
                        try:
                            extra: dict[str, Any] = {}
                            if pass_blocked:
                                extra["blocked_rows"] = (
                                    blocked_by_step[step_name] & skipped_by_step[step_name]
                                )
                            on_step_complete(
                                step_name,
                                step_values[step_name],
                                errors_by_step[step_name],
                                skipped_by_step[step_name],
                                **extra,
                            )
                        except Exception as exc:
                            logger.error(
                                "Checkpoint save failed after step '%s' (%s: %s) — "
                                "continuing without checkpointing; this run cannot be "
                                "resumed or retried.",
                                step_name,
                                type(exc).__name__,
                                exc,
                            )
                            on_step_complete = None
                            break

        step_bar.close()

        for name in self.step_names:
            row_status.setdefault(name, ["ok"] * num_rows)

        # Merge all step results in execution order
        accumulated: list[dict[str, Any]] = [{} for _ in range(num_rows)]
        for level in self._execution_levels:
            for step_name in level:
                for idx in range(num_rows):
                    accumulated[idx].update(step_values[step_name][idx])

        # Build cost summary
        cost = CostSummary(
            total_prompt_tokens=sum(s.prompt_tokens for s in step_usage_map.values()),
            total_completion_tokens=sum(s.completion_tokens for s in step_usage_map.values()),
            total_cache_write_tokens=sum(s.cache_write_tokens for s in step_usage_map.values()),
            total_cache_read_tokens=sum(s.cache_read_tokens for s in step_usage_map.values()),
            total_tokens=sum(s.total_tokens for s in step_usage_map.values()),
            steps=step_usage_map,
        )

        return accumulated, all_errors, cost, step_elapsed

    async def _execute_step(
        self,
        step: Step,
        rows: list[dict[str, Any]],
        all_fields: dict[str, dict[str, Any]],
        config: EnrichmentConfig | None,
        step_values: dict[str, list[dict[str, Any]]],
        semaphore: asyncio.Semaphore,
        num_rows: int,
        on_error: str = "continue",
        cache_manager: Any = None,
        checkpoint_interval: int = 0,
        on_partial_checkpoint: Callable | None = None,
        hooks: EnrichmentHooks | None = None,
        show_progress: bool = False,
        max_workers: int = 3,
        only_rows: list[int] | None = None,
        seed_results: list[dict[str, Any]] | None = None,
        skipped_rows: set[int] | None = None,
        blocked_rows: set[int] | None = None,
        capture: str = "metadata",
    ) -> tuple[list[RowError], StepUsage | None, float]:
        """Execute a single step across all rows concurrently.

        Args:
            step: The step instance to execute.
            rows: All input rows (original data).
            all_fields: Merged field specs from all pipeline steps.
            config: Optional EnrichmentConfig.
            step_values: Mutable mapping of step_name -> per-row results.
                This method writes its results into ``step_values[step.name]``.
            semaphore: Concurrency limiter (``max_workers``).
            num_rows: Total number of rows.
            on_error: ``"continue"`` (default) or ``"raise"``.
            cache_manager: Optional CacheManager for input-hash caching.
            checkpoint_interval: Save partial progress every N rows (0 = off).
            on_partial_checkpoint: Callback fired at each checkpoint interval.
            hooks: Optional EnrichmentHooks for row-level lifecycle events.
            only_rows: Restrict execution to these row indices (#129).  Rows
                outside the set are never invoked and keep their
                ``seed_results`` value.  ``None`` runs every row.
            seed_results: Prior per-row results to start from, used with
                ``only_rows`` so untouched rows keep their checkpointed value.
            skipped_rows: Mutable set the step records ``run_if``/``skip_if``
                skips into, so the caller can tell a skipped cell from an
                executed one.  Upstream-blocked rows are recorded here too.
            blocked_rows: Rows to skip because a step this one depends on
                errored or was skipped there (#167).  Checked before the
                predicate and the cache: the step is never invoked, its
                fields are ``None`` (not FieldSpec defaults), and the cell
                counts as skipped.

        Returns:
            Tuple of (row errors, aggregated StepUsage or None, elapsed seconds).

        Side effects:
            Populates ``step_values[step.name]`` with per-row result dicts.
        """
        # Dispatch to batch path if eligible
        if getattr(step, "is_batch_eligible", False):
            return await self._execute_step_batch(
                step=step,
                rows=rows,
                all_fields=all_fields,
                config=config,
                step_values=step_values,
                num_rows=num_rows,
                on_error=on_error,
                cache_manager=cache_manager,
                hooks=hooks,
                show_progress=show_progress,
                only_rows=only_rows,
                seed_results=seed_results,
                skipped_rows=skipped_rows,
                blocked_rows=blocked_rows,
                capture=capture,
            )

        from ..core.cache import _compute_step_cache_key

        hooks = hooks or EnrichmentHooks()
        step_start = _time.monotonic()

        # Per-attempt lifecycle emitter (#134): a step fires RowAttemptEvents
        # through this while it retries.  ``None`` when nothing listens, so the
        # step's run() short-circuits and a metadata run pays nothing.
        attempt_emitter = _make_attempt_emitter(hooks)

        # Slice fields for this step (internal __ fields won't be in all_fields — that's fine)
        step_fields = {f: all_fields[f] for f in step.fields if f in all_fields}

        target_rows = list(range(num_rows)) if only_rows is None else list(only_rows)
        if seed_results is not None:
            results: list[dict[str, Any]] = [dict(r) for r in seed_results]
        else:
            results = [{} for _ in range(num_rows)]
        errors: list[RowError] = []
        # Per row, every billed attempt it took, whether or not it ended in an answer.
        usage_by_row: dict[int, UsageInfo] = {}
        failed_rows: set[int] = set()

        cache_hits = 0
        cache_misses = 0
        rows_skipped = 0
        # Grounded rows whose response said whether a search ran, and those
        # where it said none did.
        grounded = getattr(step, "_grounding_config", None) is not None
        search_known = 0
        unsearched_rows: list[int] = []
        step_cache_enabled = cache_manager is not None and getattr(step, "cache", True)

        # Track per-row from_cache, skipped status, and wall-clock time (#128)
        row_from_cache: list[bool] = [False] * num_rows
        row_was_skipped: list[bool] = [False] * num_rows
        row_elapsed_ms: list[float | None] = [None] * num_rows
        row_usage: list[Any] = [None] * num_rows

        row_bar = tqdm(
            total=len(target_rows),
            desc=f"  {step.name}",
            unit="row",
            disable=not show_progress,
            leave=False,
        )

        async def process_row(idx: int) -> StepResult | BaseException:
            nonlocal cache_hits, cache_misses, rows_skipped
            async with semaphore:
                # Per-row wall clock, excluding queue/semaphore wait (#128)
                row_t0 = _time.monotonic()
                try:
                    # An upstream cell failed or was skipped: no inputs, no
                    # call (#167).  Ahead of the predicate, which would see
                    # the same missing values, and of the cache.
                    if blocked_rows and idx in blocked_rows:
                        rows_skipped += 1
                        row_was_skipped[idx] = True
                        if skipped_rows is not None:
                            skipped_rows.add(idx)
                        return StepResult(values={f: None for f in step.fields})

                    # Gather prior results from dependency steps
                    prior: dict[str, Any] = {}
                    for dep_name in step.depends_on:
                        if dep_name in step_values:
                            prior.update(step_values[dep_name][idx])

                    # Evaluate run_if/skip_if predicate
                    if await _should_skip_row(step, rows[idx], prior):
                        rows_skipped += 1
                        row_was_skipped[idx] = True
                        if skipped_rows is not None:
                            skipped_rows.add(idx)
                        return StepResult(values=_build_skip_values(step))

                    cache_key = None
                    if step_cache_enabled:
                        cache_key = _compute_step_cache_key(step, rows[idx], prior, step_fields)
                        cached = cache_manager.get(cache_key)
                        if cached is not None:
                            cache_hits += 1
                            row_from_cache[idx] = True
                            return StepResult(values=cached)

                    ctx = StepContext(
                        row=rows[idx],
                        fields=step_fields,
                        prior_results=prior,
                        config=config,
                        row_index=idx,
                        capture=capture,
                        on_attempt=attempt_emitter,
                    )

                    with collect_billed() as billed:
                        try:
                            result = await step.run(ctx)
                        except BaseException:
                            row_usage[idx] = sum_usage(billed)
                            raise
                    row_usage[idx] = getattr(result, "usage", None)

                    if step_cache_enabled:
                        cache_manager.set(cache_key, step.name, result.values)

                    if step_cache_enabled:
                        cache_misses += 1
                    return result
                finally:
                    row_elapsed_ms[idx] = (_time.monotonic() - row_t0) * 1000.0

        # ── Streaming worker pool ────────────────────────────────────────────
        # A fixed pool of `max_workers` worker tasks pulls row indices from a
        # bounded queue.  This bounds in-flight Task objects to O(max_workers)
        # regardless of num_rows, replacing the previous eager pattern that
        # created N tasks upfront.
        queue: asyncio.Queue[int | None] = asyncio.Queue(maxsize=max_workers * 2)
        completed_count = 0
        hook_tasks: list[asyncio.Task] = []
        # None signals a worker to exit; one sentinel per worker.
        raise_exc: BaseException | None = None
        partial_checkpoint_failed = False

        def _save_partial(count: int) -> None:
            """Persist partial progress, never letting a write failure kill the run."""
            nonlocal partial_checkpoint_failed
            if on_partial_checkpoint is None or partial_checkpoint_failed:
                return
            try:
                on_partial_checkpoint(step.name, results, count)
            except Exception as exc:
                partial_checkpoint_failed = True
                logger.error(
                    "Partial checkpoint failed in step '%s' (%s: %s) — continuing "
                    "without further partial saves for this step.",
                    step.name,
                    type(exc).__name__,
                    exc,
                )

        def _handle_row_result(
            idx: int,
            result_or_none: StepResult | None,
            exc: BaseException | None,
        ) -> None:
            """Process a completed row: record result/error, fire hook, update progress."""
            nonlocal completed_count, raise_exc, search_known

            if exc is not None:
                row_error = RowError(
                    row_index=idx,
                    step_name=step.name,
                    error=exc,
                )
                errors.append(row_error)
                failed_rows.add(idx)
                if row_usage[idx]:
                    usage_by_row[idx] = row_usage[idx]
                results[idx] = {f: None for f in step.fields}
                logger.warning(
                    "Row %d failed in step '%s': %s",
                    idx,
                    step.name,
                    exc,
                )

                # Fire on_row_complete as background task (non-blocking)
                if hooks.on_row_complete:
                    hook_tasks.append(
                        asyncio.create_task(
                            _fire_hook(
                                hooks.on_row_complete,
                                RowCompleteEvent(
                                    step_name=step.name,
                                    row_index=idx,
                                    values={f: None for f in step.fields},
                                    error=exc,
                                    from_cache=False,
                                    skipped=row_was_skipped[idx],
                                    usage=row_usage[idx],
                                    elapsed_ms=row_elapsed_ms[idx],
                                ),
                            )
                        )
                    )

                if on_error == "raise" and raise_exc is None:
                    raise_exc = exc
            else:
                assert result_or_none is not None
                results[idx] = result_or_none.values
                if result_or_none.usage:
                    usage_by_row[idx] = result_or_none.usage
                # Only grounded steps: a custom step's result may have no metadata.
                metadata = getattr(result_or_none, "metadata", None) if grounded else None
                searched = (metadata or {}).get("searched")
                if isinstance(searched, bool):
                    search_known += 1
                    if not searched:
                        unsearched_rows.append(idx)

                # Fire on_row_complete as background task (non-blocking)
                if hooks.on_row_complete:
                    hook_tasks.append(
                        asyncio.create_task(
                            _fire_hook(
                                hooks.on_row_complete,
                                RowCompleteEvent(
                                    step_name=step.name,
                                    row_index=idx,
                                    values=result_or_none.values,
                                    error=None,
                                    from_cache=row_from_cache[idx],
                                    skipped=row_was_skipped[idx],
                                    usage=result_or_none.usage,
                                    elapsed_ms=row_elapsed_ms[idx],
                                ),
                            )
                        )
                    )

            completed_count += 1
            row_bar.update(1)
            if checkpoint_interval > 0 and completed_count % checkpoint_interval == 0:
                _save_partial(completed_count)

        async def _worker() -> None:
            """Pull indices from the queue and process each row."""
            while True:
                idx = await queue.get()
                if idx is None:
                    # Sentinel: this worker should exit
                    queue.task_done()
                    return
                row_exc: BaseException | None = None
                try:
                    result = await process_row(idx)
                    _handle_row_result(idx, result, None)
                except asyncio.CancelledError:
                    # Propagate cancellation; still mark item done so the queue
                    # doesn't hang, then re-raise so the task is actually cancelled.
                    queue.task_done()
                    raise
                except BaseException as exc:
                    row_exc = exc
                    _handle_row_result(idx, None, exc)
                    queue.task_done()
                else:
                    queue.task_done()
                # Re-raise after task_done() so the queue stays consistent
                if row_exc is not None and on_error == "raise":
                    raise row_exc

        async def _produce_rows() -> None:
            """Feed row indices into the queue; stop early if raise_exc is set."""
            for i in target_rows:
                if raise_exc is not None:
                    break
                await queue.put(i)
            # One sentinel per worker so each exits after draining its share.
            for _ in range(max_workers):
                await queue.put(None)

        workers = [asyncio.create_task(_worker()) for _ in range(max_workers)]

        async def _cancel_and_drain() -> None:
            """Cancel all in-flight workers and drain; also drain hook tasks."""
            for w in workers:
                if not w.done():
                    w.cancel()
            await asyncio.gather(*workers, return_exceptions=True)
            if hook_tasks:
                await asyncio.gather(*hook_tasks, return_exceptions=True)

        producer_task = asyncio.create_task(_produce_rows())

        _row_error_to_raise: BaseException | None = None
        try:
            # Wait for all workers; collect results to detect on_error="raise" exceptions.
            worker_results = await asyncio.gather(*workers, return_exceptions=True)

            # Ensure the producer is done (it should be once all sentinels are consumed).
            producer_task.cancel()
            await asyncio.gather(producer_task, return_exceptions=True)

            # Check for worker exceptions (on_error="raise" path)
            for wr in worker_results:
                if isinstance(wr, BaseException) and not isinstance(wr, asyncio.CancelledError):
                    _row_error_to_raise = wr
                    break

            # Normal completion (or on_error="raise" path): drain hook tasks
            if hook_tasks:
                await asyncio.gather(*hook_tasks, return_exceptions=True)

        except (asyncio.CancelledError, KeyboardInterrupt):
            # External cancellation — cancel producer + workers, drain all
            producer_task.cancel()
            await asyncio.gather(producer_task, return_exceptions=True)
            await _cancel_and_drain()
            # Persist whatever was accumulated so resume works
            step_values[step.name] = results
            if completed_count > 0:
                _save_partial(completed_count)
            raise

        # Re-raise row error outside the try/except so it is not caught above
        if _row_error_to_raise is not None:
            step_values[step.name] = results
            raise _row_error_to_raise

        row_bar.close()

        step_values[step.name] = results

        if unsearched_rows:
            unsearched_rows.sort()
            shown = ", ".join(map(str, unsearched_rows[:10]))
            logger.warning(
                "Step '%s': %d of %d grounded rows show no sign of a web search, so those "
                "answers may come from the model's own knowledge (row index %s%s).",
                step.name,
                len(unsearched_rows),
                search_known,
                shown,
                ", ..." if len(unsearched_rows) > 10 else "",
            )

        # Aggregate usage for this step
        step_usage: StepUsage | None = None
        usage_list = list(usage_by_row.values())
        if usage_list or cache_hits > 0 or cache_misses > 0 or rows_skipped > 0:
            billed_failed_rows = len(failed_rows & usage_by_row.keys())
            # rows_processed: when caching is active, count via cache stats
            # (FunctionSteps don't emit usage, so len(usage_list) would be 0)
            if step_cache_enabled:
                rows_processed = cache_hits + cache_misses
            else:
                rows_processed = len(usage_list) - billed_failed_rows

            step_usage = StepUsage(
                prompt_tokens=sum(u.prompt_tokens for u in usage_list),
                completion_tokens=sum(u.completion_tokens for u in usage_list),
                cache_write_tokens=sum(u.cache_write_tokens for u in usage_list),
                cache_read_tokens=sum(u.cache_read_tokens for u in usage_list),
                total_tokens=sum(u.total_tokens for u in usage_list),
                rows_processed=rows_processed,
                rows_skipped=rows_skipped,
                model=usage_list[0].model if usage_list else "",
                cache_hits=cache_hits,
                cache_misses=cache_misses,
            )
            step_usage._billed_failed_rows = billed_failed_rows

        elapsed = _time.monotonic() - step_start
        return errors, step_usage, elapsed

    async def _execute_step_batch(
        self,
        step: Step,
        rows: list[dict[str, Any]],
        all_fields: dict[str, dict[str, Any]],
        config: EnrichmentConfig | None,
        step_values: dict[str, list[dict[str, Any]]],
        num_rows: int,
        on_error: str = "continue",
        cache_manager: Any = None,
        hooks: EnrichmentHooks | None = None,
        show_progress: bool = False,
        only_rows: list[int] | None = None,
        seed_results: list[dict[str, Any]] | None = None,
        skipped_rows: set[int] | None = None,
        blocked_rows: set[int] | None = None,
        capture: str = "metadata",
    ) -> tuple[list[RowError], StepUsage | None, float]:
        """Execute a batch-eligible LLMStep via the provider Batch API.

        ``only_rows`` / ``seed_results`` restrict the batch to a set of failed
        cells on a retry run (#129), and ``blocked_rows`` keeps rows whose
        upstream failed or was skipped out of the batch (#167), exactly as
        in :meth:`_execute_step`.

        Flow:
          1. Classify rows: skipped / cached / uncached
          2. Build BatchRequests from uncached rows
          3. Auto-chunk and submit batches
          4. Poll until complete (with KeyboardInterrupt cancel)
          5. Parse responses, cache results
          6. Realtime fallback for failed rows
          7. Merge and fire hooks
        """
        import json as _json

        from ..core.cache import _compute_step_cache_key
        from ..steps.providers.base import BatchRequest
        from ..steps.providers.documents import documents_error
        from ..steps.providers.limits import (
            chunk_by_size,
            client_limit,
            estimate_request_bytes,
            oversize_error,
        )

        hooks = hooks or EnrichmentHooks()
        step_start = _time.monotonic()

        # Attempt emitter for the realtime fallback path (#134); the batch API
        # itself has no per-attempt retry loop to instrument.
        attempt_emitter = _make_attempt_emitter(hooks)

        step_fields = {f: all_fields[f] for f in step.fields if f in all_fields}

        target_rows = list(range(num_rows)) if only_rows is None else list(only_rows)
        if seed_results is not None:
            results: list[dict[str, Any]] = [dict(r) for r in seed_results]
        else:
            results = [{} for _ in range(num_rows)]
        errors: list[RowError] = []
        usage_list: list[UsageInfo] = []

        cache_hits = 0
        cache_misses = 0
        rows_skipped = 0
        step_cache_enabled = cache_manager is not None and getattr(step, "cache", True)

        row_from_cache: list[bool] = [False] * num_rows
        row_was_skipped: list[bool] = [False] * num_rows

        # Resolve batch config
        poll_interval = 60.0
        batch_timeout = 86400.0
        batch_max_requests = 50000
        batch_max_bytes: int | None = None
        if config is not None:
            poll_interval = config.batch_poll_interval
            batch_timeout = config.batch_timeout
            batch_max_requests = config.batch_max_requests
            batch_max_bytes = config.batch_max_bytes

        # Get the batch-capable client
        client = step._resolve_client()

        # Provider size limits: a batch item is a Messages request, so
        # the per-request cap applies to it as well as the per-batch cap.
        request_limit = client_limit(client, "max_request_bytes")
        if batch_max_bytes is None:
            batch_max_bytes = client_limit(client, "max_batch_bytes")

        row_bar = tqdm(
            total=len(target_rows),
            desc=f"  {step.name} (batch)",
            unit="row",
            disable=not show_progress,
            leave=False,
        )

        # ── Phase 1: Classify rows ─────────────────────────────────────
        uncached_indices: list[int] = []
        # Cache keys for uncached rows (indexed by row idx)
        cache_keys: dict[int, str | None] = {}

        for idx in target_rows:
            # Upstream failed or was skipped on this row: leave it out of the
            # batch entirely (#167).
            if blocked_rows and idx in blocked_rows:
                rows_skipped += 1
                row_was_skipped[idx] = True
                if skipped_rows is not None:
                    skipped_rows.add(idx)
                results[idx] = {f: None for f in step.fields}
                row_bar.update(1)
                continue

            # Gather prior results
            prior: dict[str, Any] = {}
            for dep_name in step.depends_on:
                if dep_name in step_values:
                    prior.update(step_values[dep_name][idx])

            # Evaluate predicates
            if await _should_skip_row(step, rows[idx], prior):
                rows_skipped += 1
                row_was_skipped[idx] = True
                if skipped_rows is not None:
                    skipped_rows.add(idx)
                results[idx] = _build_skip_values(step)
                row_bar.update(1)
                continue

            # Cache check
            cache_key = None
            if step_cache_enabled:
                try:
                    cache_key = _compute_step_cache_key(step, rows[idx], prior, step_fields)
                except StepError:
                    # An unreadable attachment (#153): leave the row uncached so
                    # Phase 2 records it as this row's error, not the step's.
                    cache_key = None
                if cache_key is not None:
                    cached = cache_manager.get(cache_key)
                    if cached is not None:
                        cache_hits += 1
                        row_from_cache[idx] = True
                        results[idx] = cached
                        row_bar.update(1)
                        continue

            cache_keys[idx] = cache_key
            uncached_indices.append(idx)

        # If all rows are cached or skipped, no batch needed
        if not uncached_indices:
            row_bar.close()
            step_values[step.name] = results

            step_usage = None
            if cache_hits > 0 or rows_skipped > 0:
                step_usage = StepUsage(
                    rows_processed=cache_hits,
                    rows_skipped=rows_skipped,
                    cache_hits=cache_hits,
                    cache_misses=0,
                    execution_mode="batch",
                )

            # Fire hooks for cached/skipped rows as background tasks, then drain
            hook_tasks_cached: list[asyncio.Task] = []
            for idx in target_rows:
                if hooks.on_row_complete:
                    hook_tasks_cached.append(
                        asyncio.create_task(
                            _fire_hook(
                                hooks.on_row_complete,
                                RowCompleteEvent(
                                    step_name=step.name,
                                    row_index=idx,
                                    values=results[idx],
                                    error=None,
                                    from_cache=row_from_cache[idx],
                                    skipped=row_was_skipped[idx],
                                ),
                            )
                        )
                    )
            if hook_tasks_cached:
                await asyncio.gather(*hook_tasks_cached, return_exceptions=True)

            elapsed = _time.monotonic() - step_start
            return errors, step_usage, elapsed

        # ── Phase 2: Build batch requests ──────────────────────────────
        # Each request's size is estimated once and used for both the
        # per-request preflight and byte-aware chunking.  An oversize row
        # fails here on its own — it never reaches a batch it would sink.
        batch_requests: list[BatchRequest] = []
        request_sizes: list[int] = []
        # Rows that fail before submission: unbuildable request (#153) or
        # over the request/batch size limit (#159).
        request_failed: set[int] = set()
        for idx in uncached_indices:
            prior: dict[str, Any] = {}
            for dep_name in step.depends_on:
                if dep_name in step_values:
                    prior.update(step_values[dep_name][idx])

            ctx = StepContext(
                row=rows[idx],
                fields=step_fields,
                prior_results=prior,
                config=config,
            )
            try:
                messages, call_kwargs = step.build_messages(ctx)
            except StepError as exc:
                # A row whose request cannot be built (e.g. an unreadable
                # attachment, #153) fails alone, before anything is submitted,
                # instead of aborting the whole step.
                logger.warning("Row %d failed in step '%s': %s", idx, step.name, exc)
                errors.append(RowError(row_index=idx, step_name=step.name, error=exc))
                results[idx] = {f: None for f in step.fields}
                request_failed.add(idx)
                row_bar.update(1)
                if on_error == "raise":
                    step_values[step.name] = results
                    row_bar.close()
                    raise
                continue
            size = estimate_request_bytes(messages, **call_kwargs)
            limit_hit = documents_error(
                client, messages, call_kwargs["model"], step_name=step.name, row_index=idx
            )
            if limit_hit is not None:
                pass
            elif request_limit is not None and size > request_limit:
                limit_hit = oversize_error(step.name, size, request_limit, scope="request")
            elif batch_max_bytes is not None and size > batch_max_bytes:
                limit_hit = oversize_error(step.name, size, batch_max_bytes, scope="batch")
            if limit_hit is not None:
                logger.warning("Step '%s' row %d: %s", step.name, idx, limit_hit)
                errors.append(RowError(row_index=idx, step_name=step.name, error=limit_hit))
                results[idx] = {f: None for f in step.fields}
                request_failed.add(idx)
                row_bar.update(1)
                if on_error == "raise":
                    step_values[step.name] = results
                    row_bar.close()
                    raise limit_hit
                continue
            request_sizes.append(size)
            batch_requests.append(
                BatchRequest(
                    custom_id=f"row-{idx}",
                    messages=messages,
                    model=call_kwargs["model"],
                    temperature=call_kwargs["temperature"],
                    max_tokens=call_kwargs["max_tokens"],
                    response_format=call_kwargs["response_format"],
                    tools=call_kwargs.get("tools"),
                    provider_kwargs=call_kwargs.get("provider_kwargs"),
                )
            )

        if request_failed:
            uncached_indices = [i for i in uncached_indices if i not in request_failed]

        logger.info(
            "Step '%s': batch mode — %d uncached, %d cached, %d skipped",
            step.name,
            len(uncached_indices),
            cache_hits,
            rows_skipped,
        )

        # ── Phase 3: Auto-chunk and submit ─────────────────────────────
        chunks = chunk_by_size(
            batch_requests,
            request_sizes,
            max_count=batch_max_requests,
            max_bytes=batch_max_bytes,
        )
        if len(chunks) > 1:
            logger.info(
                "Step '%s': auto-chunking %d requests into %d batches "
                "(max %d requests / %s bytes per batch)",
                step.name,
                len(batch_requests),
                len(chunks),
                batch_max_requests,
                f"{batch_max_bytes:,}" if batch_max_bytes is not None else "unlimited",
            )

        batch_ids: list[str] = []
        try:
            for chunk in chunks:
                bid = await client.submit_batch(
                    chunk,
                    metadata={"step": step.name, "pipeline": "accrue"},
                )
                batch_ids.append(bid)
                logger.info(
                    "Step '%s': submitted batch %s (%d requests)", step.name, bid, len(chunk)
                )
        except Exception:
            # Best-effort cancel of already-submitted batches before propagating
            if batch_ids:
                cancel_results = await asyncio.gather(
                    *(client.cancel_batch(bid) for bid in batch_ids),
                    return_exceptions=True,
                )
                failures = [
                    (bid, r)
                    for bid, r in zip(batch_ids, cancel_results)
                    if isinstance(r, BaseException)
                ]
                if failures:
                    logger.warning(
                        "Failed to cancel %d orphaned batch(es) after submit failure; "
                        "these may still be billable: %s",
                        len(failures),
                        [(bid, type(err).__name__) for bid, err in failures],
                    )
            raise

        # ── Phase 4: Poll (with KeyboardInterrupt handling) ────────────
        from ..steps.providers.base import BatchResult

        all_responses: dict[str, Any] = {}
        all_failed: list[str] = []
        all_errors_map: dict[str, str] = {}
        primary_batch_id = batch_ids[0] if batch_ids else ""

        row_bar.set_description(f"  {step.name} (batch: polling)")

        try:
            for bid in batch_ids:
                batch_result: BatchResult = await client.poll_batch(
                    bid,
                    poll_interval=poll_interval,
                    timeout=batch_timeout,
                )
                all_responses.update(batch_result.responses)
                all_failed.extend(batch_result.failed_ids)
                all_errors_map.update(batch_result.errors)
        except (KeyboardInterrupt, asyncio.CancelledError):
            logger.warning(
                "KeyboardInterrupt — cancelling %d batch(es): %s",
                len(batch_ids),
                batch_ids,
            )
            for bid in batch_ids:
                await client.cancel_batch(bid)
            raise

        # ── Phase 5: Parse results and cache ───────────────────────────
        retry_indices: list[int] = []
        succeeded = 0
        # usage_list has an entry for a row's batch attempt and another for its realtime
        # fallback, so answered rows are counted apart from it.
        rows_with_usage = 0
        billed_failed_rows = 0

        for idx in uncached_indices:
            custom_id = f"row-{idx}"
            if custom_id in all_responses:
                response = all_responses[custom_id]
                # Billed whether or not the answer is usable.
                billed = getattr(response, "usage", None)
                try:
                    step_result = step.parse_response(response)
                    billed = step_result.usage
                    results[idx] = step_result.values

                    # Cache store
                    if step_cache_enabled and cache_keys.get(idx):
                        cache_manager.set(cache_keys[idx], step.name, step_result.values)
                    cache_misses += 1
                    succeeded += 1
                    if billed:
                        rows_with_usage += 1
                    row_bar.update(1)
                except (_json.JSONDecodeError, Exception) as exc:
                    logger.warning(
                        "Step '%s' batch parse failed for row %d: %s", step.name, idx, exc
                    )
                    retry_indices.append(idx)
                if billed:
                    usage_list.append(billed)
            else:
                error_msg = all_errors_map.get(custom_id, "batch request failed")
                logger.warning("Step '%s' batch row %d failed: %s", step.name, idx, error_msg)
                retry_indices.append(idx)

        logger.info(
            "Step '%s': batch complete — %d/%d succeeded, %d to retry",
            step.name,
            succeeded,
            len(uncached_indices),
            len(retry_indices),
        )

        # ── Phase 6: Realtime fallback for failed rows ─────────────────
        for idx in retry_indices:
            prior: dict[str, Any] = {}
            for dep_name in step.depends_on:
                if dep_name in step_values:
                    prior.update(step_values[dep_name][idx])

            ctx = StepContext(
                row=rows[idx],
                fields=step_fields,
                prior_results=prior,
                config=config,
                row_index=idx,
                capture=capture,
                on_attempt=attempt_emitter,
            )

            step_result = None
            try:
                with collect_billed() as realtime_billed:
                    step_result = await step.run(ctx)
                results[idx] = step_result.values
                if step_result.usage:
                    usage_list.append(step_result.usage)
                    rows_with_usage += 1

                if step_cache_enabled and cache_keys.get(idx):
                    cache_manager.set(cache_keys[idx], step.name, step_result.values)
                cache_misses += 1
                row_bar.update(1)
            except Exception as exc:
                row_error = RowError(
                    row_index=idx,
                    step_name=step.name,
                    error=exc,
                )
                errors.append(row_error)
                if step_result is None:
                    billed = sum_usage(realtime_billed)
                    if billed:
                        usage_list.append(billed)
                else:
                    billed = step_result.usage  # in usage_list already
                # A response here means the batch attempt was billed.
                if billed or getattr(all_responses.get(f"row-{idx}"), "usage", None):
                    billed_failed_rows += 1
                results[idx] = {f: None for f in step.fields}
                row_bar.update(1)

                if on_error == "raise":
                    step_values[step.name] = results
                    row_bar.close()
                    raise exc

        row_bar.close()

        # ── Phase 7: Merge and finalize ────────────────────────────────
        step_values[step.name] = results

        # Fire hooks for all rows as background tasks, then drain.
        # usage/elapsed_ms stay None in batch mode — the provider reports
        # usage per batch, not per row completion; per-row plumbing is
        # deferred (#128).
        hook_tasks_batch: list[asyncio.Task] = []
        for idx in target_rows:
            if hooks.on_row_complete:
                error_obj = next((e.error for e in errors if e.row_index == idx), None)
                hook_tasks_batch.append(
                    asyncio.create_task(
                        _fire_hook(
                            hooks.on_row_complete,
                            RowCompleteEvent(
                                step_name=step.name,
                                row_index=idx,
                                values=results[idx],
                                error=error_obj,
                                from_cache=row_from_cache[idx],
                                skipped=row_was_skipped[idx],
                            ),
                        )
                    )
                )
        if hook_tasks_batch:
            await asyncio.gather(*hook_tasks_batch, return_exceptions=True)

        # Build step usage
        step_usage: StepUsage | None = None
        if usage_list or cache_hits > 0 or cache_misses > 0 or rows_skipped > 0:
            if step_cache_enabled:
                rows_processed = cache_hits + cache_misses
            else:
                rows_processed = rows_with_usage

            step_usage = StepUsage(
                prompt_tokens=sum(u.prompt_tokens for u in usage_list),
                completion_tokens=sum(u.completion_tokens for u in usage_list),
                cache_write_tokens=sum(u.cache_write_tokens for u in usage_list),
                cache_read_tokens=sum(u.cache_read_tokens for u in usage_list),
                total_tokens=sum(u.total_tokens for u in usage_list),
                rows_processed=rows_processed,
                rows_skipped=rows_skipped,
                model=usage_list[0].model if usage_list else "",
                cache_hits=cache_hits,
                cache_misses=cache_misses,
                execution_mode="batch",
                batch_id=primary_batch_id,
                batch_ids=list(batch_ids),
            )
            step_usage._billed_failed_rows = billed_failed_rows

        elapsed = _time.monotonic() - step_start
        return errors, step_usage, elapsed
