"""Pipeline.plan() — a dry-run preview with cost extrapolation.

A plan answers "what will this pipeline do, and what will the full run cost?"
*before* you commit to spending on the whole dataset.  It introspects each
step's resolved prompt and JSON schema, runs a small capped sample (real
calls), and extrapolates the sample's token usage to the full row count.

Modelled on ``terraform plan`` / Claude Code's plan mode.  See issue #12.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..core.exceptions import RowError, _sanitize_secrets
from ..schemas.base import CostSummary, StepUsage


@dataclass
class StepPlan:
    """Preview of a single step within a :class:`PipelinePlan`.

    Attributes:
        name: Step name.
        kind: ``"llm"``, ``"function"``, or ``"other"`` (custom Step).
        depends_on: Names of upstream steps this one consumes.
        model: Model identifier (LLM steps only).
        system_prompt: The resolved system prompt (LLM steps only) — the
            static, cacheable half of the prompt: instructions plus field
            specifications.  Row data and prior results travel in the user
            message and are not shown here; see ``sample_rows`` for the input
            each step receives.
        response_format: The ``response_format`` the step will send — a JSON
            schema dict, or ``{"type": "json_object"}`` for freeform — (LLM
            steps only).
    """

    name: str
    kind: str
    depends_on: list[str] = field(default_factory=list)
    model: str | None = None
    system_prompt: str | None = None
    response_format: dict[str, Any] | None = None


@dataclass
class PipelinePlan:
    """A dry-run preview returned by :meth:`Pipeline.plan`.

    Carries the per-step prompts/schemas, the sample rows and their real
    (capped) outputs, the sample's measured cost, and the cost extrapolated
    to the full dataset.  Call :meth:`summary` for a human-readable preview.

    Check :attr:`unestimated_steps` before trusting ``estimated_cost``: an LLM
    step whose every sample row failed contributes zero tokens to it.
    """

    steps: list[StepPlan]
    sample_rows: list[dict[str, Any]]
    sample_outputs: list[dict[str, Any]]
    sample_errors: list[RowError]
    total_rows: int
    sample_size: int
    sample_cost: CostSummary
    estimated_cost: CostSummary

    @property
    def unestimated_steps(self) -> list[str]:
        """LLM steps with no estimate: no sample row succeeded and some failed.

        Such a step contributes zero tokens to ``estimated_cost``, which is
        not a real estimate.  The usual cause is a setup error that fails
        every row, such as a missing API key.  Rows served from the cache
        count as successes.  A step is listed whether its own rows failed or
        an upstream failure skipped them.
        """
        if not self.sample_errors:
            return []
        out = []
        for sp in self.steps:
            if sp.kind != "llm":
                continue
            usage = self.sample_cost.steps.get(sp.name)
            if usage is None or (usage.rows_processed == 0 and usage.cache_hits == 0):
                out.append(sp.name)
        return out

    def summary(self) -> str:
        """Render a human-readable preview — prompts, schemas, sample
        outputs, and estimated full-run cost.

        Returns the text so it's easy to test or log; print it to preview::

            print(pipeline.plan(df).summary())
        """
        lines: list[str] = []
        rule = "─" * 60
        lines.append("")
        lines.append(rule)
        lines.append(
            f"  Pipeline Plan — {len(self.steps)} step(s), "
            f"sampled {self.sample_size} of {self.total_rows} rows"
        )
        lines.append(rule)

        unestimated = self.unestimated_steps
        for name in unestimated:
            err = self._first_error(name)
            lines.append("")
            lines.append(f"  WARNING: every sample row failed for step '{name}'.")
            if err is not None:
                lines.append(f"    first error ({err.step_name}): {_error_text(err)}")
            lines.append("    There is no cost estimate for this step. Fix the error and re-plan.")

        # Per-step prompts + schemas
        for sp in self.steps:
            header = f"  • {sp.name}  [{sp.kind}"
            if sp.model:
                header += f": {sp.model}"
            header += "]"
            if sp.depends_on:
                header += f"  ← {', '.join(sp.depends_on)}"
            lines.append("")
            lines.append(header)
            if sp.response_format is not None:
                fields = _schema_fields(sp.response_format)
                if fields:
                    lines.append(f"      schema fields: {', '.join(fields)}")
                else:
                    lines.append("      schema: json_object (freeform)")
            if sp.system_prompt:
                lines.append("      system prompt:")
                for pl in _indent_block(sp.system_prompt, "        "):
                    lines.append(pl)

        # Sample outputs
        lines.append("")
        lines.append(f"  Sample outputs ({len(self.sample_outputs)} row(s)):")
        for row in self.sample_outputs:
            lines.append(f"    {row}")
        if self.sample_errors:
            lines.append(f"    {len(self.sample_errors)} sample row(s) errored")
            for name, count in self._error_counts().items():
                if name in unestimated:
                    continue
                lines.append(
                    f"    {name}: {count} of {self.sample_size} sample row(s) failed; "
                    "the estimate uses the rows with a known cost"
                )

        # Cost
        lines.append("")
        lines.append("  Cost")
        lines.append(
            f"    sample (measured):  {_fmt_tokens(self.sample_cost.total_tokens)} tokens"
            f"  ({self.sample_cost.total_prompt_tokens:,} in / "
            f"{self.sample_cost.total_completion_tokens:,} out)"
        )
        llm_steps = [sp.name for sp in self.steps if sp.kind == "llm"]
        if unestimated and len(unestimated) == len(llm_steps):
            lines.append("    full run (est.):    no estimate (every sample row failed)")
        else:
            excluded = f", excludes {', '.join(unestimated)}" if unestimated else ""
            lines.append(
                f"    full run (est.):    {_fmt_tokens(self.estimated_cost.total_tokens)} tokens"
                f"  ({self.estimated_cost.total_prompt_tokens:,} in / "
                f"{self.estimated_cost.total_completion_tokens:,} out{excluded})"
            )
        lines.append(
            "    estimate extrapolates measured sample tokens to "
            f"{self.total_rows} rows (cached rows excluded)."
        )
        lines.append(rule)
        lines.append("")
        return "\n".join(lines)

    def _error_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for err in self.sample_errors:
            counts[err.step_name] = counts.get(err.step_name, 0) + 1
        return counts

    def _first_error(self, step_name: str) -> RowError | None:
        """The step's own first error, else the first error upstream of it."""
        for err in self.sample_errors:
            if err.step_name == step_name:
                return err
        return self.sample_errors[0] if self.sample_errors else None


def _error_text(err: RowError) -> str:
    """One line of an error, secrets masked, for the summary."""
    text = _sanitize_secrets(f"{err.error_type}: {err.error}")
    first_line = text.splitlines()[0] if text else ""
    return first_line[:200]


def extrapolate_cost(
    sample_cost: CostSummary,
    total_rows: int,
    *,
    max_workers: int | None = None,
    shared_prefix_steps: frozenset[str] | set[str] = frozenset(),
) -> CostSummary:
    """Extrapolate a capped sample's token usage to the full dataset.

    Per step, the per-row token cost is computed over the rows that actually
    called the API (cache misses, or every processed row when caching is off) —
    cached sample rows incur no tokens, so counting them would understate the
    estimate — plus failed rows that were billed, then scaled to ``total_rows``.
    A step whose sample rows were all cached (or which uses no tokens, e.g. a
    FunctionStep) contributes zero, since re-running cached rows is free.

    Provider prompt-cache tokens are split differently for the steps in
    *shared_prefix_steps* (their system prompt is the same on every row) when
    *max_workers* is known; see :func:`_split_cache_tokens`.  Other steps scale
    their cache writes and reads linearly, like every other token count.
    """
    est = CostSummary()
    for name, usage in sample_cost.steps.items():
        # Rows that actually consumed tokens: cache misses when caching is on,
        # else every processed row (caching off reports misses as 0).
        executed = usage.cache_misses or usage.rows_processed - usage.cache_hits
        # Failed rows count too if they were billed, but not alone: a sample with
        # no success is unestimated.
        if usage.rows_processed > 0:
            executed += usage._billed_failed_rows
        if executed <= 0:
            scaled = StepUsage(model=usage.model, rows_processed=total_rows)
        else:
            factor = total_rows / executed
            total = round(usage.total_tokens * factor)
            cache_write = round(usage.cache_write_tokens * factor)
            cache_read = round(usage.cache_read_tokens * factor)
            if (
                name in shared_prefix_steps
                and max_workers is not None
                and usage.execution_mode != "batch"
                and usage.cache_write_tokens > 0
            ):
                linear = cache_write + cache_read
                cache_write, cache_read = _split_cache_tokens(
                    usage, executed, total_rows, max_workers
                )
                # total_tokens includes the cache tokens: swap the linear ones out.
                total += cache_write + cache_read - linear
            scaled = StepUsage(
                prompt_tokens=round(usage.prompt_tokens * factor),
                completion_tokens=round(usage.completion_tokens * factor),
                cache_write_tokens=cache_write,
                cache_read_tokens=cache_read,
                total_tokens=total,
                rows_processed=total_rows,
                cache_misses=total_rows,
                model=usage.model,
            )
        est.steps[name] = scaled
        est.total_prompt_tokens += scaled.prompt_tokens
        est.total_completion_tokens += scaled.completion_tokens
        est.total_cache_write_tokens += scaled.cache_write_tokens
        est.total_cache_read_tokens += scaled.cache_read_tokens
        est.total_tokens += scaled.total_tokens
    return est


def _split_cache_tokens(
    usage: StepUsage, executed: int, total_rows: int, max_workers: int
) -> tuple[int, int]:
    """Estimate a full run's cache writes and reads for a shared system prompt.

    A provider writes the cache when a call finds no entry and reads it after
    that.  Calls that start together, before any has returned, all write.  So
    the first wave of ``max_workers`` rows is counted as writes, and the rest
    as reads.  The sample shows how often writes recur after its own first wave
    (an entry expired, say); that share of the remaining rows is counted as
    writes too.  When every sample row after the first wave wrote, this comes
    to a write on every row, the same as scaling linearly.

    Each row is taken to pass the same number of tokens through the cache: the
    sample's writes plus reads over its executed rows.
    """
    per_row = (usage.cache_write_tokens + usage.cache_read_tokens) / executed
    sample_writers = usage.cache_write_tokens / per_row
    sample_wave = min(executed, max_workers)
    later = executed - sample_wave
    recur = max(0.0, sample_writers - sample_wave) / later if later else 0.0
    full_wave = min(total_rows, max_workers)
    writers = min(total_rows, full_wave + recur * (total_rows - full_wave))
    cache_write = round(writers * per_row)
    return cache_write, round(total_rows * per_row) - cache_write


def _schema_fields(response_format: dict[str, Any]) -> list[str]:
    """Pull the top-level property names out of a json_schema response_format."""
    schema = response_format.get("json_schema", {})
    props = schema.get("schema", {}).get("properties", {})
    return list(props.keys())


def _fmt_tokens(tokens: int) -> str:
    if tokens >= 1_000_000:
        return f"{tokens / 1_000_000:.1f}M"
    if tokens >= 1_000:
        return f"{tokens / 1_000:.1f}k"
    return str(tokens)


def _indent_block(text: str, indent: str, max_lines: int = 12) -> list[str]:
    """Indent a block of text, truncating very long prompts for the preview."""
    raw = text.splitlines()
    shown = raw[:max_lines]
    out = [f"{indent}{line}" for line in shown]
    if len(raw) > max_lines:
        out.append(f"{indent}… ({len(raw) - max_lines} more lines)")
    return out
