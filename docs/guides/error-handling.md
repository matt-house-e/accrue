# Error Handling

Accrue provides two error modes, a structured exception hierarchy, and two layers of automatic retries. Pipelines are designed to return partial results rather than crash on the first failure.

## Error modes

### continue (default)

Collects errors and returns partial results. Rows that fail get `None` values for the step's fields; other rows are unaffected.

```python
from accrue import EnrichmentConfig

config = EnrichmentConfig(on_error="continue")
result = pipeline.run(data, config=config)
```

### raise

Fails fast on the first row error. Useful during development or when partial results are not acceptable.

```python
config = EnrichmentConfig(on_error="raise")
result = pipeline.run(data, config=config)  # Raises on first failure
```

## Reading errors from the result

```python
result = pipeline.run(data)

if result.has_errors:
    for err in result.errors:
        print(f"Row {err.row_index}, step '{err.step_name}': {err.error}")
        print(f"  Type: {err.error_type}")

print(f"Success rate: {result.success_rate:.1%}")
```

`result.errors` is a list of `RowError` dataclasses. Each contains:

- `row_index` -- the integer index of the failed row.
- `step_name` -- which step failed.
- `error` -- the original exception.
- `error_type` -- the exception class name (e.g. `"StepError"`).

`result.success_rate` is a float between 0.0 and 1.0 representing the fraction of rows without errors.

## Per-cell status: `result.row_status`

`result.errors` lists what failed in *this* pass. It doesn't tell a blank cell that failed apart from one a `run_if` predicate skipped, or from a step that really returned `None`. `result.row_status` does. It is a DataFrame with one column per step, in execution order, aligned to `result.data`'s index (a `RangeIndex` for `list[dict]` input):

```python
result.row_status
#    extract   verify
# 0       ok       ok
# 1    error  skipped
# 2       ok  skipped
```

| Value | Meaning |
|-------|---------|
| `"ok"` | The step produced values for this row: freshly, from the cache, or from the checkpoint. |
| `"error"` | The step raised after retries, or the checkpoint still records the cell as failed. |
| `"skipped"` | The step did not run on this row. Either a `run_if` / `skip_if` predicate skipped it (its fields hold their FieldSpec defaults, or `None`), or a step it depends on ended `"error"` or `"skipped"` on the row (its fields are `None`). See [below](#dependents-of-a-failed-cell-are-skipped). |

These are the same values as `row_complete.status` in the [run log](run-log.md). A cache hit is `"ok"`: where a value came from is a separate fact, reported by `RowCompleteEvent.from_cache` and `StepUsage.cache_hits`.

**Filter on the row, not the step.** A failure shows up as `"error"` only in the step that raised. Its dependents read `"skipped"`, or `"ok"` if they set `run_on_upstream_error=True` and did not raise. To get the rows without a failure:

```python
ok = ~result.row_status.eq("error").any(axis=1)
good = result.data[ok]
```

To export status next to the data, join it explicitly. `result.data` and `save()` never include it:

```python
result.data.join(result.row_status.add_prefix("status_")).to_csv("out.csv", index=False)
```

After [`retry_failed()`](caching.md#retrying-failed-cells), `row_status` still covers the whole dataset. Cells served from the checkpoint keep the outcome recorded for them. So a failure you left out with `rows=` / `steps=` reads `"error"` even though it is not in that pass's `result.errors`.

### Dependents of a failed cell are skipped

When a step errors on a row, every step that lists it in `depends_on` is skipped for that row. The same goes for a step that a predicate skipped. The skipped step is never called, so an `LLMStep` dependent does not make a paid call on missing inputs. Its fields are `None`, not FieldSpec defaults, because a default is the answer for "not applicable", not for "unknown". The cell reads `"skipped"` in `row_status` and in the run log. It is not added to `result.errors`: the error is reported once, by the step that raised.

The skip runs all the way down the chain. If `extract` fails on row 1, `verify` (which depends on `extract`) is skipped there, so `summarise` (which depends on `verify`) is skipped too. A step with no `depends_on` path to the failure still runs.

The check comes before the step's `run_if` / `skip_if` predicate and before the cache, so a blocked row is never read from or written to the cache. A failed cell is never cached either, so a rerun blocks the dependent again until the upstream succeeds. [`retry_failed()`](caching.md#retrying-failed-cells) re-runs the dependents of every cell it heals, so a healed upstream un-skips them.

**Opting out.** A step that wants to see the failure, such as a logger or a fallback, can run anyway:

```python
FunctionStep(
    "fallback",
    fn=use_backup_source,
    fields=["value"],
    depends_on=["extract"],
    run_on_upstream_error=True,  # runs on every row; failed upstream fields arrive as None
)
```

With `run_on_upstream_error=True` the step runs on every row and its `run_if` / `skip_if` predicate is evaluated as usual. It receives `None` for a failed step's fields, and the skip values (FieldSpec defaults or `None`) for a step a predicate skipped. If it succeeds, its cell reads `"ok"`, so its own dependents run. `LLMStep` takes the same argument. A custom `Step` can set a `run_on_upstream_error` attribute; without one it gets the default.

The rule works at the step level: accrue knows which steps a step depends on, not which fields it reads. A step that depends on two others is skipped when either of them failed on the row.

### Missing values stay `None`

A step's `None` stays `None` in `result.data`. On pandas 3, a column holding strings and `None` would otherwise be given the `str` dtype, which stores missing values as `NaN`. `NaN` is truthy, so `if row["flag"]:` would fire for every row that returned `None`. accrue builds such a column as `object`. That matches pandas 2 and the `list[dict]` path. Numeric columns still use `NaN` for missing values, so use `pd.isna()` there, never truthiness.

To re-run just those failed cells -- without paying again for the rows that worked -- see [`pipeline.retry_failed()`](caching.md#retrying-failed-cells). It needs `EnrichmentConfig(enable_checkpointing=True)` on the original run.

## Exception hierarchy

```
EnrichmentError (base)
├── FieldValidationError  -- invalid field specs
├── ConfigurationError    -- invalid configuration
├── StepError             -- step failed after retries
└── PipelineError         -- construction or execution failure
```

`RowError` is a dataclass (not an exception). It is collected in `result.errors` rather than raised.

### When each is raised

**FieldValidationError** -- at step construction time when field specs contain unknown keys, missing `prompt`, or invalid `type`/`enum` values.

**ConfigurationError** -- at config construction time when values are out of range.

**StepError** -- during execution when an LLM step exhausts all parse/validation retries or all API retries. Contains a `step_name` attribute.

**PipelineError** -- at construction time for duplicate step names, missing dependencies, or dependency cycles. Also raised at construction when `batch=True` and `grounding` are both set, or when `run_if` and `skip_if` are both set.

## Retry logic

Accrue has two independent retry layers:

### API retries (outer loop)

Handles transient provider errors: HTTP 429, 500, timeouts, and network failures.

- Controlled by `config.max_retries` (default: 3) and `config.retry_base_delay` (default: 1.0s).
- Uses exponential backoff with jitter: `base_delay * 2^attempt + random(0, 25%)`.
- Respects the provider's `Retry-After` header when present.

### Parse retries (inner loop)

Handles JSON parse errors and Pydantic validation failures. The error message is appended to the conversation so the LLM can self-correct.

- Controlled by `LLMStep(max_retries=2)` (step-level, default: 2).
- On each retry, the invalid response and the error are sent back to the model with a request to return valid JSON.

The two layers are nested: each API attempt gets up to `max_retries + 1` parse attempts.

Every attempt the provider reports usage for is in `result.cost`, whether its answer was used, retried or cut off, and whether or not the row ended in an error. An attempt with no reported usage, such as a timeout or an HTTP error, can't be counted.

## Importing exceptions

```python
from accrue import (
    EnrichmentError,
    FieldValidationError,
    StepError,
    PipelineError,
    RowError,
)
```

`ConfigurationError` is available from the exceptions module:

```python
from accrue.core.exceptions import ConfigurationError
```

## Gotchas

- In `"continue"` mode, failed rows still appear in `result.data` -- their enrichment fields are `None`. Check `result.has_errors` to detect partial results.
- `StepError` includes a `step_name` attribute. `EnrichmentError` (the base) includes optional `row_index` and `field` attributes for context.
- Hook errors (from `EnrichmentHooks`) are caught and logged separately. They never cause row failures or crash the pipeline.
- Parse retries reuse the same API connection. API retries reset the conversation and start fresh.
