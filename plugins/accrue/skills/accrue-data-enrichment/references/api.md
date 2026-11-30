# Accrue API Reference

Written for `accrue>=1.9`. Signatures drift between releases, so check the installed package before relying on any line here:

```bash
python -c "import accrue; print(accrue.__version__); print(sorted(accrue.__all__))"
python -c "import accrue; help(accrue.Pipeline.run)"
python -c "import accrue; help(accrue.LLMStep.__init__)"
```

The project's full reference is `docs/reference/api.md` in the accrue repo.

## Imports

```python
from accrue import (
    Pipeline, LLMStep, FunctionStep, EnrichmentConfig,   # build and run
    PipelineResult, CostSummary, RowError,               # results
    FieldSpec, GroundingConfig, Document, StepContext,   # inputs
    EnrichmentHooks, web_search, compare, merge_runs, describe_from_specs,
)
from accrue.providers import AnthropicClient, GoogleClient, OpenAIClient
```

## Pipeline

```python
Pipeline(steps: list[Step])
```

Validates on construction: unique step names, every `depends_on` exists, no cycles. Steps at the same DAG level run in parallel.

### `run()`

```python
pipeline.run(
    data: pd.DataFrame | list[dict],
    config: EnrichmentConfig | None = None,
    hooks: EnrichmentHooks | None = None,
    output_file: str | Path | None = None,   # .csv / .json / .parquet, written before run() returns
    confirm: bool = False,                   # print plan() and ask y/n first
    *,
    run_log: bool | str | Path = False,      # True → .accrue/runs/<run_id>.jsonl under the CWD
    display_key: str | None = None,          # row label column in the run log
    capture: str = "metadata",               # "prompts" also logs prompt/response bodies (often PII)
) -> PipelineResult
```

- `data` is a DataFrame or `list[dict]`, never a file path. Output type matches input type.
- Sync wrapper around `run_async()`. Inside a running event loop (Jupyter, FastAPI) use `await pipeline.run_async(...)` (same arguments except `confirm`).

### `plan()`: cost estimate

```python
plan = pipeline.plan(data, sample_size=3, config=config)   # -> PipelinePlan
print(plan.summary())
```

Runs the first `sample_size` rows for real (paid), then extrapolates their tokens to the full row count. Batch steps submit a real batch, gated steps are extrapolated as if every row passes, and rows already cached count as zero. `plan.estimated_cost` and `plan.sample_cost` are `CostSummary` objects (tokens, not dollars). `plan.steps` is a list of `StepPlan` (`name`, `kind`, `model`, `system_prompt`, `response_format`). Checkpointing is off for the sample, so it never touches the real run's checkpoint.

### `retry_failed()`: heal only the failed cells

```python
config = EnrichmentConfig(enable_checkpointing=True)
result = pipeline.run(data, config=config)
if result.has_errors:
    result = pipeline.retry_failed(data, config=config)   # same data, same config
```

Keyword-only filters: `rows=[...]`, `steps=[...]`, `run_log=` (append to the failed run's log), `data_identifier=`. Cells that succeeded are served from the checkpoint; healed cells re-run their dependents for those rows. Raises `PipelineError` if checkpointing is off or no checkpoint matches. Async form: `retry_failed_async()`.

### Other members

- `pipeline.clear_cache(step=None)`: delete cached results (one step, or all). Returns the count. Pass `cache_dir=` if the run used a custom one.
- `pipeline.step_names`, `pipeline.execution_levels`, `pipeline.get_step(name)`.

## PipelineResult

| Member | Meaning |
|--------|---------|
| `data` | Enriched DataFrame or `list[dict]` (matches the input) |
| `cost` | `CostSummary` of tokens |
| `errors` | `list[RowError]` (`row_index`, `step_name`, `error`, `error_type`) from this pass |
| `row_status` | DataFrame, one column per step, values `"ok"` / `"error"` / `"skipped"` |
| `success_rate`, `has_errors` | Properties |
| `pipeline_elapsed_seconds`, `step_elapsed_seconds` | Timing |
| `summary()` | Short text summary |
| `report(output_format="markdown", path=None, disable=None)` | Heuristic run report: enum collapse, numeric clipping, length anomalies, retry storms, cache thrash, refusal patterns, cost outliers. `"html"` also works |
| `save(path)` | Write `.csv` / `.json` / `.parquet` |

```python
failed = result.row_status.eq("error").any(axis=1)
print(f"{failed.sum()} of {len(failed)} rows had a failure")
```

### CostSummary

Token counts only: `total_prompt_tokens`, `total_completion_tokens`, `total_tokens`, `total_cache_write_tokens`, `total_cache_read_tokens`, and `steps: dict[str, StepUsage]`. Each `StepUsage` has `model`, `prompt_tokens`, `completion_tokens`, `cache_read_tokens`, `cache_write_tokens`, `rows_processed`, `rows_skipped`, `cache_hits`, `cache_misses`, `execution_mode`, `batch_ids`. `prompt_tokens` excludes the cache tokens, so price all four token fields to get dollars.

## LLMStep

```python
LLMStep(
    name: str,
    fields: list[str] | dict[str, str | dict],
    depends_on: list[str] | None = None,
    model: str = "gpt-6-luna",                # claude-* → Anthropic, gemini-* → Google, else OpenAI
    temperature: float | None = None,         # falls back to config.temperature (0.2); not sent where the model rejects it
    max_tokens: int | None = None,            # falls back to config.max_tokens (16000; 4000 on 1.9.1 and earlier)
    system_prompt: str | None = None,         # replaces the generated system prompt entirely
    system_prompt_header: str | None = None,  # adds a Context section to the generated prompt
    api_key: str | None = None,
    base_url: str | None = None,              # OpenAI-compatible endpoint (Ollama, Groq, ...)
    client: LLMClient | None = None,          # pre-configured client; overrides api_key/base_url
    schema: type[BaseModel] = EnrichmentResult,
    max_retries: int = 2,                     # parse/validation retries per call
    cache: bool = True,
    structured_outputs: bool | None = None,   # None = auto-detect
    grounding: bool | dict | GroundingConfig | None = None,
    sources_field: str | None = "sources",    # citations field when grounded; None to drop
    run_if: Callable | None = None,           # (row, prior_results) -> bool
    skip_if: Callable | None = None,          # mutually exclusive with run_if
    batch: bool = False,                      # provider batch API; not with grounding
    provider_kwargs: dict | None = None,      # merged into the API call; part of the cache key
    attachments: str | None = None,           # column holding Document / path / bytes / list
    run_on_upstream_error: bool = False,      # run even if a depends_on step failed on this row
    outside_knowledge: bool = True,           # False: told to answer only from the row, not a guarantee (after 1.8.0)
)
```

### Prompt tiers

1. **Default**: generated from the field specs, with row data in a `<row_data>` block of the user message. Columns are not referenced by name in prompts; the model sees the whole row.
2. **`system_prompt_header`**: domain context injected into the generated prompt. Use this most of the time.
3. **`system_prompt`**: replaces the generated prompt. You must tell the model to return JSON with the field names. `system_prompt_header` is ignored when this is set.

### Structured outputs

With dict field specs, OpenAI, Anthropic and Gemini get a strict JSON schema built from the specs (enums enforced by the decoder). `list[str]` fields, `base_url` gateways and unknown clients get `json_object`. Grounding on Google turns the strict schema off for that step (accrue still validates the parsed answer, so an off-list enum value is retried and then fails the row); OpenAI and Anthropic keep it.

In accrue 1.7.0 and earlier, every field in the generated schema is required and not nullable (later releases make a field with `"default": None` nullable and put `__` fields in the schema): `String` is a string, `Number` a number, an `enum` one of its members. A model cannot return null for them, whatever the prompt says. For a value that may be absent, use a custom `schema=` with `X | None` (next section), an enum member such as `"Unknown"`, or for free text a refusal phrase plus `"default": None` (see [FieldSpec](#fieldspec)). `__` internal fields are left out of the generated schema, so an `LLMStep` that must write one needs `structured_outputs=False`.

### Custom `schema=`

A Pydantic model validates each response. With `structured_outputs=True` it is also sent as the strict schema. This is how to get nullable fields (`int | None`) and nested objects. The decoder reads each property's description, so copy the spec prompts in:

```python
from pydantic import BaseModel
from accrue import LLMStep, describe_from_specs

class Company(BaseModel):
    industry: str
    employees: int | None

specs = {"industry": "Primary industry", "employees": "Estimated headcount, or null"}
LLMStep("firmo", fields=specs, model="claude-haiku-5-5",
        schema=describe_from_specs(Company, specs), structured_outputs=True)
```

## FunctionStep

```python
FunctionStep(
    name: str,
    fn: Callable,                 # fn(ctx: StepContext) -> dict, sync or async
    fields: list[str],            # names only; output keys not listed are dropped
    depends_on: list[str] | None = None,
    cache: bool = True,
    cache_version: str | None = None,   # bump when fn's logic changes
    run_if: Callable | None = None,
    skip_if: Callable | None = None,
    run_on_upstream_error: bool = False,
)
```

`fn` takes **one argument**, a `StepContext`. Sync functions run in a thread.

### StepContext

Frozen dataclass: `row` (the input row), `prior_results` (merged outputs of the `depends_on` steps for this row, `__` fields included), `fields` (this step's field specs), `config`, `row_index`.

## EnrichmentConfig

```python
EnrichmentConfig(
    max_tokens=16000, temperature=0.2, max_workers=10,
    overwrite_fields=False,            # keep existing non-empty values in the input
    max_retries=3, retry_base_delay=1.0,
    on_error="continue",               # or "raise"
    log_level="INFO", enable_progress_bar=True,
    enable_checkpointing=False,
    checkpoint_dir=...,                # default ~/.local/state/accrue (or $XDG_STATE_HOME/accrue)
    auto_resume=True, checkpoint_interval=0,
    enable_caching=True,               # on by default
    cache_ttl=3600,                    # seconds; 0 = never expire
    cache_dir=...,                     # default ~/.cache/accrue (or $XDG_CACHE_HOME/accrue)
    batch_poll_interval=60.0, batch_timeout=86400.0,
    batch_max_requests=50000,
    batch_max_bytes=None,              # None = the client's limit (Anthropic 256 MB, OpenAI 200 MB)
)
```

Presets: `EnrichmentConfig.for_development()`, `for_production()`, `for_server()`, `for_batch()`.

Caching needs both `config.enable_caching` and the step's `cache` (both default `True`). The LLM cache key covers the row, prior results, field specs, model, the step's `temperature` / `max_tokens`, prompts (your text, or the version of accrue's generated prompt), grounding, schema and `provider_kwargs`.

## FieldSpec

```python
{
    "prompt": "...",                   # required
    "type": "String",                  # String | Number | Boolean | Date | List[String] | JSON
    "format": "YYYY-MM-DD",            # output pattern
    "enum": ["A", "B", "Other"],       # allowed values
    "examples": ["..."],
    "bad_examples": ["..."],
    "default": None,                   # replaces a refusal phrase or empty string ("N/A", "unknown", "not specified", ...)
}
```

Shorthand: `{"field": "prompt text"}` is `{"field": {"prompt": "prompt text"}}`. Unknown keys are rejected when the step is built (a pydantic `ValidationError`). Always give `LLMStep` a dict: the list form (`fields=["a", "b"]`) puts no field names or instructions in the generated prompt, so it only suits a step with its own `system_prompt`.

`default` is applied after the call, and only to a value that is `None`, empty, or one of accrue's refusal phrases. It does not make a `Number`, `Boolean` or `Date` field nullable.

## GroundingConfig

```python
GroundingConfig(allowed_domains=None, blocked_domains=None,
                user_location=None, max_searches=None, provider_kwargs=None)
```

`grounding=True` means `GroundingConfig()`. `max_searches` only applies to Anthropic. Google ignores `allowed_domains` and `user_location`, each with a warning. All three take `blocked_domains`; Anthropic rejects `allowed_domains` and `blocked_domains` together. A long Anthropic search that ends in `pause_turn` is resumed up to `AnthropicClient(max_pause_continuations=5)` times, with usage and sources summed. The model decides whether to search: accrue logs one warning per step when rows were answered without one (OpenAI, Anthropic, Gemini 3 and 4). Gemini often returns no `sources` with a grounded step even when it searched; use `web_search()` when you need URLs there.

## Document (attachments)

```python
from accrue import Document
Document.from_path("contract.pdf")            # or Document(data=b"...", media_type="application/pdf", title=None)
```

A step with `attachments="files"` reads that column per row (a `Document`, a path, bytes, or a list of them), sends them as document blocks and leaves the column out of `<row_data>`. Anthropic, OpenAI (realtime and batch) and Gemini; OpenAI and Gemini take PDFs only, and a `base_url` client takes none. A wrong media type, an empty file or a known text-only model fails the row before any call. A row missing the column raises `StepError`. The cache key hashes the bytes, not the path.

## Conditional steps

```python
LLMStep("deep_dive", fields={...}, depends_on=["classify"],
        run_if=lambda row, prior: prior.get("tier") == "Enterprise")
```

- Predicates take `(row, prior_results)` and may be async.
- Rows a predicate skips get each field's `default` (or `None`) and read `"skipped"` in `row_status`.
- Dependents of a skipped or failed cell are skipped too, with `None` fields (not defaults), unless they set `run_on_upstream_error=True`.

## Internal fields (`__` prefix)

`__name` fields flow to later steps through `prior_results` but are dropped from the output.

## web_search()

```python
web_search(query: str, *, model=None, search_context_size="medium",
           api_key=None, include_sources=True, user_location=None,
           allowed_domains=None, blocked_domains=None, tool_type="web_search", client=None,
           max_searches=None, max_tokens=8192, provider_kwargs=None)
```

Returns an **async function for `FunctionStep`**, not a step. `query` is formatted with the row and prior results. The model name picks the provider like `LLMStep`: `claude-*` (default `claude-haiku-5-5`, `ANTHROPIC_API_KEY`), `gemini-*` (default `gemini-3.1-flash-lite`, `GOOGLE_API_KEY`), else OpenAI (default `gpt-6-luna`, `OPENAI_API_KEY`). No `model` means OpenAI. It returns `{"__web_context": ..., "sources": [...]}`:

```python
FunctionStep("research", fn=web_search("Recent news about {company}", model="claude-haiku-5-5"),
             fields=["__web_context", "sources"])
```

`search_context_size` and `tool_type` are OpenAI only, `max_searches` Anthropic only; Google ignores `allowed_domains` and `user_location`. Anthropic takes `allowed_domains` or `blocked_domains`, not both. Each warns once. Rate limits and 5xx are retried twice; then it logs a warning and returns empty context.

## Hooks

```python
EnrichmentHooks(on_pipeline_start=None, on_pipeline_end=None, on_step_start=None,
                on_step_end=None, on_row_complete=None, on_row_attempt=None)
```

Sync or async callables. Hook errors are logged, never raised. `on_row_attempt` fires per LLM attempt (retries included).

## Run log and `accrue watch`

`run(..., run_log=True)` writes an append-only JSONL stream to `.accrue/runs/<run_id>.jsonl`. Run `accrue watch` (from `pip install "accrue[ui]"`) to follow it in a live dashboard. `JsonlRunLogger` writes the same log from hooks, for custom wiring.

## Comparing and merging runs

```python
diff = accrue.compare(result_a, result_b, label_a="v1", label_b="v2")
print(diff.summary()); diff.changed_rows("industry"); diff.report(path="diff.md")

merged = accrue.merge_runs([r1, r2, r3])      # per-cell vote across independent runs
merged.data; merged.needs_review; print(merged.summary())
```

`merge_runs` needs independent runs: give each its own `cache_dir`, or run 2 replays run 1 from the cache. Majority vote for enums, numbers, booleans, dates, lists and JSON; run 0's answer for free-text strings, which are never flagged for review unless you pass `resolve={"field": "majority"}`. `fields=[...]` limits which fields are merged. `key=` normalises values before comparing; `resolve=` takes a rule name or a resolver.

## Errors

`EnrichmentError` is the base; `FieldValidationError`, `StepError`, `PipelineError` and `ConfigurationError` (from `accrue.core.exceptions`) subclass it. `RowError` is a record in `result.errors`, not an exception. Provider failures are `accrue.providers.LLMAPIError` (`status_code`, `retryable`).
