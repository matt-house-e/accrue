# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Behaviour changes
- Steps now see `None` for `NaN`, `pd.NA` and `NaT` in `list[dict]` input, as they do for a DataFrame. Fields the steps leave alone keep their original values. (#184)
- `web_search()` steps have a new cache key, so their cached rows run once more after upgrading. Other FunctionSteps keep their entries. (#277)

### Fixed
- **A changed `web_search()` setting is no longer answered from the cache.** The query, model, domain lists and the other search settings are part of the step's cache key, so adding `allowed_domains` to a step that already ran searches again. (#277)
- Checkpoint files are owner-only from the moment they are created. On Linux and macOS they were briefly readable by other users of the machine while being written. (#278)

## [1.10.0] - 2026-11-30

Reasoning models get room to think by default, `plan()` estimates long shared prompts far more closely, and the skill carries lessons from testing it on real extraction and tagging jobs.

### Behaviour changes
- The default `max_tokens` is 16000, up from 4000, so a reasoning model has room to think and still write the JSON. Normal rows cost the same, because providers bill the tokens written; a runaway row can now write up to 16000 before it is stopped. Steps that leave `max_tokens` unset keep their cache entries. (#263)

### Changed
- The skill keeps low effort for simple fields, puts a field whose rule is likely to change in its own step, and samples more rows or gives a range when the model thinks. (#272)
- The skill samples and costs every paid pass before its full run, even when a budget is agreed, and adds repeated runs only after one has been costed. (#268)
- The skill gives each row only its own documents, applies the user's rules in code, measures run-to-run noise before judging a prompt change, checks the source when a hand-checked row disagrees, and explains Anthropic's "schema is too complex" error. (#265)
- With no API key set, the skill explains why one is needed, estimates the cost from the user's own data and says how to set one up. (#267)
- The plugin listing has keywords, a documentation link, a description written from the user's side and a transparent icon. (#258, #259, #260, #262)

### Fixed
- **`plan()` no longer counts a prompt-cache write on every row.** A shared system prompt is written to the provider's cache by the first wave of `max_workers` rows and read by the rest, so the estimate counts writes for that wave only, plus any repeat writes the sample shows. Estimates for steps with a long system prompt drop, often by several times. (#271)

## [1.9.1] - 2026-11-29

The skill is renamed `accrue-data-enrichment` so skill search can find it, and it moves to `plugins/accrue/` so it can be listed in the Claude plugin directory. No library code changes.

### Behaviour changes
- The skill is renamed from `accrue` to `accrue-data-enrichment`, so `npx skills add matt-house-e/accrue --skill accrue` no longer finds it: use `--skill accrue-data-enrichment`. In Claude Code the command is `/accrue-data-enrichment`. The plugin and the Python package are still called `accrue`. (#254)

### Changed
- The skill has a description that says what it does, so skill search can find it. (#254)
- The skill and its plugin manifest live in `plugins/accrue/`, the layout the Claude plugin directory accepts. Links to the old `.claude/skills/accrue/` path no longer resolve. (#254)

## [1.9.0] - 2026-11-29

PDF attachments work on OpenAI and Gemini as well as Anthropic, and the prompt is easier to control: `outside_knowledge=False` tells a step to answer only from what it is given, the default wording no longer pushes the model to fill gaps, and a new guide shows the prompt in full. Steps using the generated prompt re-run once after upgrading, and reported costs now include attempts that were billed but not used.

### Behaviour changes
- `LLMStep`s using the generated prompt (no custom `system_prompt`) re-run once after upgrading, at cost, so the cache doesn't mix answers to the old and new prompts. Other steps re-run only if an upstream answer changed. Finish any checkpointed run first: checkpoints are not covered. (#236)
- OpenAI realtime: `provider_kwargs={"text": {...}}` is merged with accrue's output format instead of replacing it, so `verbosity` no longer turns the schema off. Cached rows keep their answers. (#243)
- OpenAI and Gemini requests over 50 MB, counted base64-encoded, fail their row before sending. Set the client's `max_request_bytes` to change it. (#179)
- A Gemini JSON response cut off at `max_tokens` fails the row with an error saying so, instead of being retried. (#179)
- The generated prompt no longer tells the model to "always attempt to determine a value" from its general knowledge. It now says to work from what is given first, use only what it reliably knows beyond that, not to infer from what is typical, and that a missing value is better than a guess. Expect more empty cells where the data has no answer. Cached rows are not reused; see the first line. (#228)
- Reported costs can rise, and `plan()` estimates can change: `result.cost`, the run log and `RowCompleteEvent.usage` now include realtime attempts that were billed but not used. (#248)

### Fixed
- `result.cost` counts every realtime attempt the provider reports usage for: answers that were cut off or failed to parse, resumed search turns that failed, and rows that end in an error. (#248)
- `result.cost` includes batch answers that were billed but unusable and re-sent in realtime. (#242)
- A batch row's realtime fallback no longer fails with a `TypeError` over `provider_kwargs`: OpenAI effort, verbosity, output format and token limits work in either spelling on both routes, and Anthropic body fields the SDK doesn't name reach the API. (#243)
- Switching `structured_outputs` re-runs a step that uses the generated prompt. The cache used to return the old answer. (#236)
- Grounded OpenAI steps no longer fail when a reasoning item has no content (or annotations are null), and an unrelated `TypeError` from a client is no longer reported as a client without `tools` support. (#247)

### Added
- `attachments=` sends PDFs on OpenAI (realtime and batch) and Gemini, as well as Anthropic. Non-PDFs, gateways and text-only models fail the row before any call. (#179)
- `LLMStep(outside_knowledge=False)` for extraction: the step is told to answer only from the row, prior results, attached documents and search results. It greatly reduces filling from memory but isn't a guarantee, so check extraction that matters. (#228)
- A guide, "The prompt accrue sends", with the generated prompt in full, how to print yours without calling a model, and a template for replacing it with `system_prompt=`. (#228)
- A grounded step logs one warning when rows were answered without a web search (OpenAI, Anthropic, Gemini 3 and 4). The web search guide now explains that Gemini searches but leaves sources out of JSON answers. (#231)
- A plugin manifest (`.claude-plugin/plugin.json`) and icon, so the `/accrue` skill can be listed in the Claude plugin directory. Existing install commands are unchanged. (#249)
- The `/accrue` skill keeps hand-checked rows as a file and scores each field against them when accuracy matters, so a prompt or model change can be measured. (#251)

## [1.8.0] - 2026-11-28

Empty values work: a field with `default: None` can come back empty on every provider, internal fields and enum defaults reach the schema, and the `/accrue` skill is rewritten and installs outside this repo.

### Behaviour changes
- A field with `default: None` is nullable in the structured-output schema, so the model can return null when the data has none. Steps with such fields, or with `__` internal fields, have a new schema and re-run once. (#216)
- An enum field's string default that isn't in its list is now an allowed value in the schema and the prompt's `<enum>` listing, so `enum: [Low, High], default: "Unknown"` can return "Unknown". Such steps have a new schema and re-run once. (#216)
- Under structured outputs the generated prompt no longer asks for null on non-String fields the schema does not allow to be null, and shows a `None` default as `null`. (#216)

### Fixed
- A `default: None` field can come back as `None` under structured outputs. It used to be forced to a value of its type, or fail the row if the model sent null. (#216)
- `__` internal fields on an `LLMStep` are in the structured-output schema. They were left out, so a strict decoder could not return them and later steps got nothing. (#216)
- `LLMStep` warns at construction when a default can't pass the strict schema, such as `type: Number, default: "N/A"`. (#216)
- `LLMStep` warns when a Claude step has more than 16 `default: None` fields, Anthropic's limit on nullable properties. (#216)
- `LLMStep` with list-form `fields` names those fields in the prompt as the keys to return. The prompt used to list no keys at all. Cached results are kept: run `pipeline.clear_cache(step=...)` to redo rows answered with the old prompt. (#216)

### Changed
- Grounded Gemini steps can return no sources; the web search guide explains. (#221)
- The `/accrue` skill is rewritten: it adjusts to the request, shows how to leave a cell empty for each field type, enriches distinct rows once, and can attach evidence to answers that will be checked. (#218)
- The skill installs outside this repo: `/plugin install accrue --marketplace matt-house-e/accrue` in Claude Code, or `npx skills add matt-house-e/accrue --skill accrue` for any agent. (#218)

## [1.7.0] - 2026-11-28

`gpt-6-luna` is the default model ahead of the `gpt-4.1-mini` shutdown, `web_search()` runs on Anthropic, OpenAI or Google, and a round of adapter fixes.

### Behaviour changes
- `LLMStep`'s default model is `gpt-6-luna`, because `gpt-4.1-mini` shuts down on 2027-01-14. It's cheaper, but it's a reasoning model, so outputs can differ and steps without `model=` re-run once. Pass `model="gpt-4.1-mini"` to keep the old one until then. (#207)
- `web_search()` picks its provider from the model name, and its default model is `gpt-6-luna`, not `gpt-4.1-mini`. Pass `model="gpt-4.1-mini"` to keep the old one until 2027-01-14. (#201)
- Grounding on Anthropic keeps the strict JSON schema, which used to be dropped with a warning. There are no inline citations then, so `sources` come from the search results. (#201)

### Added
- `web_search()` runs on Anthropic, OpenAI or Google, picked from the model name, with new `max_searches`, `max_tokens` and `provider_kwargs` parameters. (#201)
- A paused Anthropic search turn (`pause_turn`) is resumed, up to `AnthropicClient(max_pause_continuations=5)` times, with usage and sources summed. (#213)
- OpenAI web search takes `blocked_domains`, and `web_search()` has a `blocked_domains` parameter. (#213)

### Changed
- A cut-off Anthropic answer with no schema is kept with a warning instead of failing the row. (#201)
- Exact prices live in one place, the `/accrue` skill's price table, and are re-checked monthly. (#207)
- The `/accrue` skill and the API reference match the 1.6 API. (#191, #202)

### Fixed
- `plan()` warns and gives no estimate when every sample row fails (for example a missing API key), instead of reporting 0 tokens. `run(confirm=True)` asks before going on. (#208)
- An OpenAI reply cut off at `max_tokens` fails once with a clear error instead of being retried. (#207)
- `GoogleClient(http_client=...)` works. The `google` extra now needs `google-genai>=1.46.0`. (#192)
- Gemini 408, 429 and 5xx errors are retried. (#193)
- Cached and thinking tokens are counted for OpenAI and Gemini, not just Anthropic. (#194)
- OpenAI reasoning models (o-series, GPT-5 onwards) and `chat-latest` no longer get `temperature`, which they reject. (#195, #202)
- Grounding on Google warns that `user_location` and `max_searches` aren't supported, instead of dropping them silently. (#201)
- OpenAI grounding returns sources when the answer has no inline citations. (#201)

## [1.6.0] - 2026-11-28

Failures stop where they happen, Anthropic works again on the current SDK, and there's a [docs site](https://matt-house-e.github.io/accrue/).

### Behaviour changes
- A step no longer runs on a row where a step it `depends_on` failed or was skipped. It used to run on `None` inputs, which for an `LLMStep` was a paid call on nothing. Pass `run_on_upstream_error=True` to keep the old behaviour. (#167)

### Added
- Documentation site at https://matt-house-e.github.io/accrue/, built from `docs/`. (#178)
- `run_on_upstream_error=` on `LLMStep` and `FunctionStep`, for steps that handle missing inputs on purpose. (#167)

### Changed
- Dependents of a failed or skipped cell are skipped on that row, and the skip carries down the chain. They show as `"skipped"` in `row_status` and the run log, and each failure is reported once, by the step that raised. (#167)
- Development status is now `4 - Beta`.

### Fixed
- Calls to Claude models on `anthropic` 2.x no longer fail with `temperature: Extra inputs are not permitted`. (#190)
- `provider_kwargs={"output_config": {...}}` keeps the structured-output schema on Anthropic. (#188)
- `Pipeline.clear_cache()` with no `cache_dir` clears the default cache. (#189)
- Run-log prompt offsets are correct on Windows. (#137)
- `overwrite_fields=False` is honoured for `list[dict]` input, not just DataFrames. (#148)
- `examples/quickstart.py` no longer crashes printing its results.

## [1.5.2] - 2026-10-13

### Fixed
- `retry_failed()` into a log that holds several runs heals the latest run, not the first. (#174)

## [1.5.1] - 2026-10-13

### Added
- `pip install 'accrue[ui]'` installs the Accrue Watch dashboard from PyPI. (#151)
- The run log records cache tokens, whether each error is worth retrying, and every batch id. All additive. (#169)

### Fixed
- The run-log manifest reports a custom `schema=` field's real type, so a nested object shows as `object`, not `str`. (#170)

## [1.5.0] - 2026-10-13

Documents in, reliable answers out: PDF attachments, strict custom schemas, provider size limits, `row_status` and `merge_runs()`.

### Behaviour changes
- A row missing its `attachments=` column raises `StepError` instead of sending the prompt without documents.
- An Anthropic reply cut off at `max_tokens` fails once with a clear error instead of being retried.
- Every step with a custom `schema=` misses the cache once after upgrading, because the schema is now part of the cache key.
- On pandas 3, a `None` stays `None` in an enriched string column instead of becoming `NaN`.

### Added
- `accrue.merge_runs()` combines repeated runs into one answer per cell by majority vote, and flags the cells where runs disagree. (#160)
- `LLMStep(attachments="column")` sends each row's PDFs to the model as documents. Anthropic only. (#153)
- Requests over a provider's size limit fail alone before sending, and batches are split by size as well as count. New `EnrichmentConfig.batch_max_bytes`.
- `structured_outputs=True` with a custom `schema=` sends a strict JSON schema instead of falling back to JSON mode. (#154)
- `AnthropicClient(timeout=...)`, needed for long outputs. (#155)
- `PipelineResult.row_status` says how every step ended on every row: `"ok"`, `"error"` or `"skipped"`.
- A snapshot test pins the public API, so any change to it shows up in the PR diff. (#121)

### Fixed
- A warning when a custom `schema=` loses the field specs' descriptions, and a new `describe_from_specs()` to add them back. (#157)
- A clear, non-retried error when Anthropic rejects a strict schema as too large. (#163)
- Anthropic `temperature` works on `anthropic>=1.0`.

## [1.4.0] - 2026-09-01

Run logs and Accrue Watch support, `retry_failed()`, `plan()` and `compare()`.

### Behaviour changes
- Checkpoints are keyed to the data's content, so editing the data starts a fresh run. Old checkpoint files are not found.
- A retry re-runs the downstream cells of every cell it heals.
- A checkpointed row that errored re-runs on resume, and a run that ends with errors keeps its checkpoint.
- `run()` and `run_async()` honour `enable_checkpointing`. (#129)
- Run ids are UTC-based and unique. Treat them as opaque.

### Added
- `run(..., run_log=True)` writes the run as an append-only JSONL file that a dashboard can follow live. (#128)
- The run log can capture each attempt and its prompts (`capture=`), and carries a manifest of the run's steps, models and fields. (#134, #138, #140)
- An `accrue` command with an `accrue watch` subcommand that opens [accrue-ui](https://github.com/matt-house-e/accrue-ui). (#131)
- `Pipeline.retry_failed()` re-runs only the cells a previous run left failing. (#129)
- `accrue.compare()` diffs two runs: changed rows, per-field churn and cost. (#36)
- `Pipeline.plan()` runs a few rows and estimates the cost of the full run. `run(..., confirm=True)` asks before running. (#12)
- `output_file=` and `PipelineResult.save()` write results to CSV, JSON or Parquet before `run()` returns. (#10)
- `PipelineResult.report()` summarises a run and flags suspicious patterns. (#32)

### Removed
- The `accrue[ui]` extra, until accrue-ui is on PyPI. (Restored in 1.5.1.)

### Fixed
- Anthropic prompt caching actually hits. Row data had leaked into the cached prefix, adding about 25% to input costs. (#107)
- Cost reports include prompt-cache tokens. (#108)
- The Claude 5 family works: accrue no longer sends `temperature` to models that reject it. (#109)
- `batch=True` against an OpenAI-compatible gateway falls back to normal calls instead of crashing mid-run.
- A checkpoint write that fails no longer takes the run down with it.
- Run logs redact secrets, are created with `0600` permissions, are strict JSON and never drop a row.
- Concurrent checkpoint writers no longer corrupt each other.
- `retry_failed(steps=...)` rejects unknown step names.

## [1.3.0] - 2026-05-19

### Changed
- Caching is on by default. Opt out with `EnrichmentConfig(enable_caching=False)`.
- `LLMStep` picks the provider from the model name: `claude-*` uses Anthropic, `gemini-*` uses Google. (#23)

### Fixed
- Responses wrapped in markdown code fences parse. (#7)
- `__version__` matches `pyproject.toml`.
- Google rate-limit and timeout errors are classified correctly. (#80)
- Old checkpoint files are discarded with a warning instead of being misread. (#80)

### Performance
- A fixed worker pool replaces one task per row, so memory stays flat on large runs. (#78)

## [1.2.0] - 2026-04-25

### Added
- `http_client` support for provider clients.
- A result summary printed at the end of `run()`.

### Fixed
- Internal `__`-prefixed fields are filtered from the output.

## [1.1.0] - 2026-04-15

### Added
- `.env` files load automatically on import.

## [1.0.0] - 2026-04

Initial public release.
