---
name: accrue
description: "Build data enrichment pipelines with Accrue. Use when the user wants to enrich a CSV or dataset with LLM-generated fields — classification, extraction, tagging, research, scoring, or any structured data generation. Works for any domain: sales, finance, healthcare, legal, HR, e-commerce, research, etc. Trigger on: enrich, classify data, enrich CSV, build pipeline, data enrichment, extract fields, tag records, score rows, research dataset."
---

# Accrue Pipeline Builder

Guide users through designing and running enrichment pipelines. Follow these phases in order. Be opinionated: recommend best practices, don't just ask what the user wants.

**The installed package is the source of truth, not this file.** Before writing code, check the real signatures:

```bash
python -c "import accrue; print(accrue.__version__); print(sorted(accrue.__all__))"
python -c "import accrue; help(accrue.LLMStep)"   # likewise Pipeline.run, EnrichmentConfig, FunctionStep
```

If anything here disagrees with `help()`, trust `help()`.

## Phase 0: Setup

1. **Check Accrue is installed and recent enough.** This skill is written for `accrue>=1.6`:
   ```bash
   python -c "import accrue; print(accrue.__version__)"
   ```
   If it is missing or older than 1.6, install or upgrade it with the extra for the provider you will use:
   ```bash
   pip install -U accrue                 # OpenAI (in the base install)
   pip install -U "accrue[anthropic]"    # + Claude models
   pip install -U "accrue[google]"       # + Gemini models
   pip install -U "accrue[ui]"           # + the `accrue watch` live dashboard
   ```
   Use `uv pip install` if `pip` is unavailable. Python 3.10+.
2. **Check the API key.** Accrue reads keys from the environment and does not load `.env` itself, so scripts that rely on one start with `from dotenv import load_dotenv; load_dotenv()`. The key depends on the model:
   - `claude-*` → `ANTHROPIC_API_KEY`
   - `gemini-*` → `GOOGLE_API_KEY`
   - anything else (`gpt-*`, `o*`) → `OPENAI_API_KEY`

   If no key is set, **stop and ask the user**. Never run a pipeline without one.
3. **The provider is picked from the model name.** `LLMStep(model="claude-...")` uses `AnthropicClient`, `gemini-...` uses `GoogleClient`, and anything else (or any model with `base_url=`) uses `OpenAIClient`. Pass `client=` only to customise the client (timeout, proxy, gateway).

In a sandbox VM, behind a corporate proxy or on a mounted filesystem? See [Restricted environments](#restricted-environments) at the end.

## Phase 1: Understand the Enrichment

1. **Read the input data.** Find and read any CSV or data file. Check columns, row count, sample 3-5 rows.
2. **Ask the goal.** "What are you trying to accomplish with this enrichment?" and "Who consumes this data?"
3. **Match to an archetype** (propose one if the user is vague):
   - **Classification/tagging**: categorise records (sentiment, topic, priority, risk level)
   - **Content extraction**: structured data from text or PDFs (invoices, CVs, contracts, reviews)
   - **Research & enrichment**: add context from model knowledge or web search (companies, products, people)
   - **Scoring & qualification**: rate records against criteria (lead fit, risk, relevance)
   - **Summarisation**: condense long text into structured fields
4. **Check data quality.** Flag duplicates, missing key columns, dirty values. Suggest cleanup before enriching.
5. **Flag cost early.** Row count drives cost. Over 1,000 rows: mention batch mode. Over 5,000: discuss workers and checkpointing.

If the user is vague about fields, **don't wait**: propose a field set for the archetype with rationale. It's easier to edit a proposal than start from scratch.

## Phase 2: Design Fields

This is the most important phase. Good field specs make good enrichment.

Each field is a FieldSpec with 7 keys: `prompt` (required), `type`, `format`, `enum`, `examples`, `bad_examples`, `default`. See [api.md](references/api.md#fieldspec).

### Field Design Principles

- **Enums over free text.** Constrained outputs are more useful downstream. Always include an "Other" or "Unknown" escape hatch.
- **Specific prompts.** "Estimated employee count as a number (e.g. 150, 5000)", not "How many employees".
- **Decision rules for ambiguous fields.** "Classify as 'Enterprise' if revenue > $100M OR employees > 1000."
- **Constrain length.** "One sentence", "Under 50 words".
- **Null, not hallucination.** Tell the model to return null when the data doesn't exist. `default` replaces refusal phrases ("N/A", "unknown") with a fixed value. Bad data is worse than missing data.
- **Boundary examples.** For classification, show the edge cases and how to resolve them.
- **`bad_examples`** steer away from vague outputs: `["It depends", "N/A", "Various"]`.

### Example Field Sets by Archetype

Starting points: adapt them to the user's domain.

**Classification/tagging:**
| Field | Type | Notes |
|-------|------|-------|
| category | String + enum | 5-15 categories + Other |
| sentiment | String + enum | Positive / Neutral / Negative |
| priority | String + enum | High / Medium / Low |
| confidence | String + enum | High / Medium / Low |

**Content extraction:**
| Field | Type | Notes |
|-------|------|-------|
| key_entities | List[String] | People, orgs, products mentioned |
| summary | String | One sentence, under 25 words |
| structured_data | JSON | Domain-specific extracted fields |

**Research & enrichment:**
| Field | Type | Notes |
|-------|------|-------|
| description | String | One-sentence summary of the entity |
| key_facts | List[String] | 3-5 notable facts |
| source_quality | String + enum | High / Medium / Low |

**Scoring & qualification:**
| Field | Type | Notes |
|-------|------|-------|
| score | String + enum, or Number | Strong / Moderate / Weak |
| reasoning | String | One sentence explaining the score |
| signals | List[String] | Evidence supporting the score |

Present fields as a table. Iterate with the user until confirmed.

## Phase 3: Plan Pipeline Architecture

Read [patterns.md](references/patterns.md) for patterns and code.

**One step when** the fields are related, none depends on another's output, and they share a model and grounding setting.

**Several steps when:**
- Outputs feed later steps (`depends_on`)
- Different models are needed (cheap tagger, expensive researcher)
- **Gate pattern**: cheap classification filters rows before expensive enrichment (`run_if` / `skip_if`)
- Grounding needs differ

Recommend proactively:
- More than 5 fields across different concerns → split into steps
- Qualification plus deep research → gate pattern
- Company plus person enrichment → chain with `__` internal fields
- Independent enrichment types → fan-out (no `depends_on` between them, so they run in parallel)
- Documents to read → `attachments=` (Anthropic only), see [patterns.md](references/patterns.md#documents-pdfs)

**Failures propagate.** A step skips a row when a step it `depends_on` errored or was skipped on that row: its fields are `None` and its status is `"skipped"`, so nothing is paid for calls on missing inputs. Set `run_on_upstream_error=True` only on steps built to handle missing inputs (logging, fallbacks).

## Phase 4: Configure the Pipeline

Read [providers.md](references/providers.md) for models, prices, kwargs and grounding.

### Check the model docs

Model behaviour and prices change. Before writing code, fetch the current docs for the chosen model and check parameter constraints, structured-output support, prompting guidance and pricing:

| Provider | Fetch |
|----------|-------|
| Anthropic | `https://platform.claude.com/docs/en/about-claude/models/overview` and `https://platform.claude.com/docs/en/about-claude/pricing` |
| OpenAI | `https://platform.openai.com/docs/models` and `https://openai.com/api/pricing/` |
| Google | `https://ai.google.dev/gemini-api/docs/models` and `https://ai.google.dev/gemini-api/docs/pricing` |

Summarise what you found in two or three lines. If a fetch fails, use [providers.md](references/providers.md) and say the prices may be out of date.

### Model Selection (recommend, don't just list)

| Use case | Model | Why |
|----------|-------|-----|
| Most enrichment | `gpt-6-luna` or `claude-haiku-5-5` | Good cost/quality for structured extraction. `gpt-6-luna` is accrue's default |
| High-volume classification | `claude-haiku-5-5` or `gpt-6-luna` | Cheapest |
| Complex inference | `claude-sonnet-5-5` or `gpt-6.2-sol` | Better reasoning |
| Hardest judgement calls | `claude-opus-5-5` | Highest quality |
| Reading PDFs | Any `claude-*` with `attachments=` | Only Anthropic accepts documents |
| Needs current data | Any model + `grounding=True` | Provider web search |

**Claude 5.x thinks by default.** Thinking tokens count against `max_tokens` and are billed as output, so the default `max_tokens` (4000) can cut a response off mid-JSON. Give Claude steps headroom (`max_tokens=16000` on the step) and lower `effort` to cut cost. Above about 21,000 `max_tokens`, also pass `AnthropicClient(timeout=...)`. Don't set `temperature` on Claude steps: Claude 5.x rejects it, and so does every model on the Anthropic API version current SDKs send, so accrue leaves it out.

### Prompt Crafting

Read [prompts.md](references/prompts.md). Key rules:
- **OpenAI models are literal.** Be explicit. Repeat key instructions at the start and end. `gpt-6-luna` (the default) reasons on its own, so don't ask for chain-of-thought.
- **Claude likes XML tags** in `system_prompt_header` and needs less repetition.
- **Always give a fallback:** "If the information is unavailable, return null."
- Apply anything model-specific from the docs you fetched.

### Grounding / Web Search

- **Use for:** time-sensitive data, small or niche entities, facts after the training cutoff, verification.
- **Skip for:** classifying the row's own text, well-known entities, text transformation.
- `grounding=True` uses each provider's own web search (OpenAI's Responses web search, Anthropic's web search server tool, Google Search). Citations go to a `sources` field.
- The strict JSON schema stays on with grounding on OpenAI and Anthropic. **On Google, grounding turns it off** (JSON mode): accrue still parses the JSON, but enums aren't enforced. For strict Gemini output, use a `web_search()` step feeding an ungrounded step.
- Grounding and `batch=True` can't be combined on one step. For large runs, a `web_search()` FunctionStep (same three providers) feeding a `batch=True` analysis step costs less, and its research is cached on its own.

### Provider kwargs

`provider_kwargs` is merged into the API call. It is part of the cache key, so changing it re-runs the step. Common ones:
- **Claude 5.x effort:** `provider_kwargs={"output_config": {"effort": "low"}}`. This is safe: accrue merges it with its own `output_config.format`, so the JSON schema is still enforced. Levels: `low`, `medium`, `high`, `xhigh`, `max`.
- **OpenAI reasoning models** (o-series, gpt-5.x and later): `provider_kwargs={"reasoning": {"effort": "low"}}` on realtime steps. Reasoning models work with `batch=True`, but leave effort unset there: batch takes `reasoning_effort` instead, and rows that fall back to realtime would send the wrong one. Not for gpt-4.1.

### Workers

| Rows | API tier | `max_workers` |
|------|----------|---------------|
| <100 | Any | 10 (default) |
| 100-1,000 | Standard | 10-20 |
| 1,000-10,000 | Higher tiers | 20-50 |
| >10,000 | Top tiers | 50-200 |

Ask about the API tier if enriching more than 1,000 rows.

### Always Recommend

- **Caching is on by default** (in `~/.cache/accrue`, or `$XDG_CACHE_HOME/accrue`). Re-running unchanged rows costs nothing. Entries expire after `cache_ttl` seconds (default 3600): raise it, or set `0` for no expiry, when iterating over days.
- **Checkpointing** (`enable_checkpointing=True`) for runs over 500 rows. It also enables `pipeline.retry_failed()`.
- **Batch mode** (`LLMStep(batch=True)`) for over 500 rows when latency doesn't matter: 50% cheaper. OpenAI and Anthropic only.
- **Low temperature** (0.0-0.2) for extraction, on models that accept it (not Claude, not OpenAI reasoning models).
- **`on_error="continue"`** (the default), so one bad row doesn't stop the run.
- **Test first** on 5-10 rows.

## Phase 5: Estimate & Confirm

### Estimate cost with `plan()`

Don't estimate by hand. `pipeline.plan()` runs the first rows for real, measures their tokens and extrapolates to the whole dataset:

```python
plan = pipeline.plan(data, sample_size=3, config=config)
print(plan.summary())        # prompts, schemas, sample outputs, token estimate
for name, usage in plan.estimated_cost.steps.items():
    print(name, usage.model, usage.prompt_tokens, usage.completion_tokens)
```

- **The sample calls are real and paid** (a few rows). Tell the user before running it.
- It reports **tokens, not dollars**. Price every token field: `prompt_tokens` (uncached input), `cache_write_tokens` and `cache_read_tokens` (the cached system prompt) and `completion_tokens`. The formula is in [providers.md](references/providers.md#cost-estimation). Halve batch steps.
- Thinking tokens are in `completion_tokens`, so the estimate includes them.
- **Gated steps are costed as if every row passes.** A `run_if` / `skip_if` step is extrapolated from the sample rows that ran it. Multiply its cost by the share of rows you expect to pass, and pick sample rows where at least one passes.
- **Batch steps submit a real batch**, which can take hours. Build the pipeline with `batch=False` for `plan()`, then switch it on and halve.
- The sample rows are cached, so the full run doesn't pay for them twice. The flip side: a second `plan()` over the same rows (or after a test run on them) reports zero tokens. Re-estimate with `EnrichmentConfig(enable_caching=False)`.

`pipeline.run(data, config=config, confirm=True)` prints the same plan and asks y/n before the full run. Use it only when the user is at an interactive terminal.

### Present the plan

Before writing the script, present:

```
## Enrichment Plan

**Input:** {filename} ({row_count} rows, columns: {columns})
**Output:** {output_filename}

### Fields
| Field | Type | Step | Rationale |
|-------|------|------|-----------|

### Pipeline
| Step | Model | Grounding | Condition | Est. cost |
|------|-------|-----------|-----------|-----------|

### Configuration
- Workers: {n} | Cache: on | Checkpoint: {on/off} | Batch: {on/off}
- Est. total cost: ~${cost} (from plan() on {n} sample rows) | Est. time: ~{time}

### Model choice
- {model} for {step}: {one-line reason}
```

Ask: **"Any changes before I write the script?"** Accept amendments, then go to Phase 6.

## Phase 6: Generate & Hand Off

1. **Write the script** (e.g. `enrich.py`):
   - `data = pd.read_csv("input.csv")`. `run()` takes a DataFrame or `list[dict]`, never a file path.
   - `result = pipeline.run(data, config=config, output_file="enriched.csv")`. `output_file` saves before `run()` returns, so a later bug can't lose a paid run.
   - Add `run_log=True` if the user wants to watch it live with `accrue watch` (needs `accrue[ui]`).
   - Print `result.summary()` and the failed-row count from `result.row_status` (see [api.md](references/api.md#pipelineresult)).
2. **Command:** `python enrich.py`.
3. **Try a few rows, then the rest.** Show the user `plan()`'s sample outputs and estimated cost (or run `data.head(10)`), and only run the full set once they say the answers look right. When you run the script yourself, ask in chat: `run(..., confirm=True)` waits for typed input and fails without a terminal. When the user will run it, add `confirm=True` so the script shows the plan and asks first.
4. **After the run:**
   - `result.report()` flags suspicious patterns (enum collapse, refusals, retry storms, cache thrash).
   - Re-run only the failed cells with `pipeline.retry_failed(data, config=config)` (needs checkpointing).
   - After changing a prompt, `accrue.compare(old_result, new_result).summary()` shows what changed.
   - For important fields, run two or three times with separate `cache_dir`s and combine them with `accrue.merge_runs()`: cells the runs disagree on are flagged for review.

## Enrichment Best Practices

- **Filter before you enrich.** Don't spend tokens on rows that won't qualify.
- **Constrain outputs.** Enums over free text. Short over long.
- **Escape hatches.** "Other", "Unknown", null.
- **Start small.** 5-10 rows, review, adjust, scale.
- **One concern per step.** Split when fields need different models, grounding or conditions.
- **Prompt for absence.** Tell the model what to do when data is missing.
- **Don't over-enrich.** Only add fields that drive a decision.
- **Separate company from person.** Enrich each company once, then join it to its people.

## Restricted environments

Optional. Use this in a sandbox VM (such as Cowork), behind a corporate proxy, or on a mounted filesystem.

- **SOCKS proxy.** `ImportError: Using SOCKS proxy, but the 'socksio' package is not installed` → run `pip install socksio` before installing anything else.
- **Blocked providers.** Check which APIs are reachable and use only those:
  ```bash
  curl -s -o /dev/null -w "%{http_code}" https://api.anthropic.com/   # 403 = blocked
  curl -s -o /dev/null -w "%{http_code}" https://api.openai.com/
  ```
- **`.env` not found.** The working directory may not be where `.env` lives. Load it explicitly at the top of the script:
  ```python
  from pathlib import Path
  from dotenv import load_dotenv
  load_dotenv(Path(__file__).parent / ".env", override=True)
  ```
- **A proxy that re-signs HTTPS** (a `ca-bundle.pem` in the project). Pass a custom HTTP client, and pass `api_key` explicitly with it. Don't use `verify=False`. Current provider SDKs (anthropic 2.x, openai 3.x) use `httpx2`; older ones use `httpx`. `help(anthropic.AsyncAnthropic)` shows which.
  ```python
  import os, ssl
  try:
      import httpx2 as httpx   # current SDKs
  except ImportError:
      import httpx             # older SDKs
  from accrue import LLMStep
  from accrue.providers import AnthropicClient

  ssl_ctx = ssl.create_default_context(cafile="ca-bundle.pem")
  client = AnthropicClient(
      api_key=os.environ["ANTHROPIC_API_KEY"],
      http_client=httpx.AsyncClient(verify=ssl_ctx),
  )
  LLMStep("enrich", fields={...}, model="claude-sonnet-5-5", client=client)
  ```
- **SQLite disk I/O errors** on a mounted folder. Put the cache and checkpoints in local temp space (they won't persist between sessions):
  ```python
  import tempfile
  from accrue import EnrichmentConfig

  tmp = tempfile.mkdtemp(prefix="accrue_")
  config = EnrichmentConfig(cache_dir=tmp, checkpoint_dir=tmp)
  ```
