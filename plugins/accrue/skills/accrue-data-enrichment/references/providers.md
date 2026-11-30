# Model Selection & Provider Configuration

## Models and prices

This table is the one home for exact per-model prices in this repo; everywhere else links here or uses rounded estimates. The monthly maintenance sweep (`.github/workflows/maintenance.yml`) re-checks it against the providers' pages, and the weekly scheduled tests fail if a "Last verified" date is over 120 days old. Prices change, so confirm them before quoting a cost: [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing), [OpenAI](https://developers.openai.com/api/docs/pricing), [Google](https://ai.google.dev/gemini-api/docs/pricing).

| Model | Provider | $ per MTok in / out | Best for | Last verified |
|-------|----------|---------------------|----------|---------------|
| `claude-haiku-5-5` | Anthropic | $0.10 / $0.50 (prompts up to 100K tokens) | High-volume classification and extraction | 2026-11-28 |
| `claude-sonnet-5-5` | Anthropic | $2 / $10 | Quality and reasoning | 2026-11-28 |
| `claude-opus-5-5` | Anthropic | $4 / $20 | Hardest judgement, complex analysis | 2026-11-28 |
| `gpt-6-luna` | OpenAI | $0.10 / $0.50 | Accrue's default. Classification and standard enrichment | 2026-11-28 |
| `gpt-6.1-terra` | OpenAI | $1 / $5 | Step-by-step reasoning | 2026-11-28 |
| `gpt-6.2-sol` | OpenAI | $2 / $10 | Complex inference | 2026-11-28 |
| `gpt-4.1-mini` | OpenAI | $0.40 / $1.60 | Accrue's former default. Deprecated: shuts down 2027-01-14 | 2026-11-28 |
| `gemini-3.5-flash-lite` | Google | $0.30 / $2.50 | Google Search grounding | 2026-11-28 |
| `gemini-3.1-flash-lite` | Google | $0.25 / $1.50 | `web_search()`'s Google default. Deprecated: shuts down 2027-05-07 | 2026-11-28 |

- Batch APIs (OpenAI, Anthropic) are 50% off both directions.
- Claude Haiku 5.5 costs more for prompts over 100K tokens ($0.50 / $2.50).
- Web search is charged per search on top of tokens, and the search results count as input tokens: Anthropic $10 per 1,000 searches; OpenAI $10 per 1,000 calls (the `web_search` tool accrue uses); Google's price is in the Gemini line below. Checked 2026-11-28.
- OpenAI retired `gpt-4.1-nano` and `o4-mini` on 2026-10-23, and `gpt-4.1-mini` and `gpt-4.1` shut down on 2027-01-14 (OpenAI's replacement for both: `gpt-6-luna`, now accrue's default).
- `gemini-2.5-flash` is deprecated; from 2026-12-01 Google routes it to `gemini-3.5-flash-lite`. Google Search grounding on Gemini 3.x is free for 5,000 requests a month, then $14 per 1,000.
- The `gpt-5.x`/`gpt-6.x` models are reasoning models: accrue leaves out `temperature`, and their reasoning tokens count against `max_tokens` (billed as output). `gpt-6-luna` defaults to `medium` effort; on simple classification it used about 15 reasoning tokens a row (checked 2026-11-28), and `provider_kwargs={"reasoning": {"effort": "low"}}` cut that to 0. If the budget runs out before the JSON, accrue fails the row with a "truncated at max_tokens" error.

### Selection

1. Simple classification or tagging → `claude-haiku-5-5` or `gpt-6-luna`
2. Standard enrichment (company research, qualification) → `gpt-6-luna` or `claude-haiku-5-5`
3. Needs reasoning or nuance → `claude-sonnet-5-5` or `gpt-6.2-sol`
4. The hardest calls, small row counts → `claude-opus-5-5`
5. PDFs → any `claude-*`, `gemini-*` or native OpenAI model with `attachments=`, except text-only ones; `batch=True` works on Anthropic and OpenAI

Name the model in the script (`model="..."`) even when it is accrue's default: the default changes between releases, and a changed model re-runs every row.
6. Needs current data → any model + `grounding=True`

## Provider Setup

The provider is chosen from the model name, so most steps need no `client=`:

| Model prefix | Client | Install | Key |
|--------------|--------|---------|-----|
| `claude-` | `AnthropicClient` | `pip install "accrue[anthropic]"` | `ANTHROPIC_API_KEY` |
| `gemini-` | `GoogleClient` | `pip install "accrue[google]"` | `GOOGLE_API_KEY` |
| anything else | `OpenAIClient` | base install | `OPENAI_API_KEY` |

`base_url=` always means an OpenAI-compatible endpoint, whatever the model name. Keys are read from the environment; load a `.env` with `python-dotenv` first if you use one.

```python
LLMStep("analyze", fields={...}, model="claude-sonnet-5-5")   # AnthropicClient picked for you
```

### Custom clients

```python
from accrue.providers import AnthropicClient, GoogleClient, OpenAIClient

AnthropicClient(api_key=None, http_client=None, timeout=None)
GoogleClient(api_key=None, http_client=None)
OpenAIClient(api_key=None, base_url=None, http_client=None)
```

Pass one with `LLMStep(..., client=client)`. `http_client` is the SDK's async HTTP client (`httpx2.AsyncClient` with current anthropic, openai and google-genai SDKs, `httpx.AsyncClient` with older ones); with one, pass `api_key` explicitly. Check the installed signatures with `help(AnthropicClient)`.

### OpenAI-compatible (Ollama, Groq, Together, ...)

```python
LLMStep("analyze", fields={...}, model="llama3", base_url="http://localhost:11434/v1")
```

`base_url` uses Chat Completions: no web search, no batch, and `json_object` instead of a strict schema.

## Anthropic (Claude 5.x)

- **Thinking is on by default.** Thinking tokens count against `max_tokens` and are billed as output. Accrue's default `max_tokens` is 16000, which leaves room for it. If a row still runs out, accrue fails it with a clear "cut off at max_tokens" error: raise `max_tokens` or lower the effort. On accrue 1.9.1 and earlier the default is 4000, which a thinking model can use up before it writes the JSON, so set `max_tokens=16000` on Claude steps there.
- **Long outputs need a timeout.** The Anthropic SDK refuses a non-streaming request it expects to take over ten minutes, which it works out from `max_tokens` (the line is at roughly 21,000). Above that, set a timeout: `client=AnthropicClient(timeout=600)`.
- **Effort is the main cost control:**
  ```python
  LLMStep("classify", fields={...}, model="claude-haiku-5-5",
          provider_kwargs={"output_config": {"effort": "low"}})
  ```
  Levels: `low`, `medium`, `high`, `xhigh`, `max`. Accrue merges this into its own `output_config`, so the strict JSON schema is kept. Lower effort suits simple fields; for a long list of categories or a judgement call, compare it with the default on the sample before using it. Turning thinking off is model-specific (Haiku 5.5 accepts `{"thinking": {"type": "disabled"}}` at `high` effort or below, Sonnet 5.5's lowest is `{"thinking": {"type": "between_tools"}}`, Opus 5.5 can't turn it off). Check the [thinking docs](https://platform.claude.com/docs/en/build-with-claude/thinking) before using these.
- **No temperature.** Claude 5.x rejects `temperature`, and on API version `2026-10-21` (sent by anthropic SDK 2.x) every model does. Accrue only sends it where it is accepted, so leave `temperature` unset on Claude steps.
- **Prompt caching is automatic.** The system message carries `cache_control`, so rows after the first read the cached prefix. It only works because accrue keeps row data out of the system message; keep `system_prompt_header` row-independent too. Very short system prompts are below the model's minimum cacheable length and aren't cached.
- **Documents:** up to 32 MB per request, base64-encoded (about 24 MB of PDFs).

## OpenAI

```python
# Reasoning effort (o-series, gpt-5.x and later). Not for gpt-4.1.
provider_kwargs={"reasoning": {"effort": "low"}}

# Don't store requests (sensitive data)
provider_kwargs={"store": False}
```

Accrue doesn't send `temperature` to reasoning models, or to `chat-latest` (it rejects any value but the default). Reasoning models work with `batch=True`: accrue sends `max_completion_tokens` and no `temperature`, which the Batch API accepts (checked 2026-11-28). Effort works in either spelling, `reasoning` or `reasoning_effort`, on both routes (after 1.8.0; before that, leave it at the default on batch steps).

## Google

`provider_kwargs` is merged into the Gemini generation config. Grounding uses Google Search.

## Data handling

Rows, and any attached documents, are sent to the model provider. When the data is confidential or personal, tell the user before the first call and let them decide. What you can do:

- Send only the columns the model needs (see "Enrich once, join back" in patterns.md).
- OpenAI: `provider_kwargs={"store": False}` stops requests being stored for the dashboard.
- Keep the data on the user's machine with a local model through `base_url` (Ollama, vLLM). No strict schema, batch or web search there.
- Leave `capture="prompts"` off: it writes prompts and responses to the run log on disk.
- Retention, training use and regional processing depend on the user's own agreement with the provider. Point them to it and don't promise anything on the provider's behalf.
- Web search sends queries built from the row to a search service. Don't ground steps over data that shouldn't leave.

## provider_kwargs in general

Merged into the provider's API call for realtime and batch. **It is part of the cache key**: changing it re-runs the step.

## Grounding / Web Search

### When to enable

| Scenario | Grounding? | Why |
|----------|-----------|-----|
| Time-sensitive data (funding, news, headcount) | Yes | Model knowledge has a cutoff |
| Small or niche companies | Yes | Model unlikely to know them |
| Well-known companies | No | Model knowledge is enough |
| Classifying the row's own text | No | No external data needed |
| Text transformation or extraction | No | Works on existing text |
| Verifying factual claims | Yes | Ground truth matters |

### Configuration

```python
from accrue import GroundingConfig, LLMStep

LLMStep("research", fields={...}, grounding=True)

LLMStep("research", fields={...}, grounding=GroundingConfig(
    allowed_domains=["crunchbase.com", "sec.gov"],
    max_searches=3,
))
```

### Provider behaviour

| Provider | Implementation | Strict JSON schema |
|----------|----------------|--------------------|
| OpenAI | Responses API web search | Kept |
| Anthropic | Web search server tool | Kept |
| Google | Google Search | **Off** for the step |

With the schema off, the model returns JSON as text and accrue parses and validates it, but enums aren't enforced by the decoder. With strict output, Anthropic returns no inline citations, so `sources` lists the search results instead.

Citations go to `sources` (rename with `sources_field=`, or `None` to drop them). Grounding can't be combined with `batch=True`.

## Batch API

50% cheaper, OpenAI and Anthropic.

```python
LLMStep("enrich", fields={...}, batch=True)
```

- Results can take up to 24 hours (`batch_timeout`).
- Only uncached rows are sent. Requests are split by count (`batch_max_requests`) and by size (`batch_max_bytes`).
- Rows that fail in the batch fall back to realtime.
- Google and `base_url` gateways have no batch: the step runs realtime and warns.

| Rows | Latency OK? | Recommendation |
|------|------------|----------------|
| <100 | Any | Realtime |
| 100-500 | Yes | Consider batch |
| >500 | Yes | Batch |
| Any | No | Realtime |

## Cost estimation

Use `pipeline.plan(data, sample_size=3, config=config)`. It runs the sample rows for real (a small, paid cost), then extrapolates the measured tokens to every row. It reports tokens per step in `plan.estimated_cost.steps`. `prompt_tokens` is only the uncached input: the cached system prompt is in `cache_write_tokens` and `cache_read_tokens`, which each provider charges at its own multiple of the input price. The estimate counts a cache write only for the first `max_workers` rows, which start before the cache exists, and a read for the rest. Price all four, using the table above for the per-token prices:

```python
# $/MTok input, $/MTok output, cache-write multiplier, cache-read multiplier.
# Add a line for every model the pipeline uses. Multipliers: Anthropic writes 1.25, reads 0.1 (0.05 on Sonnet 5.5
# and Opus 5.5). For other providers take them from the pricing page; (1.0, 1.0) over-estimates slightly, which is the safe side.
PRICES = {
    "gpt-6-luna": (0.10, 0.50, 1.0, 1.0),
    "claude-haiku-5-5": (0.10, 0.50, 1.25, 0.1),
    "claude-sonnet-5-5": (2.0, 10.0, 1.25, 0.05),
}

plan = pipeline.plan(data, sample_size=3, config=config)
total = 0.0
for name, u in plan.estimated_cost.steps.items():
    if not u.model:
        continue                      # a FunctionStep has no tokens to price
    price_in, price_out, write_mult, read_mult = PRICES[u.model]   # a KeyError beats a silent $0
    total += (
        u.prompt_tokens * price_in
        + u.cache_write_tokens * price_in * write_mult
        + u.cache_read_tokens * price_in * read_mult
        + u.completion_tokens * price_out
    ) / 1e6
print(f"~${total:.2f}")
```

The same loop over `result.cost.steps` prices a finished run. Give the user one rounded figure in their own currency, and call it an estimate.

- Thinking tokens are already in `completion_tokens`.
- Halve batch steps, and estimate them with `batch=False`: `plan()` on a batch step submits a real batch.
- Scale gated (`run_if` / `skip_if`) steps by the share of rows you expect to pass; `plan()` assumes every row runs them.
- A repeat `plan()` over cached rows reports zero; pass `EnrichmentConfig(enable_caching=False)` to re-estimate.
- Add the per-search charge for grounded steps and `web_search()` steps: $10 per 1,000 on Anthropic and OpenAI, $14 per 1,000 on Gemini 3.x after the free allowance. A row can trigger more than one search; cap it on Anthropic with `max_searches`.

## Feature Comparison

| Feature | OpenAI | Anthropic | Google | OpenAI-compatible |
|---------|--------|-----------|--------|-------------------|
| Strict JSON schema | Yes | Yes | Yes | No (`json_object`) |
| Grounding / web search | Yes | Yes | Yes | No |
| Batch API | Yes | Yes | No | No |
| Document attachments | PDF | Yes | PDF | No |
| Prompt caching | Automatic (provider) | Automatic (accrue sets `cache_control`) | Automatic on long prompts (provider) | Varies |
| Reasoning / thinking | o-series, gpt-5.x and later | On by default on 5.x | Model-dependent | Varies |
