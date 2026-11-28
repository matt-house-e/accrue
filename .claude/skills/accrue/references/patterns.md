# Pipeline Architecture Patterns

Every snippet assumes `import pandas as pd` and `from accrue import ...` for the names it uses. Check signatures with `help()` if in doubt.

## Single-Step Enrichment

All fields related, same model, same grounding, no dependencies.

```python
import pandas as pd
from accrue import Pipeline, LLMStep, EnrichmentConfig

pipeline = Pipeline([
    LLMStep("qualify",
        system_prompt_header="You are qualifying B2B accounts for sales outreach.",
        fields={
            "industry": {"prompt": "Primary industry", "enum": ["Fintech", "Healthcare", "Retail", "Other"]},
            "employee_count": {"prompt": "Estimated headcount", "examples": ["500+"]},
            "icp_fit": {"prompt": "ICP fit assessment", "enum": ["Strong", "Moderate", "Weak"]},
            "summary": "One-sentence summary, under 25 words",
        },
        model="gpt-4.1-mini",
    ),
])

config = EnrichmentConfig(enable_checkpointing=True)   # caching is already on
data = pd.read_csv("accounts.csv")                      # run() takes data, not a path
result = pipeline.run(data, config=config, output_file="enriched.csv")
print(result.summary())
```

## Gate Pattern (Cost Optimisation)

A cheap classifier decides which rows get the expensive step. If 30% qualify, the expensive step costs 30% of what it would.

```python
pipeline = Pipeline([
    LLMStep("classify",
        fields={
            "tier": {
                "prompt": "Company tier. Enterprise = >1000 employees or >$100M revenue. "
                          "Mid-Market = 100-1000 employees. SMB = <100 employees.",
                "enum": ["Enterprise", "Mid-Market", "SMB"],
            },
        },
        model="claude-haiku-5-5",
        max_tokens=16000,
    ),
    LLMStep("deep_research",
        fields={
            "competitive_landscape": "Competitive position in two sentences, or null",
            "growth_signals": {"prompt": "Recent funding, hiring or expansion", "type": "List[String]"},
        },
        depends_on=["classify"],
        run_if=lambda row, prior: prior.get("tier") == "Enterprise",
        model="claude-sonnet-5-5",
        max_tokens=16000,        # Claude 5.x thinks by default; leave room
        grounding=True,
    ),
])
```

Get the cost from `pipeline.plan(data, sample_size=3)`, not a hand formula. `plan()` costs the gated step as if every row passes: multiply it by the share you expect to pass, and pick sample rows where at least one does, or its estimate is zero.

## Fan-Out (Parallel Independent Steps)

Steps with no `depends_on` between them run in parallel.

```python
pipeline = Pipeline([
    LLMStep("firmographics", fields={
        "industry": {"prompt": "Primary industry", "enum": ["Software", "Finance", "Other"]},
        "hq_location": "Headquarters city and country",
    }),
    LLMStep("technographics", fields={
        "tech_stack": {"prompt": "Known technologies used", "type": "List[String]"},
    }, grounding=True),
    LLMStep("news", fields={
        "recent_news": "Most recent significant company news, under 50 words, or null",
    }, grounding=True),
    # Waits for all three
    LLMStep("synthesize", fields={
        "icp_fit": {"prompt": "Overall ICP fit from the firmographics, tech stack and news",
                    "enum": ["Strong", "Moderate", "Weak"]},
        "outreach_angle": "Suggested sales angle, one sentence",
    }, depends_on=["firmographics", "technographics", "news"], model="gpt-6.2-sol"),
])
```

If any of the three fails on a row, `synthesize` is skipped on that row (see [Failure handling](#failure-handling)).

## Chain Pattern (Internal Fields)

`__` fields pass context to later steps and are dropped from the output.

```python
pipeline = Pipeline([
    LLMStep("company_research", fields={
        "__company_context": "Company background: products, market position, recent developments. 2-3 paragraphs.",
        "company_size": {"prompt": "Size category", "enum": ["Startup", "SMB", "Mid-Market", "Enterprise"]},
    }, grounding=True),
    LLMStep("person_research", fields={
        "role_fit": {"prompt": "Relevance of this person's role to our product, given the company context",
                     "enum": ["High", "Medium", "Low"]},
        "personalization": "One sentence tailored to the person and their company",
    }, depends_on=["company_research"]),
])
```

## Search Then Analyse (`web_search`)

`grounding=True` is simpler for most pipelines. `web_search()` returns a function for a `FunctionStep` that searches on its own (Anthropic, OpenAI or Google, picked from the model name), so the analysis step can run with `batch=True` at 50% off and the research is cached separately: a prompt change doesn't search again.

```python
from accrue import FunctionStep, LLMStep, Pipeline, web_search

pipeline = Pipeline([
    FunctionStep("research",
        fn=web_search("Research {company}: market position, competitors, recent news",
                      model="claude-haiku-5-5"),
        fields=["__web_context", "sources"],
    ),
    LLMStep("analyze", fields={
        "market_position": {"prompt": "Market position", "enum": ["Leader", "Challenger", "Niche", "Unknown"]},
    }, depends_on=["research"], model="claude-sonnet-5-5", batch=True),
])
```

## Conditional Enrichment (`run_if` / `skip_if`)

Predicates take `(row, prior_results)`; `prior_results` holds the outputs of the `depends_on` steps.

```python
LLMStep("enrich",
    fields={"summary": "Company summary"},
    skip_if=lambda row, prior: not row.get("company_name") or not row.get("website"),
)
```

Tiered:

```python
pipeline = Pipeline([
    LLMStep("classify", fields={"priority": {"prompt": "Priority tier", "enum": ["High", "Medium", "Low"]}}),
    LLMStep("basic_info", fields={"summary": "One-sentence summary"},
        depends_on=["classify"],
        skip_if=lambda row, prior: prior.get("priority") == "Low"),
    LLMStep("premium_research", fields={"buying_signals": {"prompt": "Active buying signals", "type": "List[String]"}},
        depends_on=["classify"],
        run_if=lambda row, prior: prior.get("priority") == "High",
        model="gpt-6.2-sol", grounding=True),
])
```

Rows a predicate skips get each field's `default` (or `None`), and read `"skipped"` in `result.row_status`. A step that depends on a skipped cell is skipped too, with `None` fields.

## FunctionStep for Pre/Post Processing

`fn` takes one argument, a `StepContext`, and returns a dict. Sync or async.

```python
from accrue import FunctionStep, LLMStep, Pipeline, StepContext

def clean_domain(ctx: StepContext) -> dict:
    website = ctx.row.get("website") or ""
    domain = website.replace("https://", "").replace("http://", "").replace("www.", "").strip("/")
    return {"clean_domain": domain}

async def compute_score(ctx: StepContext) -> dict:
    weights = {"Strong": 3, "Moderate": 2, "Weak": 1}
    score = weights.get(ctx.prior_results.get("icp_fit"), 0)
    if ctx.prior_results.get("signals"):
        score += 1
    return {"composite_score": score}

pipeline = Pipeline([
    FunctionStep("clean", fn=clean_domain, fields=["clean_domain"]),
    LLMStep("enrich", fields={
        "icp_fit": {"prompt": "ICP fit", "enum": ["Strong", "Moderate", "Weak"]},
        "signals": {"prompt": "Buying signals", "type": "List[String]"},
    }, depends_on=["clean"]),
    FunctionStep("score", fn=compute_score, fields=["composite_score"], depends_on=["enrich"]),
])
```

Bump `cache_version="v2"` on a FunctionStep when you change its logic, or the cache serves the old results.

## Documents (PDFs)

Put a `Document`, a file path, bytes, or a list of them in a column and name it in `attachments=`. Anthropic only.

```python
import pandas as pd
from accrue import Document, LLMStep, Pipeline

data = pd.DataFrame({
    "supplier": ["Acme"],
    "invoice": [Document.from_path("invoices/acme.pdf")],   # or just the path string
})
pipeline = Pipeline([
    LLMStep("extract", fields={
        "total": {"prompt": "Invoice total including tax", "type": "Number"},
        "due_date": {"prompt": "Payment due date", "type": "Date", "format": "YYYY-MM-DD"},
    }, model="claude-sonnet-5-5", attachments="invoice", max_tokens=16000),
])
```

The column is left out of the prompt's row data. The cache key hashes the file's bytes, so an edited PDF at the same path re-runs.

## Failure handling

- **Dependents skip a failed row.** If a `depends_on` step errored or was skipped on a row, the step doesn't run there: fields `None`, status `"skipped"`, no cost. Add `run_on_upstream_error=True` to a step that should run anyway (a logger, a fallback).
- **Per-cell status:** `result.row_status` has one column per step with `"ok"` / `"error"` / `"skipped"`.
  ```python
  bad = result.row_status.eq("error").any(axis=1)
  ```
- **Heal only the failures:** with `enable_checkpointing=True`, `pipeline.retry_failed(data, config=config)` re-runs just the failed cells (and their dependents for those rows). Narrow it with `rows=` or `steps=`.

## Batch Mode

For large datasets when latency doesn't matter: 50% cheaper. OpenAI and Anthropic.

```python
pipeline = Pipeline([LLMStep("enrich", fields={"summary": "One-sentence summary"}, batch=True)])
config = EnrichmentConfig.for_batch()     # caching + checkpointing, 24h timeout
result = pipeline.run(data, config=config)
```

- Only uncached rows go into the batch.
- Requests are split into several batches by count (`batch_max_requests`, default 50,000) or size (`batch_max_bytes`, default the provider's limit), whichever is hit first.
- Rows that fail in the batch fall back to realtime calls.
- Can't be combined with `grounding`. On a client without batch support (Google, `base_url` gateways) the step runs realtime and warns.

## Watching a run

```python
result = pipeline.run(data, config=config, run_log=True)   # .accrue/runs/<run_id>.jsonl
```

Then `accrue watch` (from `pip install "accrue[ui]"`) shows the run live. Add `capture="prompts"` to also log rendered prompts and responses (often personal data, so it is off by default).

## Iterating on prompts

```python
import accrue

before = pipeline_v1.run(data)
after = pipeline_v2.run(data)
print(accrue.compare(before, after, label_a="v1", label_b="v2").summary())
```

`result.report()` lists suspicious patterns in a single run (enum collapse, refusal phrases, retry storms, cache thrash, length anomalies).

## Repeated runs for reliability

Some cells change between runs even at low temperature, because the source is ambiguous. For fields that matter, run two or three times and vote:

```python
import accrue

runs = [pipeline.run(data, config=EnrichmentConfig(cache_dir=f".accrue/run-{i}")) for i in range(3)]
merged = accrue.merge_runs(runs)
merged.data.to_csv("merged.csv", index=False)
merged.needs_review       # cells without a majority
```

Each run needs its own `cache_dir`; otherwise runs 2 and 3 replay run 1 from the cache.

## Incremental Enrichment

Changing a step's fields, prompts, model or `provider_kwargs` changes its cache key, so every row of that step re-runs. To add fields without paying again for the old ones, add a new step:

```python
pipeline_v2 = Pipeline([
    LLMStep("basic", fields={"industry": "...", "size": "..."}),            # unchanged: all cache hits
    LLMStep("scoring", fields={"icp_fit": "..."}, depends_on=["basic"]),   # only this calls the API
])
```

Cache entries expire after `cache_ttl` (default one hour). Raise it, or set `0`, when iterating over several days.

## Configuration by Scale

| Rows | Workers | Checkpoint | Batch |
|------|---------|------------|-------|
| 10 | 10 | No | No |
| 100 | 10 | No | No |
| 1,000 | 20 | Yes | Consider |
| 10,000 | 50 | Yes | Yes |
| 50,000 | 100 | Yes | Yes |

Caching is on at every scale. Time depends on the model and thinking effort: time the `plan()` sample and scale it.
