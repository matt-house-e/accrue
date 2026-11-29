# Pipeline Architecture Patterns

Every snippet assumes `import pandas as pd` and `from accrue import ...` for the names it uses. Check signatures with `help()` if in doubt.

Contents: [Single step](#single-step-enrichment) · [Enrich once, join back](#enrich-once-join-back) · [Gate](#gate-pattern-cost-optimisation) · [Fan-out](#fan-out-parallel-independent-steps) · [Chain](#chain-pattern-internal-fields) · [Search then analyse](#search-then-analyse-web_search) · [Conditional](#conditional-enrichment-run_if--skip_if) · [FunctionStep](#functionstep-for-prepost-processing) · [Documents](#documents-pdfs) · [Checkable answers](#checkable-answers-evidence-and-a-review-queue) · [Failure handling](#failure-handling) · [Batch](#batch-mode) · [Watching a run](#watching-a-run) · [Iterating on prompts](#iterating-on-prompts) · [Checked rows](#measure-against-checked-rows) · [Repeated runs](#repeated-runs-for-reliability) · [Incremental](#incremental-enrichment) · [Settings by scale](#configuration-by-scale)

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
            "employee_band": {"prompt": "Headcount band", "enum": ["1-50", "51-500", "501-5000", "5000+", "Unknown"]},
            "icp_fit": {"prompt": "ICP fit assessment", "enum": ["Strong", "Moderate", "Weak"]},
            "summary": "One-sentence summary, under 25 words",
        },
        model="gpt-6-luna",
    ),
])

config = EnrichmentConfig(enable_checkpointing=True)   # caching is already on
data = pd.read_csv("accounts.csv")                      # run() takes data, not a path
result = pipeline.run(data, config=config, output_file="enriched.csv")
print(result.summary())
```

## Enrich once, join back

When many rows share the thing being enriched (contacts at the same company, SKUs with the same description), enrich the distinct inputs and merge the answers back. The cache key covers the whole row, so rows that differ only by an ID are separate paid calls unless you do this.

```python
contacts = pd.read_csv("contacts.csv")
keys = ["company_name", "domain"]                     # what the model needs to see
companies = contacts[keys].drop_duplicates().dropna(subset=["domain"]).reset_index(drop=True)

result = pipeline.run(companies, config=config, output_file="companies_enriched.csv")
out = contacts.merge(result.data, on=keys, how="left")   # back to one row per contact
out.to_csv("contacts_enriched.csv", index=False, encoding="utf-8-sig")
```

Give `plan()` the distinct frame (`companies`), so its estimate is for the calls that will be made. The same shape keeps columns the model doesn't need, such as emails, out of the prompt.

- Key on the columns the answer depends on, and nothing else.
- Blank keys don't match in a merge. Fill them first (`fillna("")`), or leave those rows out and report them.
- Check `len(out) == len(contacts)` after the merge: a key that isn't unique in the enriched frame multiplies rows.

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
            "competitive_landscape": {"prompt": "Competitive position in two sentences, or `unknown` if nothing reliable is found",
                                      "default": None},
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
        "recent_news": {"prompt": "Most recent significant company news, under 50 words, or `unknown` if none is found",
                        "default": None},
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

`__` fields pass context to later steps and are dropped from the output. They work from a `FunctionStep` (as `web_search()` does below). In accrue 1.7.0 and earlier, an `LLMStep`'s strict JSON schema is built without them and allows no extra keys, so set `structured_outputs=False` on a step that must write one, or give the field an ordinary name and drop the column afterwards. Later releases include them in the schema. Check the first sample row: if the next step's answers ignore the context, this is why.

```python
pipeline = Pipeline([
    LLMStep("company_research", fields={
        "__company_context": "Company background: products, market position, recent developments. 2-3 paragraphs.",
        "company_size": {"prompt": "Size category", "enum": ["Startup", "SMB", "Mid-Market", "Enterprise", "Unknown"]},
    }, grounding=True),
    LLMStep("person_research", fields={
        "role_fit": {"prompt": "Relevance of this person's role to our product, given the company context",
                     "enum": ["High", "Medium", "Low"]},
        "personalization": "One sentence tailored to the person and their company",
    }, depends_on=["company_research"]),
])
```

## Search Then Analyse (`web_search`)

`grounding=True` is simpler for most pipelines. `web_search()` returns a function for a `FunctionStep` that searches on its own (Anthropic, OpenAI or Google, picked from the model name), so the analysis step can run with `batch=True` at 50% off and the research is cached separately: a prompt change in the analysis step doesn't search again. The research cache does not notice a change to the query text or model, so pass `cache_version="v2"` to the `FunctionStep` when you edit either.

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

Put a `Document`, a file path, bytes, or a list of them in a column and name it in `attachments=`. Accrue sends them through Anthropic, OpenAI and Gemini models (PDFs only on OpenAI and Gemini), but not through `base_url`. On accrue 1.8.0 and earlier, Anthropic models only. One row per thing you want answers about: a contract and its amendments go on the same row as a list.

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

The column is left out of the prompt's row data. The cache key hashes the file's bytes, so an edited PDF at the same path re-runs. PDFs cost far more tokens than a row of text, so always measure with `plan()` first.

## Checkable answers (evidence and a review queue)

For work someone will sign off, pair each value with the words it came from, let absent values be empty, and send disagreements to a person.

```python
from typing import Literal
from pydantic import BaseModel
import accrue
from accrue import EnrichmentConfig, LLMStep, Pipeline, describe_from_specs

class Terms(BaseModel):
    term_months: float | None
    term_quote: str
    auto_renewal: Literal["yes", "no", "not stated"]
    auto_renewal_quote: str

specs = {
    "term_months": "Initial term in months. null if the contract has no fixed term.",
    "term_quote": "The sentence the term was taken from, copied exactly, with its clause number. Empty string if there is none.",
    "auto_renewal": "Does the contract renew automatically unless notice is given?",
    "auto_renewal_quote": "The sentence that answers the renewal question, copied exactly, with its clause number. Empty string if there is none.",
}
pipeline = Pipeline([
    LLMStep("terms", fields=specs, model="claude-sonnet-5-5", max_tokens=16000, attachments="files",
            system_prompt_header="Answer only from the attached documents. Where an amendment changes a term, the amendment wins.",
            schema=describe_from_specs(Terms, specs), structured_outputs=True),
])

runs = [pipeline.run(rows, config=EnrichmentConfig(cache_dir=f".accrue/run-{i}", cache_ttl=0)) for i in range(3)]
# with enable_checkpointing=True, give each run its own checkpoint_dir as well
merged = accrue.merge_runs(runs, fields=["term_months", "auto_renewal"])
merged.needs_review        # cells with no majority: the review queue
```

- Vote on the values, not the quotes: quotes differ in wording between runs without the answer differing.
- `merge_runs` votes on enums, numbers, booleans and dates. For free-text `String` fields it keeps the first run's answer and does not flag disagreement, so pass `resolve={"field": "majority"}` (with a `key=` that normalises case and spacing) for a text field you want voted on.
- Also review rows where a value is present but its quote is empty.
- Three runs cost three times as much. Say so, and offer one run plus a hand check of a sample as the cheaper option.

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

## Measure against checked rows

When results will be acted on without review, or the prompts will keep changing, keep a file of rows a person has checked: the key column plus the right answer for each field, with the cell left empty where the right answer is "not there". 20 to 50 rows is enough to start. Choose them to cover the hard cases as well as the easy ones, and add any row that later turns out wrong.

```python
checked = pd.read_csv("checked.csv")                  # contract_id, notice_days, governing_law, ...
sample = data[data["contract_id"].isin(checked["contract_id"])]
result = pipeline.run(sample, config=config)          # cached, so the full run doesn't pay for these again
got = result.data.merge(checked, on="contract_id", suffixes=("", "_right"))

def same(a, b):
    if pd.isna(a) or pd.isna(b):
        return bool(pd.isna(a) and pd.isna(b))        # both empty counts as right
    try:
        return abs(float(a) - float(b)) < 1e-9
    except (TypeError, ValueError):
        return str(a).strip().lower() == str(b).strip().lower()

for field in [c for c in checked.columns if c != "contract_id"]:
    right = [same(a, b) for a, b in zip(got[field], got[f"{field}_right"])]
    print(f"{field}: {sum(right)}/{len(right)} right")
    print(got.loc[[not r for r in right], ["contract_id", field, f"{field}_right"]])
```

Report the score for each field, not one overall figure: one weak field hides behind four strong ones. Score again after any change to a prompt or a model, and before switching to a cheaper model. Exact matching suits numbers, dates, enums and yes/no fields. Free text has to be read, so leave those columns out of the file.

## Repeated runs for reliability

Some cells change between runs even at low temperature, because the source is ambiguous. For fields that matter, run two or three times and vote:

```python
import accrue

runs = [pipeline.run(data, config=EnrichmentConfig(cache_dir=f".accrue/run-{i}")) for i in range(3)]
merged = accrue.merge_runs(runs)
merged.data.to_csv("merged.csv", index=False)
merged.needs_review       # cells without a majority (free-text String fields are not voted on by default)
```

Each run needs its own `cache_dir`; otherwise runs 2 and 3 replay run 1 from the cache. If checkpointing is on, give each its own `checkpoint_dir` too, for the same reason.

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
| 1,000 | 20 | Yes | If nobody is waiting |
| 10,000 | 50 | Yes | Yes |
| 50,000 | 100 | Yes | Yes |

Caching is on at every scale. Time depends on the model and thinking effort: time the `plan()` sample and scale it.
