---
name: accrue-data-enrichment
description: "Enrich a CSV, spreadsheet, pandas DataFrame or folder of documents with an LLM: classify, extract, tag, score, summarise or research every row and add the answers as new columns. Use for data enrichment, structured extraction, batch LLM jobs over many rows, web research per row, lead or company enrichment, cleaning or categorising a dataset, or building an LLM enrichment pipeline in Python with Accrue. Estimates the cost and tries a few rows before the full run. Works with OpenAI, Anthropic (Claude) and Google Gemini."
---

# Accrue pipeline builder

Accrue runs an LLM over every row of a table, or every document in a folder, and writes typed columns back. Your job is to turn what the user wants into a small pipeline, prove it on a few rows, say what the full run will cost, run it, and leave them with results they can trust.

A good session ends with four things:

- answers on a handful of real rows that the user has looked at
- a cost estimate they agreed to before the money was spent
- the output saved to a file, with failed or doubtful rows pointed out
- one short script (`enrich.py`) that can be run again next month

The steps below are the usual order, not a checklist. Skip what the request already settles, and go back a step when the sample answers look wrong.

## The installed package is the source of truth

This file describes accrue 1.9. Signatures change between releases, so check before writing code, and trust `help()` over anything written here:

```bash
python -c "import accrue; print(accrue.__version__); print(sorted(accrue.__all__))"
python -c "import accrue; help(accrue.LLMStep)"   # likewise Pipeline.run, Pipeline.plan, EnrichmentConfig
```

If accrue is missing or older than 1.9, install it with the extra for the provider in use: `pip install -U accrue` (OpenAI), `"accrue[anthropic]"` (Claude), `"accrue[google]"` (Gemini). Python 3.10+.

The provider follows the model name, and so does the API key: `claude-*` needs `ANTHROPIC_API_KEY`, `gemini-*` needs `GOOGLE_API_KEY`, anything else needs `OPENAI_API_KEY`. Choose a model the user has a key for. Accrue does not load `.env` itself, so a script that relies on one starts with `from dotenv import load_dotenv; load_dotenv()`. Don't ask for a key in chat: it would end up in the transcript.

**If no key is set**, look at the data and agree the fields first (steps 1 and 2 cost nothing). Then, before any paid call, tell the user:

- **Why they need one.** Accrue calls the provider's API directly. A Claude or ChatGPT subscription doesn't cover that: an API key is billed separately, by usage, and may need prepaid credit.
- **What their job is likely to cost.** `plan()` makes real calls, so it can't run yet. Work it out from their data: rows to send × (instructions and row text, at about 4 characters a token, plus the expected answer), priced for the model you chose from [providers.md](references/providers.md#models-and-prices). Count PDFs, web searches and multiple steps where the job has them. Show the row count and the model behind the figure, call it rough, and say `plan()` will measure it on a few rows before the full run. Don't quote a figure from another dataset.
- **Where to get it:** [OpenAI](https://platform.openai.com/api-keys), [Anthropic](https://platform.claude.com/settings/keys) or [Google](https://aistudio.google.com/apikey). Recommend one provider that suits the job.
- **How to set it.** Give the command for their shell with a placeholder, to run in their own terminal: `export OPENAI_API_KEY="..."`, or `$env:OPENAI_API_KEY = "..."` in PowerShell. Then they restart the agent from that terminal so it sees the key. If they use Claude Code on a subscription, warn them that `ANTHROPIC_API_KEY` overrides it: Claude Code's own usage is then billed to the API, after a one-time prompt in interactive sessions and without asking under `claude -p`. `/status` shows which is in use. For a Claude model, use another name, such as `ACCRUE_ANTHROPIC_API_KEY`, and pass `api_key=os.environ["ACCRUE_ANTHROPIC_API_KEY"]` to each `LLMStep`.

Then wait until they have set it. Check that the variable exists without printing its value.

Install errors, proxies, certificates and sandbox problems are in [troubleshooting.md](references/troubleshooting.md).

## Read the user before the data

The people who use this range from engineers who will edit the script to people who have never run Python and want a spreadsheet back. Work out which you have from how they write, and adjust.

- **Do what they already specified.** If the request names the file, the fields and "try 5 rows then run the rest", do that. State your assumptions in a line and carry on, without asking them to confirm what they just said.
- **Ask only what changes the design**, two or three questions at most, each with a proposal attached ("I'd suggest these eight categories, change any you like"). A proposal is easier to correct than a blank question. What usually matters: what the output is for, what each field should mean on the awkward cases, and what should happen when the answer isn't in the data.
- **Decide the plumbing yourself**: model, workers, caching, checkpointing, batch. Say what you chose and why in a line. Don't ask about API tiers or worker counts.
- **For someone non-technical**, use their words. Say "about £2" and "it saves progress, so a crash doesn't cost twice", not tokens and checkpointing. Run it for them and hand back a file that opens in Excel.
- **For an engineer**, show the script and the trade-offs you made, and let them run it if they prefer.

One thing holds for everyone: say what a paid step will roughly cost before you run it, including the small sample.

## 1. Look at the data

Read the header, the row count and a few rows. Don't load a large file into the conversation.

- **Every column of a row is sent on every call.** Pass only the columns the model needs, plus a key to join back on. It costs less, the answers are less noisy, and personal data that isn't needed (emails, phone numbers) stays at home.
- **Enrich each distinct thing once.** If 12,000 contact rows cover 4,000 companies, or 5,000 listings repeat 300 descriptions, build a frame of the distinct inputs, enrich that, and merge the answers back. The cache does not do this for you: its key covers the whole row, so two rows that differ only by an ID are two paid calls. See [patterns.md](references/patterns.md#enrich-once-join-back).
- **Rows with nothing to read** (empty text, no domain) should be skipped with `skip_if`, not sent. Tell the user how many there are.
- **Documents.** One row per thing to extract, with a column holding its file path or paths (a contract and its amendments belong on one row). Give each row only the documents that answer it, in a sensible order, and say in the row what each one is ("base contract", "amendment, 2024"). Given a whole folder, the model takes answers from the wrong file. If you can't tell which files belong to a row, add a cheap selection step first.
- **Sensitive data.** The rows go to the model provider. If the data is confidential, say so before the first call and let the user decide. Options are in [providers.md](references/providers.md#data-handling).

## 2. Design the fields

This step decides the quality of everything after it. Each field is a spec with `prompt` and optionally `type`, `format`, `enum`, `examples`, `bad_examples`, `default` ([api.md](references/api.md#fieldspec)). Show the user the fields as a small table before spending anything.

- **Prefer a closed set to free text.** An `enum` can be counted, filtered and compared between runs. Free text can't.
- **Write the decision rule into the prompt**, with the boundary cases. "Urgent = no service, or a repeat contact about the same fault" beats "How urgent is it?". The model has only the prompt and the row: it cannot know your thresholds.
- **Say where the answer may come from.** By default the model may fill a value from what it knows when the row doesn't contain it. That suits research (a company name in, its industry out) and is wrong for extraction, where a value that isn't on the page should come back empty. For extraction pass `outside_knowledge=False` to the step. It greatly reduces filling from memory but isn't a guarantee, so check extraction that matters. On accrue 1.8.0 and earlier that argument doesn't exist: put "Use only the text in the row. Do not use outside knowledge." in `system_prompt_header`, and check the sample closely, because the header is not reliably followed on Claude and Gemini models.
- **Ask for the raw fact, and compute the rest in code.** Extract the price, the pack size and whether VAT is included, then do the division in a `FunctionStep` or pandas. Models are unreliable at arithmetic, and code can be checked. The same goes for the user's rules and thresholds ("urgent = no service, or a second contact within 7 days"): extract the facts and apply the rule in code. Code gives the same answer every time, and when the rule changes you recompute without paying for the reads again. Only code a rule the user gave you, show it to them in plain words beside the fields, and keep it at the top of the script where they can change it.
- **Keep it to fields that drive a decision.** Each one costs tokens on every row and is one more thing to check.

### When the answer isn't there

A model that has no way to say "not stated" will invent something, and an invented value is worse than a blank because nobody can tell it apart from a real one. Telling the model to "return null" is not enough, because the schema accrue builds from field specs requires a value unless you make room for an empty one. How to leave room depends on the field:

| Field | How to allow "not there" |
|-------|--------------------------|
| `enum` | Add a member: `"Unknown"`, `"Not stated"`, or `"Other"` for things outside the list |
| Free text (`String`) | Say "or `unknown` if it is not stated" and set `"default": None`; accrue turns that phrase into an empty cell |
| `List[String]` | An empty list |
| `Number`, `Boolean`, `Date` | Set `"default": None` on the spec and say "null if not stated" in the prompt. On accrue 1.7.0 and earlier that has no effect for these types (the schema demands a value, so a listing with no price still gets a number): there, use a Pydantic model with `float \| None` as `schema=` (below) |

A custom `schema=` is also the way to get nested objects, or exact control of the types:

```python
from pydantic import BaseModel
from accrue import LLMStep, describe_from_specs

class Listing(BaseModel):
    unit_price_gbp: float | None
    warranty_years: float | None

specs = {
    "unit_price_gbp": "Price per single item ex VAT, in pounds. null if no price is given (for example 'POA').",
    "warranty_years": "Warranty length in years. null if not stated.",
}
LLMStep("extract", fields=specs,
        schema=describe_from_specs(Listing, specs), structured_outputs=True)
```

With `schema=`, the types and allowed values come from the model class (use `Literal[...]` for a closed set), and the specs supply the prompts. Both arguments shown are needed: `structured_outputs=True` enforces the schema, and `describe_from_specs` puts each prompt where the model reads it.

### When someone will check the answers

- **Ask for the evidence next to the value**: a `*_quote` field holding the sentence the answer came from (and for documents, the page or clause). A reviewer can check a quote in seconds, and a missing quote is a signal in itself.
- **Don't ask the model how confident it is.** Self-reported confidence looks useful and tracks accuracy poorly. Use agreement between repeated runs instead (`merge_runs`, step 7), or the evidence field.
- For web research, keep the `sources` column that grounding adds.

## 3. Shape the pipeline

Start with one step. Split only for a reason:

- a later field needs an earlier answer (`depends_on`)
- a cheap step can rule rows out before an expensive one (`run_if` / `skip_if`), which is usually the biggest saving available
- fields need different models, or only some need web search
- the fields are independent groups, which can run in parallel
- a field's rule is likely to change (a threshold someone hasn't settled): in its own step, a change re-pays only that step

A step skips any row where a step it depends on failed or was skipped, so nothing is paid for calls on missing inputs. Code for each shape, including documents, web search and batch, is in [patterns.md](references/patterns.md). Read it when the job needs more than one step.

## 4. Choose the model and settings

Read [providers.md](references/providers.md) before naming a model or quoting a price. It is the one place model names and prices are kept, and each row carries the date it was last checked. If that date is more than about two months old, or the user asks for a model that isn't listed, check the provider's pricing page (linked there) and say if you couldn't.

- Start with the cheapest model that suits the job. Classification and extraction from short text rarely need more. Move up when the sample answers are wrong in ways a better prompt doesn't fix.
- Most current models reason before answering, and those tokens are billed as output. For simple fields (yes/no, a short list, a value copied from the text) set the effort low. Leave it at the default for a long list of categories or a judgement call, where low effort costs accuracy; if unsure, try both on the sample. The exact setting for each provider is in providers.md.
- **Batch** (`batch=True`) halves the price and takes up to a day. Offer it when the job is large and nobody is waiting.
- **Web search** (`grounding=True`) is for facts the row doesn't contain and the model may not know: recent news, small companies. It costs per search and is slower, so put it behind a gate where you can.
- Caching is on by default: unchanged rows cost nothing on a re-run. Entries expire after an hour unless `cache_ttl` is raised (`0` keeps them), which is worth doing whenever the work will span more than a sitting.
- Turn on `enable_checkpointing=True` for anything over a few hundred rows. A crash then resumes, and `retry_failed()` can redo only the failures.

## 5. Try a few rows

`pipeline.plan(data, sample_size=5, config=config)` runs the first rows for real, then scales the measured tokens to the whole table. It is the trial and the estimate in one. It makes paid calls, so say so first.

Sample before every full run, even when the user has already agreed a budget: a budget says how much may be spent, not that the estimate is right. If the job runs as separate passes (a cheap triage or selection pass, then the reading), sample and cost each pass before its full run, and do repeated runs for `merge_runs` only after the user has seen what one run costs.

```python
plan = pipeline.plan(data, sample_size=5, config=config)
print(plan.summary())                 # prompt, schema, sample outputs, token estimate
for row_in, row_out in zip(plan.sample_rows, plan.sample_outputs):
    print(row_in, "->", row_out)
```

Then show the user two things: the sample answers beside their inputs, and the estimated cost in money.

- `plan()` reports tokens. Convert them with the formula in [providers.md](references/providers.md#cost-estimation), give a rounded figure ("about £3"), and call it an estimate.
- Five rows is a small sample when the model thinks: output tokens vary a lot between rows, so the estimate can miss in either direction. On a large job, sample about 20 rows, or give the estimate as a range.
- It takes the first rows. If the file is sorted, or the first rows all look alike, run a varied handful through `pipeline.run()` first and look at those as well. They are cached, so they aren't paid for twice.
- A gated step is costed as if every row passes. Scale it by the share you expect, and make sure at least one sample row passes the gate or its estimate is zero.
- A step with `batch=True` submits a real batch and can take hours. Build the pipeline with `batch=False` for the trial, then switch it on and halve the estimate.
- If you enriched distinct rows only (step 1), give `plan()` the distinct frame, so the estimate is for the calls that will be made.
- If every sample row fails on a step (a missing key does this), there is nothing to scale from: `plan.unestimated_steps` lists it and the total leaves it out. Fix the failure and plan again.
- A second `plan()` over rows that are already cached reports zero. Pass `EnrichmentConfig(enable_caching=False)` to measure again.

If the answers are wrong, fix the field prompts and try again before scaling: a mistake costs pennies here and the whole budget later. When accuracy matters (legal, financial, anything that will be acted on without review), ask the user to check 20 to 50 rows by hand before the full run. Save those rows with the right answers as a file, score each field against them, and report the numbers ([patterns.md](references/patterns.md#measure-against-checked-rows)). Keep the file: it is how the next prompt or model change gets measured. When the model and a checked row disagree, look at the source before changing the prompt: the checked row is wrong more often than you'd expect. A small one-off job doesn't need this; reading the sample is enough.

## 6. Run the rest

Go ahead once the user has seen the sample and the cost. If they asked up front for "try a few, then run it all", their go-ahead is already given, unless the estimate is far above what they would expect.

```python
import pandas as pd
from accrue import EnrichmentConfig, LLMStep, Pipeline

data = pd.read_csv("input.csv")          # run() takes a DataFrame or list[dict], not a path
pipeline = Pipeline([LLMStep("tag", fields={...})])
config = EnrichmentConfig(enable_checkpointing=True, cache_ttl=0)

result = pipeline.run(data, config=config, output_file="enriched.csv")
print(result.summary())
failed = result.row_status.eq("error").any(axis=1)
print(f"{failed.sum()} of {len(failed)} rows had a failure")
```

- `output_file` writes before `run()` returns, so a bug later in the script can't lose a paid run. If you merge the answers back onto the original rows, save that merged file as well.
- **If you run it**, run it in the background for anything long and check on it. Don't pass `confirm=True`: it waits for typed input and fails without a terminal. You have already asked in chat.
- **If the user runs it**, add `confirm=True` so the script shows the plan and asks before the full run, and give them the exact command.
- For a file that will be opened in Excel, write it with `result.data.to_csv(path, index=False, encoding="utf-8-sig")`, or accented characters and £ signs come out garbled.
- `run_log=True` records every row's outcome so the run can be watched with `accrue watch` or examined afterwards. Suggest it for long or important runs.

## 7. Check the results and hand over

A run that finishes is not the same as a run that is right. Before reporting back:

- Count failures from `result.row_status`, and redo only those with `pipeline.retry_failed(data, config=config)` (needs checkpointing).
- Read `result.report()`. It flags patterns that mean a prompt is off: one enum value swallowing everything, refusal phrases, lengths out of line.
- Look at 10 to 20 output rows yourself, including some from the middle and the end.
- For fields that matter, run the pipeline two or three times with separate `cache_dir`s and combine them with `accrue.merge_runs()`. Cells where the runs disagree are the ones a person should review.

Then tell the user where the file is, how many rows were filled, failed or skipped and why, what it cost (convert `result.cost` the same way as the estimate), which rows deserve a second look, and how to run it again. The cache is local (`~/.cache/accrue` by default), so a rerun on another machine pays again.

## Changing a pipeline that already exists

Editing a step's fields, prompts, model or `provider_kwargs` changes its cache key, so that step is paid for again on every row. To add fields, add a new step and the old ones stay cached. After a prompt change, `accrue.compare(before, after).summary()` shows which rows and fields moved, but not whether they got better. If there is a file of checked rows, score against it before and after: that is how to tell an improvement from a reshuffle. Some cells move between identical runs anyway. When tuning prompts on fields that matter, rerun the sample once with the cache off before reading `compare()`: what moves then is noise, not your change. That is one more paid sample run, so say so, and skip it for one-off jobs.

## Reference files

- [api.md](references/api.md): signatures and result objects. Read when writing anything beyond the skeleton above.
- [patterns.md](references/patterns.md): code for multi-step pipelines, gates, documents, web search, batch, enrich-once-join-back, repeated runs, scoring against checked rows.
- [providers.md](references/providers.md): models, prices, effort settings, web search behaviour, data handling, the cost formula.
- [prompts.md](references/prompts.md): what accrue already puts in the prompt, and how to write `system_prompt_header` and field prompts. Read when the sample answers are off.
- [troubleshooting.md](references/troubleshooting.md): install, proxy and certificate problems, truncated responses, cache and checkpoint errors.
