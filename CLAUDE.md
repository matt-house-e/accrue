# Accrue

Composable enrichment pipeline engine. The gap between Instructor (single LLM call) and Clay (full SaaS platform). Python 3.10+.

## Scope

Accrue is a composable pipeline **engine**, not a platform. The positioning — the gap
between Instructor (single LLM call) and Clay (full SaaS platform) — is a constraint,
not a slogan. Check a proposal against it before writing code.

**IN**

- New step types, provider adapters, field-spec features
- Caching, batching, cost accounting, retries, checkpointing
- Anything making a pipeline cheaper, more reliable, or easier to reason about
- Run observability *as data* — the run-log contract is accrue's half of that

**OUT**

- **Bundled third-party integrations** (Sheets, Airtable, Salesforce, CRM connectors).
  `pipeline.serve()` (#34) is the story for connecting accrue to live systems: it makes
  a pipeline callable by anything speaking HTTP/MCP without accrue owning one connector.
- **Hosted anything** — no accounts, no server we run, no scheduler.
- **The dashboard.** Accrue Watch lives in
  [accrue-ui](https://github.com/matt-house-e/accrue-ui); core ships the run log and the
  `accrue watch` handoff, nothing more.
- **Orchestrator ambitions.** Dagster/Prefect/Airflow call accrue, not the reverse.

**Why minimal deps.** Users embed accrue in their own stacks, so every dependency is
theirs too — a version conflict we import is one they have to solve. Base deps are
`openai`, `pydantic`, `pandas`, `tqdm`, `python-dotenv`; provider SDKs are extras.

**Out-of-scope proposals** get labelled `wontfix` or `backlog` with a one-line rationale.
Don't build them, and don't leave them open to dilute the roadmap.

## Public repo: no client context

This repo is public. Never name clients, client projects, people or client data in
code, tests, docs, commits, issues, PRs or release notes, even when a bug came from
client work. Describe the shape of the case instead ("a contract-analysis project with
25 `{value, source}` fields", "a downstream verify step"). Generic field names are fine.
A local hook and a CI check enforce a list of private terms (see AGENTS.md).

## Writing style

This applies to everything readers see: README, docs, CHANGELOG, issues, PRs and code
comments. Write it the way you'd explain it to a colleague: plain, direct and brief.

- Plain British English, short sentences. Few em-dashes, few bold lead-ins, no emoji.
- Say what it does and how to use it. Leave out how a bug was found or a design evolved;
  that belongs in the PR.
- No issue numbers in docs or README prose. A "See also" link at the end of a guide is fine.
- No internal planning words in public: "spike", "epic", "phase 6B", "v0.2 capture",
  "adversarial review".
- Avoid stock phrasing: "the meta move", "it's not X, it's Y", "verified, not guessed",
  "This is on purpose:", "self-healing".
- Only claim what the code does. No "reproducible" or "deterministic" outputs: say runs
  are recorded, cached and comparable. Don't knock competitors with claims you can't source.
- CHANGELOG: one or two lines per entry, the user-facing effect first, then the PR:
  ``- `merge_runs()` combines repeated runs into one answer per cell. (#161)``. Add a
  "Behaviour changes" list to a release when there are any. Detail goes in the PR and docs.
- Code comments: say why, briefly. An issue link is fine where it saves a paragraph.
- Issues and PRs: plain titles in the repo format (see GitHub Issues below), short
  bodies: problem, proposal, done when.

## Commands

```bash
pytest                          # Run all tests — tests/integration excluded via norecursedirs
pytest tests/integration/       # Integration tests, opt-in only
pytest tests/replay             # Recorded provider conversations, no keys; see tests/replay/README.md
ACCRUE_REPLAY=record pytest tests/replay -k <scenario>   # Re-record from the real API: costs money, needs a key
pytest -x -q                    # Fast fail
pytest --cov --cov-report=term --cov-report=html   # Coverage (HTML in htmlcov/; CI uploads it from the ubuntu 3.13 leg)
python -m tests.test_public_api --update   # Regenerate the public API snapshot
ACCRUE_SCHEDULED=1 pytest -m scheduled     # Scheduled-only tests (price-table dates); CI runs them weekly
python -m build                 # Build package
pip install -e ".[dev]"         # Dev install
pip install -e ".[anthropic]"   # With Anthropic provider
pip install -e ".[google]"      # With Google provider
pip install -e ".[docs]" && mkdocs build --strict   # Build the docs site into site/ (mkdocs serve to preview)
```

## Code Style

- **Async-only steps.** Sync API is `Pipeline.run()` wrapping `asyncio.run()`. No sync/async duplication.
- **Step data**: `dict[str, Any]` not `pd.Series`. Steps are pure, no pandas inside.
- **Internal fields**: `__` prefix (e.g. `__web_context`) for inter-step data, filtered from output.
- **Prompt split**: `build_prompt()` returns `PromptParts(system, user)`. Keep the `system` half row-independent — providers cache on an exact prefix match, so any per-row content in it turns caching into a 1.25x surcharge (#107).
- **Minimal deps**: Base: `openai`, `pydantic`, `pandas`, `tqdm`, `python-dotenv`. Never add litellm/langfuse — see [Scope](#scope) for why.
- **Public API is under contract.** `tests/public_api_snapshot.json` pins every name exported from `accrue`, `accrue.providers`, `accrue.data` and `accrue.core.exceptions`. Any change to that surface — including a purely additive one — fails `tests/test_public_api.py`. That is deliberate: it puts the change in the PR diff as readable JSON. To change the API on purpose, run `python -m tests.test_public_api --update`, commit the regenerated snapshot in the same PR, and add a `CHANGELOG.md` entry under `[Unreleased]`. Never hand-edit the snapshot (#121).
- See `docs/guides/` for architecture, providers, caching, grounding, run-log details.
- **Run-log contract v1**: `run(..., run_log=True)` emits JSONL via `JsonlRunLogger` (a hooks consumer, `accrue/core/runlog.py`). Additive changes only within v1 — never rename/remove fields without bumping `SCHEMA_VERSION`; golden fixture `tests/fixtures/run_small.jsonl` is what accrue-ui tests against. `pipeline_start` carries a nested `manifest` object (the run's definition: steps+types+models, field schema, config — built by `accrue/core/manifest.py`, #138) that must stay row-independent and deterministic (no timestamps/rng); regenerate the fixture with `python tests/fixtures/generate_run_fixture.py` and keep `test_regeneration_is_stable` green.

## Git Workflow

- **`main`** — Production-ready code
- **`<type>/<issue>-<slug>`** — Work branches, e.g. `fix/192-google-http-client` (no issue: `<type>/<slug>`)

### Commit Format
```
type: Brief description

- Detail 1
- Detail 2

Co-Authored-By: Claude <noreply@anthropic.com>
```
Types: `feat`, `fix`, `docs`, `refactor`, `test`, `chore`, `ci`, `release`. Branches use the first six.

### What Gets Committed
- Source code (`accrue/`), Tests (`tests/`), Examples (`examples/`), Docs (`.md`)
- Never: `data/`, `.env`, `.vscode/`, `.idea/`, `.notes/`

### Merging PRs

- **A PR from a fork by a non-collaborator must get a review pass before merge.**
  An advisory Claude review (`claude-review.yml`) runs on each same-repo PR, but it
  is not a required check and not a substitute for reading the diff, and it skips
  fork PRs. For those, either review the diff locally with Claude Code, or comment
  `@claude review` on the PR: that path is `claude.yml`, which fires on
  `issue_comment` in base-repo context and so has repository secrets even for fork
  PRs (a `pull_request`-triggered job would not). Read the result, then merge.
- Green CI is not a review. `main` requires `test (3.10-3.13)` and
  `test-windows (3.10-3.13)`, which prove the tests pass — not that the diff does
  what it says.
- Never merge with `--admin`. If branch protection blocks a merge, fix the cause.

## GitHub Issues

**Always include labels.** Format: `[Type]: [Component] Description`

Labels that actually exist on the repo (`gh label list` is the source of truth):

- Type: `bug`, `enhancement`, `documentation`, `question`, `duplicate`, `invalid`, `wontfix`
- Priority: `priority:{high,medium,low}`
- Other: `backlog` (not on the near-term roadmap), `meta` (dev tooling, not user-facing),
  `good first issue`, `help wanted`, `needs info`, `release`

There is no `type:*` or `component:*` namespace — `gh issue create --label type:task`
fails. Create the label first if you want a new one.

See `docs/guides/` for details.

## Keeping Docs in Sync

**When making architectural decisions or design changes, update:**

1. `CLAUDE.md` — This file. Commands, style, gotchas.
2. `docs/` — Guides, reference, and technical design. `docs/` is published as the site at
   https://matt-house-e.github.io/accrue/ (`mkdocs.yml`; `.github/workflows/docs.yml` deploys
   on push to main). A new page needs a `nav` entry in `mkdocs.yml`, and links must pass
   `mkdocs build --strict`: link pages by relative `.md` path, and link repo files outside
   `docs/` by absolute GitHub URL.
3. GitHub issues — Close stale issues, update epics.

**Keep status metadata out of this file.** No version numbers, test counts, or
phase/status tables — they duplicate `pyproject.toml`, pytest and the issue tracker,
and every copy has rotted (#126, #149). Write down the rules that live nowhere else;
let everything else be looked up.
