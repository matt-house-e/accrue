---
name: sync-docs
description: Audit the accrue repo for drift between the source (accrue/) and the docs (docs/ + README.md) — undocumented public API, missing step-type guides, stale CLAUDE.md tables, broken cross-refs — and surface proposed patches without applying them. Use when the user wants to check or fix doc drift.
allowed-tools: Read, Grep, Glob, Bash(grep:*), Bash(gh:*), Bash(pytest:*)
---

Audit the accrue repo for drift between `accrue/` (the source) and `docs/` + `README.md` (the docs).

## What to check

1. **Public API surface.** For each public class/function exported from `accrue/__init__.py`, confirm it appears in at least one of `README.md`, `docs/getting-started/`, or `docs/guides/`. Flag anything exported but undocumented.

2. **Step types.** Every concrete step under `accrue/steps/` (e.g. `LLMStep`, `FunctionStep`) should have a corresponding section in `docs/guides/`. New step types without docs is the most common drift.

3. **Provider docs.** `accrue/steps/providers/` should match `docs/guides/providers.md`. Check that every provider listed in code is in the doc, with the right install extra.

4. **CLAUDE.md.** Specifically:
   - The `pip install` extras list — does it match `pyproject.toml`'s `[project.optional-dependencies]`?
   - The Commands block — do the listed commands still work?
   - Status metadata that has crept back in — version numbers, test counts, phase/status
     tables. These duplicate `pyproject.toml`, pytest and the issue tracker, and belong
     in none of them; flag any for deletion.

5. **Examples drift.** `tests/test_examples.py` runs every `examples/*.py` against a fake LLM client (no network, no keys), so run `pytest tests/test_examples.py -q` and flag any failure. It cannot check the notebooks or whether an example still shows the right feature: read those.

6. **`docs/guides/` cross-refs.** Anchor links between guides should resolve. Flag broken ones.

## How to report

For each piece of drift, output:

- **Where**: file path and line, or section name
- **What**: one sentence describing the mismatch
- **Fix**: a proposed Edit (old/new strings) the user can apply

Don't apply the patches yourself — surface them so the maintainer can review the batch.

End with a one-line verdict: **"X drift findings, Y critical."** Critical = public API undocumented or example broken.
