---
name: ship-issue
description: Pick up an accrue GitHub issue end-to-end — read it, plan against the repo invariants, branch, code, add tests, update the public API snapshot and CHANGELOG, run ruff + pytest, and open a PR. Use when the user wants to implement, ship, or work on a specific accrue issue by number.
argument-hint: <issue-number>
allowed-tools: Read, Edit, Write, Grep, Glob, Bash(git:*), Bash(gh:*), Bash(ruff:*), Bash(pytest:*), Bash(python:*), Bash(pip:*), Bash(mkdocs:*), Bash(uv:*)
metadata:
  internal: true
---

You are shipping issue #$ARGUMENTS in the accrue repo.

Follow the full lifecycle. Be conservative: small PRs beat big ones.

## 0. Overview first

Before any planning, branching or code, post a brief overview so the user can grasp the change without reading the PR. Under 8 lines:

```
**What it does:** <one sentence>
**Value:** <one or two sentences: who benefits, what gets simpler>
**Before / After:** <minimal code snippet showing the API change>
```

Then continue.

## 1. Understand

- `gh issue view $ARGUMENTS --comments`: read the issue and the discussion.
- Check the labels (`gh label list` is the full set). The type is one of `bug`, `enhancement`, `documentation`, `question`; priority is `priority:high|medium|low`. The component is in the title (`[Type]: [Component] ...`), not a label.
- If it is labelled `wontfix` or `backlog`, or falls outside the Scope section of `CLAUDE.md`, **stop and say so**.
- If the issue is vague or has no repro, **stop and ask in a comment**. Don't guess.

## 2. Plan

- Read `CLAUDE.md` and `AGENTS.md` if you haven't this session.
- Find the relevant module under `accrue/`.
- Sketch the diff in 3-5 bullets: which files, what changes, what tests.
- Check the plan against the invariants:
  - **Async-only steps.** No sync duplicates.
  - **Step purity.** `dict[str, Any]` in and out, no pandas inside steps.
  - **Internal fields use the `__` prefix.**
  - **Row-independent system prompt.** Nothing per-row in `PromptParts.system`.
  - **Minimal deps.** No litellm, no langfuse.
  - **Run-log contract v1.** Additive changes only.

## 3. Branch

From an up-to-date `main`:

```bash
git fetch origin
git switch -c <type>/$ARGUMENTS-<short-slug> origin/main
```

`<type>` is `feat`, `fix`, `docs`, `refactor`, `test` or `chore`.

## 4. Code

- Edit existing files where possible.
- Add or update tests under `tests/` for every behaviour change.
- If you change architecture or behaviour users see, update the relevant guide in `docs/guides/` and `docs/reference/api.md`.

## 5. Public API snapshot

`tests/public_api_snapshot.json` pins every name exported from `accrue`, `accrue.providers`, `accrue.data` and `accrue.core.exceptions`, with signatures. Any change to that surface, even an added parameter, fails `tests/test_public_api.py`. If you changed it on purpose:

```bash
python -m tests.test_public_api --update
git diff tests/public_api_snapshot.json
```

Read the diff: it should show exactly the API change you meant. Commit it in the same PR. Never hand-edit the snapshot.

## 6. CHANGELOG

Add an entry under `## [Unreleased]` in `CHANGELOG.md`, in the right subsection (`Added`, `Changed`, `Fixed`, `Removed`). Lead with a bold one-line summary, then say what users see and what to do, and end with the issue number in parentheses: `(#$ARGUMENTS)`. A change that alters existing behaviour also gets a **Behaviour change** note at the top of `[Unreleased]`. Skip only changes no user can notice (internal refactors, test-only, CI).

## 7. Verify

Fix anything that fails before opening the PR:

```bash
ruff check .
ruff format --check .
pytest -q
```

If you touched `docs/` or `mkdocs.yml`, also run `mkdocs build --strict` (`pip install -e ".[docs]"`).

## 8. Commit

Use the format from `CLAUDE.md`:

```
<type>: <brief description>

- Detail 1
- Detail 2

Closes #$ARGUMENTS

Co-Authored-By: Claude <noreply@anthropic.com>
```

## 9. Open the PR

Use `.github/pull_request_template.md`. Title under 70 characters. The body covers Summary, Changes, Testing and the checklist, and ends with `Closes #$ARGUMENTS`.

Green CI is not a review. Review the diff (locally, or comment `@claude review`) before merging, and never merge with `--admin`.

## When to bail

- The issue is really two issues: comment and ask the maintainer to split it.
- The change needs a design decision the issue doesn't settle: comment with options, don't pick.
- Tests fail in a way you don't understand: push the branch, open a draft PR, ask for input.
