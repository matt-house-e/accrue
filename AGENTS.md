# Agents in the Accrue repo

Accrue is built using an agentic software development lifecycle modelled on Anthropic's own internal practice — colloquially called **"antfooding"** (Anthropic's technical staff are "ants"; antfooding is their version of dogfooding). Internally, ~70–80% of Anthropic engineers use Claude Code daily, and they use it to build Claude Code itself. This file describes the equivalent setup for the accrue repo: GitHub Actions wired to the official `claude-code-action`, repo-scoped slash commands, native Claude Code hooks, and one dogfooded pipeline that uses accrue itself to triage its own issues.

The patterns here are taken from the official documentation, not guessed. Citations are at the bottom of this file.

> **Before proposing or building a feature, read the [Scope](CLAUDE.md#scope) section of CLAUDE.md.**
> It states what accrue deliberately will not ship. Out-of-scope proposals get labelled
> `wontfix` or `backlog` with a one-line rationale — they don't get built.

## TL;DR

| What | Trigger | Where |
|---|---|---|
| `@claude` mention bot | Comment containing `@claude` on any issue, PR, or review | `.github/workflows/claude.yml` |
| PR review | Ad hoc — comment `@claude review`, or review locally | `.github/workflows/claude.yml` |
| Repo maintenance | Monthly (1st, 06:00 UTC) + manual `workflow_dispatch` | `.github/workflows/maintenance.yml` |
| Accrue-triages-accrue | New issue opened | `.github/workflows/accrue-triage.yml` |
| Private-terms check | PR opened/edited/pushed, issue opened/edited, comment or review posted/edited | `.github/workflows/private-terms.yml` |
| Private-terms guard (local) | Before Claude Code runs `git commit` or a `gh` write; pre-commit | `.claude/hooks/private-terms.sh` + `private_terms.py`, `.pre-commit-config.yaml` |
| Lint-on-edit (local) | After every Edit/Write tool call by Claude Code | `.claude/settings.json` + `.claude/hooks/lint-changed.sh` |
| `/ship-issue <num>` | Local Claude Code | `.claude/skills/ship-issue/SKILL.md` |
| `/release <version>` | Local Claude Code | `.claude/skills/release/SKILL.md` |
| `/sync-docs` | Local Claude Code | `.claude/skills/sync-docs/SKILL.md` |
| `/triage-issues` | Local Claude Code | `.claude/skills/triage-issues/SKILL.md` |

## Required secrets

Add this in **Settings → Secrets and variables → Actions**:

- `ANTHROPIC_API_KEY` — used by every workflow, including the dogfooded triage pipeline (which runs against Claude Haiku via accrue's Anthropic provider).

Workflows fail closed without it — no agent runs, no PR comments, no surprise API spend.

## Private terms guard

The repo is public, so client names and similar never go in it (CLAUDE.md, "Public repo:
no client context"). Two layers enforce a list of private terms, matched as
case-insensitive substrings, and report only *where* a term matched, never which one:

- **Local:** `~/.config/accrue/private-terms.txt`, one term per line (`#` lines are
  comments), outside the repo. `.claude/hooks/private-terms.sh` (a PreToolUse hook)
  blocks `git commit`, `gh issue|pr|release` writes and `gh api` calls that send fields
  when the command, a `--body-file` / `--notes-file` / `--input` / `-F` file, or the
  changes the commit would add contain a term. The
  `private-terms` pre-commit hooks check staged additions and the commit message
  (run `pre-commit install --hook-type commit-msg` once for the latter). All of it is a
  no-op when the file is absent.
- **CI:** `.github/workflows/private-terms.yml` reads the `PRIVATE_TERMS` repo secret
  (same format) and fails on a PR's added lines or file names, a PR/issue title or
  body, a review, or a comment.
  Fork PRs get no secrets and skip.

**To add a term,** append it to the local file and update the secret with the full list:
`gh secret set PRIVATE_TERMS -R matt-house-e/accrue < ~/.config/accrue/private-terms.txt`.

## Action version pin

All workflows pin `anthropics/claude-code-action@v1`. Older examples on the web use `@beta` and the deprecated `direct_prompt` / `mode` / `custom_instructions` / `max_turns` / `model` inputs — those were collapsed into `prompt` and `claude_args` in v1.0. Don't copy `@beta` examples without translating.

## How the pieces fit together

### 1. Local development — slash commands + hooks

When working in this repo with Claude Code, four project-scoped commands appear in the `/` menu. They encode accrue's specific workflow (pytest, ruff, version-tag matching, the `docs/guides/` layout) so you don't have to re-explain it every session.

- **`/ship-issue <num>`** — read the issue, plan, code, test, lint, open a PR.
- **`/release <version>`** — bump `pyproject.toml`, draft `CHANGELOG.md` from commits since the last tag, create the tag.
- **`/sync-docs`** — diff `accrue/` against `docs/` + `README.md`, surface drift, propose patches.
- **`/triage-issues`** — sweep open issues, apply labels, ask for repro on bug reports, link near-duplicates.

`.claude/skills/` is where these live — one directory per skill, each holding a `SKILL.md` with a `name`, a `description` (used for the `/` menu and JIT relevance matching), an optional `argument-hint`, and a scoped `allowed-tools` list. This is Claude Code's unified home for commands+skills; the older `.claude/commands/` layout is deprecated.

`.claude/settings.json` adds a **PostToolUse hook** that runs `ruff check` + `ruff format --check` on every Python file Claude edits. If it fails, the hook exits 2, stderr is fed back to Claude, and Claude fixes it before stopping. This is the "self-healing dev loop" pattern — one of the most-used hook configurations in the docs.

### 2. CI — agents on GitHub

- **`@claude` mention bot.** Comment `@claude implement #9` on any issue or PR and the action picks it up. v1 auto-detects mode from event context — no `mode:` input needed.
- **PR review — ad hoc, not automatic.** The auto-review job was dropped in #136; nothing reviews PRs on its own. Review the diff locally with Claude Code, or comment `@claude review` on the PR (that path is `claude.yml`, which fires on `issue_comment` in base-repo context and so has repository secrets even for fork PRs). Green CI is not a review — see the merge rules in CLAUDE.md.
- **Repo maintenance.** Monthly cron + `workflow_dispatch`. Sweeps stale issues, doc drift, and stuck PRs/red CI. It posts *only* when it finds something, and edits one rolling issue rather than opening a new one per run — the previous version's "post even when clean" instruction made it the largest single contributor to the open-issue queue. Version coherence and examples sanity moved to `tests/test_repo_metadata.py`, which runs on every commit and cannot hallucinate.

### 3. Dogfooded triage — the meta move

When an issue is opened, **`accrue-triage.yml`** runs `.github/scripts/triage_issue.py`, which builds a one-row Accrue pipeline over the issue's title and body and emits structured fields (`kind`, `needs_info`, `good_first_issue`). The workflow then filters those against the repo's actual labels and applies what matches.

This is on purpose: the easiest way to dogfood a data-enrichment library is to use it on the data your repo already produces. The official action also offers a built-in issue-triage recipe (see solutions.md) — we're not using it for *this one workflow* because the dogfooding is the point. The two are complementary.

## Adding a new agent or command

1. **New slash command / skill** — create `.claude/skills/<name>/SKILL.md`. The directory name is the command name (`/<name>`). Frontmatter: `name`, `description` (shows in the `/` menu and drives JIT relevance), optional `argument-hint`, and `allowed-tools` to scope what it can do. Body is the prompt.
2. **New workflow** — add a YAML file under `.github/workflows/`. Always pin `@v1`. Use `prompt:` (not the deprecated `direct_prompt:`). Scope tools via `claude_args: --allowedTools "..."`.
3. **New hook** — extend `.claude/settings.json`. Useful events for this repo: `PostToolUse` (file-level checks), `Stop` (turn-end checks), `PreToolUse` with `if: "Bash(rm *)"` (block destructive shell). Hook scripts go in `.claude/hooks/`.
4. **Update this file** — every new entry-point gets a row in the TL;DR table above.

## Costs and guardrails

- All agentic workflows are gated: `@claude` requires explicit mention, review runs only on PRs, triage runs only on new issues, maintenance runs weekly. No infinite loops, no scheduled spend.
- The dogfooded triage pipeline uses `claude-haiku-4-5-20251001` and processes one row per issue — pennies per run.
- The PR review action uses `--allowedTools` to constrain which Bash commands and MCP tools it can call. Don't widen this without a reason.
- To temporarily disable a workflow, comment out its `on:` block — don't delete the file.

## Sources (verified, not guessed)

- **`claude-code-action` repo** — [`github.com/anthropics/claude-code-action`](https://github.com/anthropics/claude-code-action). Authoritative for inputs, version tags, MCP tool names.
- **Solutions guide** — [`solutions.md`](https://github.com/anthropics/claude-code-action/blob/main/docs/solutions.md). PR review, issue triage, scheduled maintenance, doc-sync recipes are lifted from here.
- **Usage guide** — [`usage.md`](https://github.com/anthropics/claude-code-action/blob/main/docs/usage.md). v0→v1 migration table, full input reference.
- **Claude Code GitHub Actions docs** — [`code.claude.com/docs/en/github-actions`](https://code.claude.com/docs/en/github-actions).
- **Hooks reference** — [`code.claude.com/docs/en/hooks`](https://code.claude.com/docs/en/hooks). Authoritative for `.claude/settings.json` schema, event names, exit-code semantics.
- **"Antfooding" practice** — described publicly by the Claude Code team on the [Every podcast](https://every.to/podcast/how-to-use-claude-code-like-the-people-who-built-it). Source of the 70–80% internal-usage figure.
- **Awesome Claude Code** — [`github.com/hesreallyhim/awesome-claude-code`](https://github.com/hesreallyhim/awesome-claude-code). Curated real-world commands/hooks/skills for cross-reference.
