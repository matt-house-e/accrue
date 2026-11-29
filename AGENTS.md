# Agents in the Accrue repo

The Claude Code skills, hooks and GitHub workflows in this repo. Before proposing or
building a feature, read [Scope](CLAUDE.md#scope): out-of-scope proposals get `wontfix`
or `backlog`, not code.

| What | Trigger | Where |
|---|---|---|
| `@claude` bot | Comment `@claude <ask>` on an issue, PR or review (`@claude review` for a PR review) | `.github/workflows/claude.yml` |
| Claude PR review | Every non-draft PR from this repo (opened, push, ready, reopened); advisory, not required; Max plan via `CLAUDE_CODE_OAUTH_TOKEN` | `.github/workflows/claude-review.yml` |
| Repo maintenance | Monthly (1st, 06:00 UTC), or run by hand. Its price sweep re-checks provider prices and deprecations and opens one PR when they changed | `.github/workflows/maintenance.yml` |
| Record replay cassettes | Run by hand. Records chosen `tests/replay` scenarios with the real API and uploads them as an artifact; never commits | `.github/workflows/replay-record.yml` |
| Issue triage | New issue: an accrue pipeline labels it | `accrue-triage.yml` + `.github/scripts/triage_issue.py` |
| Private-terms check | PRs, issues, comments and reviews | `.github/workflows/private-terms.yml` |
| Private-terms guard | Before `git commit` / `gh` writes; pre-commit | `.claude/hooks/private-terms.sh`, `.pre-commit-config.yaml` |
| Lint-on-edit | After each Claude Code Edit/Write: ruff check + format check | `.claude/hooks/lint-changed.sh` |
| `/accrue-data-enrichment` | Build an enrichment pipeline interactively. The one skill users install: `.claude-plugin/marketplace.json` exposes it as a plugin, and the other skills carry `metadata.internal: true` so installers skip them | `plugins/accrue/skills/accrue-data-enrichment/` |
| `/ship-issue <num>` | Issue to PR: plan, code, test, lint | `.claude/skills/ship-issue/` |
| `/release <version>` | Bump version, draft CHANGELOG, commit, tag, push (publishes to PyPI) | `.claude/skills/release/` |
| `/sync-docs` | Find drift between `accrue/` and the docs | `.claude/skills/sync-docs/` |
| `/triage-issues` | Sweep open issues: labels, repro requests, duplicates | `.claude/skills/triage-issues/` |

The PR review is advisory: inline comments plus one summary, never an approval. A failed
run warns and stays green, and it is not a required check. Fork PRs skip it with a notice;
comment `@claude review` there. It is pinned by SHA, not `@v1` (see the file's header).

**Secrets** (Settings, Secrets and variables, Actions):

- `CLAUDE_CODE_OAUTH_TOKEN` for the PR review, the `@claude` bot and maintenance (both jobs). Create it with
  `claude setup-token` on the maintainer's Max plan, then `gh secret set CLAUDE_CODE_OAUTH_TOKEN`.
  All run Claude Code, which API credit doesn't cover, so they count against Max usage
  limits instead. Without the token they warn and skip; they never fall back to the API key.
- `ANTHROPIC_API_KEY` for triage and accrue's own API calls. Triage skips
  with a warning, not a failure, when the key is missing, rejected or out of credit.
- `OPENAI_API_KEY` and `GOOGLE_API_KEY`, with `ANTHROPIC_API_KEY`, for recording replay cassettes by hand.
- `PRIVATE_TERMS` for the private-terms check.

## Private terms guard

The repo is public, so client names and similar never go in it. A list of private terms
(case-insensitive substrings) is checked in two places, and a hit reports *where* it
matched, never which term:

- **Local:** `~/.config/accrue/private-terms.txt`, one term per line, outside the repo.
  The PreToolUse hook blocks `git commit` and `gh` writes whose command, body file or
  staged changes contain a term; the pre-commit hooks check staged additions and the
  commit message (`pre-commit install --hook-type commit-msg` once). No-op without the file.
- **CI:** `private-terms.yml` checks PR diffs and file names, titles, bodies, reviews and
  comments against the `PRIVATE_TERMS` secret. Fork PRs get no secrets and skip.

To add a term, append it to the local file, then
`gh secret set PRIVATE_TERMS -R matt-house-e/accrue < ~/.config/accrue/private-terms.txt`.

## Adding things

- **Skill:** `.claude/skills/<name>/SKILL.md`; the directory name is the `/` command.
  Frontmatter: `name`, `description`, optional `argument-hint` and `allowed-tools`.
- **Workflow:** pin `anthropics/claude-code-action@v1` (or a v1 SHA); use `prompt:` and `claude_args:`
  (not the pre-v1 `direct_prompt`, `mode` or `model` inputs).
- **Hook:** add it to `.claude/settings.json`, script in `.claude/hooks/`.
- Add a row to the table above.

## Costs

- Every agent run needs a trigger: a mention, a new issue, a PR push, or the monthly schedule.
- Every agent workflow sets `--max-turns`. Maintenance and the PR review also limit their
  tools with `--allowedTools`; the `@claude` bot does not.
- Triage uses Haiku on one row per issue.
- The PR review uses Sonnet with `--max-turns 30`, read and comment tools only, on every push to a
  PR; a push mid-review cancels the old run. It uses Max usage, not API credit; each run's time
  and tokens are in its job summary. To turn it off, comment out its `on:` block or disable the workflow
  (`gh workflow disable claude-review.yml`).
- To pause a workflow, comment out its `on:` block rather than deleting the file.
