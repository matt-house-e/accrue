---
name: triage-issues
description: Run a triage pass over open accrue issues — classify type and priority, apply labels that exist on the repo, ask for repro on bugs missing a minimal example, flag out-of-scope proposals, and link near-duplicates. Use when the user wants to triage, label, or sweep the accrue issue queue.
allowed-tools: Read, Grep, Glob, Bash(gh:*)
metadata:
  internal: true
---

Run a triage pass on open issues in the accrue repo.

## Step 1: pull the queue and the labels

```bash
gh label list
gh issue list --state open --limit 50 --json number,title,body,labels,createdAt,comments
```

Use only labels that `gh label list` shows. There is no `type:*` or `component:*` namespace; adding a label that doesn't exist fails.

## Step 2: for each issue

1. **Type.** If none is set, add exactly one:
   - `bug`: something is broken
   - `enhancement`: a new feature or improvement
   - `documentation`: docs only
   - `question`: a usage question, not a change

2. **Component.** It goes in the title, not a label: `[Type]: [Component] Description`, e.g. `[Bug]: [Anthropic] ...`. Components in use include Pipeline, Anthropic, OpenAI, Google, Providers, Cache, Run log, Docs, Skill, CI. If the title doesn't follow the format, suggest a retitle in your summary; don't edit titles yourself.

3. **Priority**, if not set:
   - `priority:high`: blocks or breaks normal use; ship next
   - `priority:medium`: on the roadmap, not immediate
   - `priority:low`: nice to have, or waiting for a signal

4. **Scope.** Read the Scope section of `CLAUDE.md`. A proposal it rules out (bundled integrations, anything hosted, a dashboard in core, orchestrator features) gets `wontfix` with a one-line comment giving the reason. A reasonable idea that isn't near-term gets `backlog`.

5. **Dev tooling.** Issues about Claude Code skills, workflows or repo tooling, not the library, get `meta`.

6. **Bugs without repro.** If it is a `bug` with no minimal example, comment:
   > Thanks for the report. Could you share a minimal pipeline that reproduces this, ideally a 5-10 line snippet, plus the accrue version (`pip show accrue`)?

   and add `needs info`.

7. **Possible duplicates.** Search open and closed issues for similar titles. If you are fairly sure, comment linking it. Add `duplicate` only if the maintainer should close it; otherwise just link.

8. **Newcomer-friendly.** Small, well-specified changes may get `good first issue`.

## Step 3: apply labels

`gh issue edit <num> --add-label "<label1>,<label2>"` (quote it: `needs info` has a space). Don't remove existing labels unless they are plainly wrong.

## Step 4: summarise

End with a table:

| # | Title | Labels added | Action |
|---|---|---|---|

Action is one of `labelled`, `asked for repro`, `flagged duplicate`, `out of scope`, `suggest retitle`, `no change`.
