---
name: release
description: Cut an accrue release through a release PR — bump the version in pyproject.toml, accrue/__init__.py and uv.lock, promote CHANGELOG [Unreleased], regenerate the run-log fixture, merge, then create the GitHub release that triggers the PyPI publish workflow. Use when the user wants to cut, ship, or publish a new accrue release or version bump.
argument-hint: <new-version e.g. 1.6.0>
allowed-tools: Read, Edit, Grep, Glob, Bash(git:*), Bash(gh:*), Bash(grep:*), Bash(awk:*), Bash(ruff:*), Bash(pytest:*), Bash(python:*), Bash(pip:*), Bash(uv:*)
metadata:
  internal: true
---

You are cutting release v$ARGUMENTS of accrue.

A release is an ordinary PR. Nothing is pushed to `main` directly. Publishing to PyPI happens when the GitHub release is created: `.github/workflows/publish.yml` runs on `release: published` and fails unless the tag matches `pyproject.toml`'s version.

## 1. Check the request

- Fetch and branch from an up-to-date `main`: `git fetch origin && git switch -c release/$ARGUMENTS origin/main`.
- Read the current version: `grep '^version' pyproject.toml`. $ARGUMENTS must be a strict semver bump. If it is lower or equal, **stop**.
- Read `CHANGELOG.md`'s `[Unreleased]` section. It is the release notes, written as each PR merged. If it is empty, **stop**: there is nothing to release. If a merged PR since the last tag is missing from it (`git log v<previous>..origin/main --oneline`), add the entry in the same style before going on.
- Pick the bump from `[Unreleased]`: anything under a **Behaviour change** note or a removal means at least a minor bump before 2.0.

## 2. Bump the version (four places)

- `pyproject.toml`: `version = "$ARGUMENTS"`. This is what `publish.yml` checks.
- `accrue/__init__.py`: `__version__ = "$ARGUMENTS"`.
- `plugins/accrue/.claude-plugin/plugin.json`: `"version": "$ARGUMENTS"`. The Claude plugin directory reads it to see a new release.
- `uv.lock`: run `uv lock`, which updates only accrue's own version entry. Check `git diff uv.lock` is that one line; if other packages moved, revert and investigate.

`tests/test_repo_metadata.py` fails if `pyproject.toml`, `__version__` and the plugin manifest disagree, or if `CHANGELOG.md` has no section for the version.

## 3. Promote the CHANGELOG

- Rename `## [Unreleased]` to `## [$ARGUMENTS] - <YYYY-MM-DD>` (today, UTC).
- Add a one-line lead under the heading saying what the release is about, as earlier releases do. Put any behaviour changes in a `### Behaviour changes` list at the top, one line each with what to do about it.
- Leave a fresh, empty `## [Unreleased]` above it.
- Don't rewrite the entries; they were reviewed with their PRs.

## 4. Regenerate the run-log fixture

```bash
python tests/fixtures/generate_run_fixture.py
```

Run it after the version bump, from an install of this checkout (`pip install -e .`): `tests/fixtures/run_small.jsonl` records `manifest.accrue_version`, so it changes on every release. Only timestamps, `run_id` and the version should differ: read the diff, and if records were added, removed or reordered, stop and find out why (it is accrue-ui's contract fixture).

## 5. Verify

```bash
ruff check .
ruff format --check .
pytest -q
python -m build
```

## 6. Open the release PR

```bash
git add pyproject.toml accrue/__init__.py plugins/accrue/.claude-plugin/plugin.json uv.lock CHANGELOG.md tests/fixtures/run_small.jsonl
git commit -m "release: $ARGUMENTS"
git push -u origin release/$ARGUMENTS
gh pr create --title "release: $ARGUMENTS" --body "..."
```

Body: what was bumped, the CHANGELOG promotion, the fixture regeneration, a line on the release's contents (the PRs it ships), and the local test result. End with the attribution line.

Wait for the required checks, then `gh pr merge --squash --delete-branch`. Never `--admin`.

## 7. Create the GitHub release

From the merged `main`, with the new section of `CHANGELOG.md` as the notes (heading line excluded):

```bash
git fetch origin
awk '/^## \[$ARGUMENTS\]/{f=1; next} /^## \[/{f=0} f' CHANGELOG.md > /tmp/notes.md
gh release create v$ARGUMENTS --target main --title "v$ARGUMENTS" --notes-file /tmp/notes.md
```

`gh release create` makes the tag. Creating the release is what triggers `publish.yml`.

## 8. Watch it ship

```bash
gh run list --workflow publish.yml --limit 1
gh run watch <run-id> --exit-status
```

Then check PyPI shows $ARGUMENTS: `pip index versions accrue`.

If publish fails on a tag/version mismatch, don't force-push or move the tag silently. Delete the release and tag, fix the version on `main` with a new PR, and create the release again.
