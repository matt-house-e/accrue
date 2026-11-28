"""Block private terms (client names and the like) from reaching this public repo.

The terms live outside the repo, one per line, in
``~/.config/accrue/private-terms.txt`` (override with ``ACCRUE_PRIVATE_TERMS_FILE``).
Matching is a case-insensitive substring test. If the file is missing or empty,
every mode exits 0 silently, so contributors without the file are unaffected.

Modes:
  --claude-hook   Claude Code PreToolUse hook. Reads the tool call JSON on stdin
                  and checks ``git commit`` and ``gh issue|pr|release`` writes:
                  the command text, any body/notes/message file it names, and
                  (for commits) the lines the commit would add. Exit 2 blocks.
  --staged        pre-commit hook: lines added by the staged diff.
  --message FILE  commit-msg hook: the commit message.

A match never prints the term itself, only where it was found.
"""

from __future__ import annotations

import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

GH_WRITE = re.compile(r"\bgh\s+(issue|pr|release)\b.*\b(create|edit|comment)\b", re.S)
GIT_COMMIT = re.compile(r"\bgit\b(?:\s+-\S+(?:\s+\S+)?)*?\s+commit\b", re.S)
FILE_FLAGS = {"--body-file", "--notes-file", "--file", "-F"}


def load_terms() -> list[str]:
    path = os.environ.get("ACCRUE_PRIVATE_TERMS_FILE") or str(
        Path.home() / ".config" / "accrue" / "private-terms.txt"
    )
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError:
        return []
    return [t.strip().lower() for t in text.splitlines() if t.strip() and not t.startswith("#")]


def hit(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(t in low for t in terms)


def added_lines(diff: str) -> str:
    return "\n".join(
        line[1:]
        for line in diff.splitlines()
        if line.startswith("+") and not line.startswith("+++")
    )


def git(args: list[str], cwd: str | None) -> str:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=False,
        ).stdout
    except OSError:
        return ""


def named_files(command: str) -> list[str]:
    """Files passed to --body-file/--notes-file/-F, read as message bodies."""
    try:
        tokens = shlex.split(command, posix=True)
    except ValueError:
        tokens = command.split()
    files = []
    for i, tok in enumerate(tokens):
        if tok in FILE_FLAGS and i + 1 < len(tokens):
            files.append(tokens[i + 1])
        else:
            for flag in FILE_FLAGS:
                if flag.startswith("--") and tok.startswith(flag + "="):
                    files.append(tok.split("=", 1)[1])
    return files


def block(location: str, exit_code: int) -> int:
    print(
        f"Blocked: a private term matched in {location}. This repo is public: "
        "describe the shape of the case instead of naming clients, client projects "
        "or people (see 'Public repo: no client context' in CLAUDE.md).",
        file=sys.stderr,
    )
    return exit_code


def claude_hook(terms: list[str]) -> int:
    try:
        payload = json.load(sys.stdin)
    except (ValueError, OSError):
        return 0
    command = (payload.get("tool_input") or {}).get("command") or ""
    cwd = payload.get("cwd") or None
    is_commit = bool(GIT_COMMIT.search(command))
    if not (is_commit or GH_WRITE.search(command)):
        return 0
    if hit(command, terms):
        return block("the command text", 2)
    for name in named_files(command):
        p = Path(name) if Path(name).is_absolute() or not cwd else Path(cwd) / name
        try:
            body = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        if hit(body, terms):
            return block(f"the file passed to the command ({name})", 2)
    if is_commit:
        diff = git(["diff", "--cached", "--no-color", "--no-ext-diff"], cwd)
        if re.search(r"\s(-a|--all|-\w*a\w*)\b", command):
            diff += git(["diff", "--no-color", "--no-ext-diff"], cwd)
        if hit(added_lines(diff), terms):
            return block("the lines this commit adds", 2)
    return 0


def main(argv: list[str]) -> int:
    terms = load_terms()
    if not terms:
        return 0
    mode = argv[1] if len(argv) > 1 else "--staged"
    if mode == "--claude-hook":
        return claude_hook(terms)
    if mode == "--message" and len(argv) > 2:
        text = Path(argv[2]).read_text(encoding="utf-8", errors="replace")
        text = "\n".join(line for line in text.splitlines() if not line.startswith("#"))
        return block("the commit message", 1) if hit(text, terms) else 0
    diff = git(["diff", "--cached", "--no-color", "--no-ext-diff"], None)
    return block("the staged changes", 1) if hit(added_lines(diff), terms) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
