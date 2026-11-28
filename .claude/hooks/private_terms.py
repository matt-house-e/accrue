"""Block private terms (client names and the like) from reaching this public repo.

The terms live outside the repo, one per line, in
``~/.config/accrue/private-terms.txt`` (override with ``ACCRUE_PRIVATE_TERMS_FILE``).
Lines starting with ``#`` are comments. Matching is a case-insensitive substring
test. If the file is missing or empty, every mode exits 0 silently, so
contributors without the file are unaffected.

Modes:
  --claude-hook   Claude Code PreToolUse hook. Reads the tool call JSON on stdin
                  and checks ``git commit``, ``gh issue|pr|release`` writes and
                  ``gh api`` calls that send fields: the command text, any
                  body/notes/input file it names, and (for commits) the changes
                  the commit would add. Exit 2 blocks.
  --staged        pre-commit hook: lines (and file names) added by the staged diff.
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

GH_WRITE = re.compile(
    r"\bgh\s+(issue|pr|release)\b.*\b(create|edit|comment|merge|review|close)\b"
    r"|\bgh\s+api\b.*\s(-f|-F|--field|--raw-field|--input)\b",
    re.S,
)
GIT_SUB = r"\bgit\b(?:\s+-\S+(?:\s+\S+)?)*?\s+"
GIT_COMMIT = re.compile(GIT_SUB + r"commit\b", re.S)
GIT_ADD = re.compile(GIT_SUB + r"add\b", re.S)
FILE_FLAGS = {"--body-file", "--notes-file", "--file", "--input", "-F"}
SHORT_FLAGS = re.compile(r"-[A-Za-z]+")


def load_terms() -> list[str]:
    path = os.environ.get("ACCRUE_PRIVATE_TERMS_FILE") or str(
        Path.home() / ".config" / "accrue" / "private-terms.txt"
    )
    try:
        text = Path(path).read_text(encoding="utf-8-sig")
    except OSError:
        return []
    terms = (t.strip().lower() for t in text.splitlines())
    return [t for t in terms if t and not t.startswith("#")]


def hit(text: str, terms: list[str]) -> bool:
    low = text.lower()
    return any(t in low for t in terms)


def added_lines(diff: str) -> str:
    # Keep the "+++ b/<path>" headers, so new and renamed file names are checked.
    return "\n".join(line[1:] for line in diff.splitlines() if line.startswith("+"))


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


def diff(args: list[str], cwd: str | None) -> str:
    return git(["diff", *args, "--no-color", "--no-ext-diff"], cwd)


def tokens_of(command: str) -> list[str]:
    try:
        return shlex.split(command, posix=True)
    except ValueError:
        return command.split()


def commits_all(tokens: list[str]) -> bool:
    """`git commit -a` / `--all`, including combined short flags like `-am`."""
    return any(t == "--all" or (SHORT_FLAGS.fullmatch(t) and "a" in t) for t in tokens)


def untracked_text(cwd: str | None) -> str:
    """Names and contents of untracked files, which a `git add` may be about to stage."""
    root = git(["rev-parse", "--show-toplevel"], cwd).strip() or cwd or "."
    out = []
    for name in git(["ls-files", "--others", "--exclude-standard"], cwd).splitlines():
        out.append(name)
        try:
            out.append(Path(root, name).read_text(encoding="utf-8", errors="replace"))
        except (OSError, ValueError):
            continue
    return "\n".join(out)


def named_files(tokens: list[str]) -> list[str]:
    """Files passed to --body-file/--notes-file/--input/-F, read as message bodies."""
    files = []
    for i, tok in enumerate(tokens):
        takes_file = tok in FILE_FLAGS or (SHORT_FLAGS.fullmatch(tok) and tok.endswith("F"))
        if takes_file and i + 1 < len(tokens):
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
    tokens = tokens_of(command)
    for name in named_files(tokens):
        p = Path(name) if Path(name).is_absolute() or not cwd else Path(cwd) / name
        try:
            body = p.read_text(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue
        if hit(body, terms):
            return block(f"the file passed to the command ({name})", 2)
    if is_commit:
        # The hook runs before the command, so in `git add ... && git commit` nothing
        # is staged yet: then check unstaged and untracked changes too. Over-checking
        # costs at worst a false block; under-checking leaks. The diff is taken in the
        # session's directory, so a commit after `cd`/`-C` elsewhere is not covered
        # (the pre-commit hook is).
        adds = bool(GIT_ADD.search(command))
        text = added_lines(diff(["--cached"], cwd))
        if adds or commits_all(tokens):
            text += "\n" + added_lines(diff([], cwd))
        if adds:
            text += "\n" + untracked_text(cwd)
        if hit(text, terms):
            return block("the changes this commit would add", 2)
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
    staged = added_lines(diff(["--cached"], None))
    return block("the staged changes", 1) if hit(staged, terms) else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
