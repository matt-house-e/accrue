#!/usr/bin/env bash
# PreToolUse guard: block `git commit` and `gh issue|pr|release create|edit|comment`
# when the command, a body file it names, or the commit's added lines contain a
# term from ~/.config/accrue/private-terms.txt. No-op if that file is absent.
# The logic lives in private_terms.py; this wrapper only finds a Python.
#
# Wired in .claude/settings.json under hooks.PreToolUse (matcher: Bash).

set -u
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
for py in python3 python; do
  # `python3 -c` also weeds out the Windows Store stub, which exists but fails.
  if command -v "$py" >/dev/null 2>&1 && "$py" -c "" >/dev/null 2>&1; then
    exec "$py" "$here/private_terms.py" --claude-hook
  fi
done
exit 0
