"""Dogfood: triage a GitHub issue using accrue itself.

Reads issue title + body from env (set by the calling workflow), runs a
one-row accrue pipeline, prints the labels to apply on stdout. The
workflow filters those against the repo's actual labels before applying,
so missing labels fail soft.

A missing, revoked or out-of-credit API key also fails soft: the script logs a
workflow warning and prints no labels, so a key problem does not turn the
Actions tab red. Any other failure still exits non-zero.

Usage (in CI):
    ISSUE_TITLE="..." ISSUE_BODY="..." python .github/scripts/triage_issue.py

Output (stdout, one line):
    label1,label2,label3
"""

from __future__ import annotations

import os
import sys

from accrue import LLMStep, Pipeline
from accrue.providers import LLMAPIError

# Phrases the Anthropic API uses for billing problems (returned as HTTP 400).
_BILLING_PHRASES = ("credit balance", "billing", "purchase credits")


def _is_key_problem(exc: BaseException) -> bool:
    """True for errors that mean the API key cannot be used, not a code bug."""
    if not isinstance(exc, LLMAPIError):
        return False
    if exc.status_code in (401, 403):
        return True
    return any(phrase in str(exc).lower() for phrase in _BILLING_PHRASES)


def _skip(reason: str) -> int:
    print(f"::warning title=Triage skipped::{reason}", file=sys.stderr)
    return 0


def main() -> int:
    title = os.environ.get("ISSUE_TITLE", "").strip()
    body = os.environ.get("ISSUE_BODY", "").strip()

    if not title:
        print("error: ISSUE_TITLE env var is empty", file=sys.stderr)
        return 1

    if not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        return _skip("ANTHROPIC_API_KEY is not set; no labels applied.")

    pipeline = Pipeline(
        [
            LLMStep(
                "triage",
                model="claude-haiku-4-5-20251001",
                fields={
                    "kind": {
                        "prompt": (
                            "Classify the issue. 'bug' if something is broken or "
                            "behaves unexpectedly; 'enhancement' for a new feature "
                            "or improvement; 'documentation' for doc-only work; "
                            "'question' for a usage question with no defect."
                        ),
                        "enum": ["bug", "enhancement", "documentation", "question"],
                    },
                    "needs_info": {
                        "prompt": (
                            "True only if this is a bug report AND the issue lacks "
                            "either a code snippet, error message, or version number. "
                            "False for enhancements and documentation issues."
                        ),
                        "enum": ["true", "false"],
                    },
                    "good_first_issue": {
                        "prompt": (
                            "True if this is small, well-scoped, and a newcomer "
                            "could reasonably tackle it without deep codebase "
                            "knowledge. False otherwise."
                        ),
                        "enum": ["true", "false"],
                    },
                },
            )
        ]
    )

    result = pipeline.run(
        [
            {
                "title": title,
                "body": body or "(no body)",
            }
        ]
    )

    # Surface row-level errors so silent LLM failures don't masquerade
    # as "pipeline produced no rows".
    if result.errors:
        for err in result.errors[:5]:
            print(f"row error: {err!r}", file=sys.stderr)

    if not result.success_rate:
        if result.errors and all(_is_key_problem(e.error) for e in result.errors):
            return _skip(
                "The Anthropic API rejected the key (auth or billing); no labels "
                "applied. Check the ANTHROPIC_API_KEY secret and its credit."
            )
        print(
            "error: pipeline produced no successful rows (see row errors above)",
            file=sys.stderr,
        )
        return 1

    # Pipeline.run() preserves input type: we pass list[dict], we get
    # list[dict] back. (See PipelineResult.data type annotation.)
    row = result.data[0]
    labels: list[str] = []

    kind = row.get("kind", "").strip().lower()
    if kind in {"bug", "enhancement", "documentation", "question"}:
        labels.append(kind)

    if str(row.get("needs_info", "")).lower() == "true":
        labels.append("needs info")

    if str(row.get("good_first_issue", "")).lower() == "true":
        labels.append("good first issue")

    print(",".join(labels))
    return 0


if __name__ == "__main__":
    sys.exit(main())
