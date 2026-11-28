"""What a cassette may hold. This is a public repo.

:class:`Redactor` cleans a conversation while it is recorded. :func:`scan` checks
the result, when it is saved and again on every PR.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Iterable, Iterator
from typing import Any

# Longest first, so ``msgbatch_`` is not read as ``msg``.
_PREFIXES = (
    "msgbatch|chatcmpl|srvtoolu|wrkspc|toolu|batch|proj|resp|file|user|call|msg|req|org|fc|rs"
)
#: A provider id: a known prefix and a long run with a digit in it.
_ID = re.compile(
    rf"\b({_PREFIXES})([-_])(?!REPLAY\d{{4}}(?![\w-]))(?=[\w-]*\d)[A-Za-z0-9_-]{{16,}}"
)

#: Opaque values tied to the account that made the request. Nothing reads them.
_OPAQUE_KEYS = (
    "signature",
    "thoughtSignature",
    "thought_signature",
    "encrypted_content",
    "encrypted_index",
    "responseId",
)
_OPAQUE = "REPLAY_OPAQUE"

_HOSTS = (
    r"(?:api\.anthropic\.com|api\.openai\.com|generativelanguage\.googleapis\.com"
    r"|(?:www\.)?example\.com|docs\.claude\.com|platform\.claude\.com"
    r"|docs\.anthropic\.com|platform\.openai\.com|ai\.google\.dev)"
)
_FORBIDDEN = {
    "API key": r"(?<![A-Za-z0-9])sk-[A-Za-z0-9_*\-]{8,}|AIza[A-Za-z0-9_\-]{20,}"
    r"|gh[pousr]_[A-Za-z0-9]{20,}|github_pat_\w+|AQ\.[A-Za-z0-9_\-]{20,}",
    "auth header": r"(?i)\b(?:x-api-key|x-goog-api-key|authorization|(?:set-)?cookie)\b\"?\s*:"
    r"|\bbearer\s+[\w.-]{8,}",
    "organisation id": r"(?i)\borg-(?!REPLAY\d{4}(?![\w-]))[a-z0-9]{8,}"
    r"|anthropic-organization|openai-organization",
    "Google project": r"\bprojects/\d+",
    "UUID": r"(?i)\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b",
    "email address": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "provider id": _ID.pattern,
    "unexpected host": rf"https?://(?!{_HOSTS}(?![\w.:@-]))\S+",
}


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for key, item in value.items():
            yield key
            yield from _strings(item)


def _is_opaque(owner: dict[str, Any], key: str) -> bool:
    redacted_thinking = owner.get("type") == "redacted_thinking" and key == "data"
    return (key in _OPAQUE_KEYS or redacted_thinking) and isinstance(owner[key], str)


def _account_bound(value: Any) -> bool:
    if isinstance(value, list):
        return any(_account_bound(v) for v in value)
    if isinstance(value, dict):
        return any(
            (_is_opaque(value, k) and v not in (_OPAQUE, "")) or _account_bound(v)
            for k, v in value.items()
        )
    return False


def scan(text: str) -> list[str]:
    """What in *text* must not be published. Never repeats the match itself.

    JSON is checked both as written and decoded, so an escape hides nothing.
    """
    found = set()
    texts = [text]
    try:
        data = json.loads(text)
    except ValueError:
        pass
    else:
        texts += _strings(data)
        if _account_bound(data):
            found.add("account-bound value")
    for label, pattern in _FORBIDDEN.items():
        if any(re.search(pattern, t) for t in texts):
            found.add(label)
    return sorted(found)


def contains_key(text: str, keys: Iterable[str]) -> bool:
    """Whether *text* holds any of *keys*, as it is or base64-encoded."""
    for key in filter(None, keys):
        if key in text:
            return True
        # Inside other encoded data the key can start at any of three offsets.
        # The first and last few characters depend on its neighbours: skip them.
        for offset in range(3):
            raw = b"\0" * offset + key.encode("utf-8")
            for encode in (base64.b64encode, base64.urlsafe_b64encode):
                if encode(raw).decode()[4 if offset else 0 :].rstrip("=")[:-4] in text:
                    return True
    return False


class Redactor:
    """Replaces provider ids with stable placeholders, the same one each time.

    A batch id in a response comes back in the URL of a later request, so the
    mapping is kept for the whole conversation.
    """

    def __init__(self) -> None:
        self._seen: dict[str, str] = {}
        self._counts: dict[str, int] = {}

    def text(self, value: str) -> str:
        """Redact one string."""
        return _ID.sub(self._placeholder, value)

    def sent(self, value: Any) -> Any:
        """Redact a request: only ids that an earlier response returned.

        Anything else that looks like an id is accrue's own text, and has to be
        the same on every replay.
        """
        if isinstance(value, str):
            return _ID.sub(lambda m: self._seen.get(m.group(0), m.group(0)), value)
        if isinstance(value, list):
            return [self.sent(v) for v in value]
        if isinstance(value, dict):
            return {k: self.sent(v) for k, v in value.items()}
        return value

    def _placeholder(self, match: re.Match[str]) -> str:
        real = match.group(0)
        if real not in self._seen:
            prefix = match.group(1) + match.group(2)
            self._counts[prefix] = self._counts.get(prefix, 0) + 1
            self._seen[real] = f"{prefix}REPLAY{self._counts[prefix]:04d}"
        return self._seen[real]

    def json(self, value: Any) -> Any:
        """Redact every string in a JSON value."""
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, list):
            return [self.json(v) for v in value]
        if isinstance(value, dict):
            return {
                k: (_OPAQUE if v else v) if _is_opaque(value, k) else self.json(v)
                for k, v in value.items()
            }
        return value
