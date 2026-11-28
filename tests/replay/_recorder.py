"""Record a cassette from the real API. Only used when ``ACCRUE_REPLAY=record``.

The recorder stores nothing but the pinned headers and redacted bodies, saves
only when every response had the expected status, and stops at a token ceiling.
"""

from __future__ import annotations

import datetime
import json
import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ._cassette import (
    RESPONSE_HEADERS,
    SCHEMA_VERSION,
    Cassette,
    Interaction,
    Request,
    Response,
    normalise_body,
    normalise_request,
)
from ._redact import Redactor, contains_key, scan

DEFAULT_TOKEN_CEILING = 300_000
HOSTS = {
    "anthropic": "api.anthropic.com",
    "openai": "api.openai.com",
    "google": "generativelanguage.googleapis.com",
}
#: Allowance for a document, which is billed by the page and not by the byte.
DOCUMENT_TOKENS = 20_000


class RecordRefused(Exception):
    """The recorder will not send a request, or will not save a cassette."""


def tokens_used(body: Any) -> int:
    """Every token a response was billed for, whichever provider sent it."""
    if not isinstance(body, dict):
        return 0
    if isinstance(body.get("usageMetadata"), dict):
        return int(body["usageMetadata"].get("totalTokenCount") or 0)
    usage = body.get("usage")
    if not isinstance(usage, dict):
        return 0
    if "total_tokens" in usage:
        return int(usage["total_tokens"] or 0)
    names = (
        "input_tokens",
        "output_tokens",
        "cache_creation_input_tokens",
        "cache_read_input_tokens",
    )
    return sum(int(usage.get(name) or 0) for name in names)


def worst_case_tokens(body: Any, size: int) -> int:
    """An upper bound on what a request could cost: a token per byte sent, plus
    its output limit, plus an allowance per document.

    Raises:
        RecordRefused: When there is no such bound.
    """
    if body is None:
        return 0
    body = body if isinstance(body, dict) else {}
    config = body.get("generationConfig") or {}
    if body.get("tools"):
        raise RecordRefused("the request uses tools, whose cost has no bound here")
    if (body.get("n") or 1) > 1 or (config.get("candidateCount") or 1) > 1:
        raise RecordRefused("the request asks for more than one answer")
    limits = [
        body.get("max_tokens"),
        body.get("max_completion_tokens"),
        body.get("max_output_tokens"),
        config.get("maxOutputTokens"),
    ]
    if not any(limits):
        raise RecordRefused("the request sets no output token limit")
    documents = json.dumps(body).count("application/pdf")
    return max(int(limit or 0) for limit in limits) + size + documents * DOCUMENT_TOKENS


class TokenBudget:
    """A running token total for the whole recording session.

    A request's worst case is reserved before it is sent, so requests in flight
    together cannot pass the ceiling. It stays reserved if the request fails.
    """

    def __init__(self, ceiling: int = DEFAULT_TOKEN_CEILING):
        self.ceiling = ceiling
        self.spent = 0

    def reserve(self, estimate: int) -> None:
        """Set *estimate* aside, or refuse a request that could pass the ceiling.

        Raises:
            RecordRefused: When it could.
        """
        if self.spent + estimate > self.ceiling:
            raise RecordRefused(
                f"token ceiling: {self.spent} used, this request could use {estimate}, "
                f"the ceiling is {self.ceiling}"
            )
        self.spent += estimate

    def settle(self, estimate: int, used: int) -> None:
        """Replace a reservation with what the response was billed for."""
        self.spent += used - estimate


def _reason(status: int, body: Any) -> str:
    """What may be said about an error. Other statuses can name the account."""
    error = body.get("error") if isinstance(body, dict) else None
    if not isinstance(error, dict):
        return "(no error object)"
    kind = error.get("type") or error.get("status") or error.get("code")
    return f"{kind}: {error.get('message')}" if status == 400 else str(kind)


class Recorder:
    """Sends requests to the real API and builds a cassette from what happened.

    Offers the attributes of :class:`~tests.replay._cassette.Player` that
    scenarios read, so the same test body records and replays.

    Args:
        name: The cassette, as ``provider/scenario``.
        path: Where to save it.
        originals: The real ``send`` for each ``(class, is_async)``.
        keys: Real key values, which must never reach the file.
        budget: Shared by every scenario of the session.
        expect_status: The status every response must have.
        meta: Extra ``meta`` entries (SDK version, commit).
    """

    def __init__(
        self,
        name: str,
        path: Path,
        originals: Mapping[tuple[type, bool], Any],
        keys: list[str],
        budget: TokenBudget,
        expect_status: int = 200,
        meta: dict[str, Any] | None = None,
    ):
        self.name = name
        self.path = path
        self.requests: list[Request] = []
        self.responses: list[Any] = []
        self.prose_drift: list[str] = []
        self._originals = originals
        self._provider = name.split("/")[0]
        self._keys = keys
        self._budget = budget
        self._expect_status = expect_status
        self._meta = meta or {}
        self._redactor = Redactor()
        self._interactions: list[Interaction] = []
        self._problems: list[str] = []
        self.tokens = 0

    def install(self, monkeypatch: Any) -> None:
        """Wrap the real ``send`` methods."""
        for (cls, is_async), original in self._originals.items():
            wrapper = self._async_send(original) if is_async else self._sync_send(original)
            monkeypatch.setattr(cls, "send", wrapper)

    def _async_send(self, original: Any) -> Any:
        async def send(client, request, **kwargs):
            sent, estimate = self._before(request, await request.aread())
            kwargs["follow_redirects"] = False  # a redirect could carry the key elsewhere
            try:
                response = await original(client, request, **kwargs)
                content = await response.aread()
            except BaseException as exc:  # a cancelled request was sent too
                raise self._failed(exc) from exc
            self._after(sent, estimate, response, content)
            return response

        return send

    def _sync_send(self, original: Any) -> Any:
        def send(client, request, **kwargs):
            sent, estimate = self._before(request, request.read())
            kwargs["follow_redirects"] = False
            try:
                response = original(client, request, **kwargs)
                content = response.read()
            except BaseException as exc:
                raise self._failed(exc) from exc
            self._after(sent, estimate, response, content)
            return response

        return send

    def _failed(self, exc: BaseException) -> BaseException:
        refused = self._refuse(f"the request failed: {type(exc).__name__}")
        return refused if isinstance(exc, Exception) else exc

    def _refuse(self, problem: str) -> RecordRefused:
        # CI logs are public too, so an error must not name the account.
        problem = self._redactor.text(problem)
        if contains_key(problem, self._keys) or scan(problem):
            problem = problem.split(":")[0] + ": (details withheld: they identify the account)"
        self._problems.append(problem)
        return RecordRefused(problem)

    def _before(self, http_request: Any, content: bytes) -> tuple[Request, int]:
        try:
            if self._problems:
                raise RecordRefused("an earlier request of this scenario was refused")
            url = http_request.url
            if url.scheme != "https" or url.host != HOSTS[self._provider]:
                raise RecordRefused(f"{url.host} is not {self._provider}'s own endpoint")
            sent = normalise_request(http_request, content)
            estimate = worst_case_tokens(sent.raw, len(content))
            self._budget.reserve(estimate)
        except Exception as exc:
            raise self._refuse(str(exc)) from exc
        return sent, estimate

    def _after(self, sent: Request, estimate: int, http_response: Any, content: bytes) -> None:
        try:
            self._store(sent, estimate, http_response, content)
        except RecordRefused as exc:
            raise self._refuse(str(exc)) from exc
        except Exception as exc:
            raise self._refuse(f"cannot store the response: {type(exc).__name__}") from exc

    def _store(self, sent: Request, estimate: int, http_response: Any, content: bytes) -> None:
        status = http_response.status_code
        try:
            body = json.loads(content)
        except ValueError as exc:
            raise RecordRefused(f"HTTP {status} response is not JSON") from exc
        used = tokens_used(body)
        self.tokens += used
        # An error is not billed; a success that reports no usage keeps its estimate.
        if used or status >= 400 or sent.raw is None:
            self._budget.settle(estimate, used)
        if status != self._expect_status:
            raise RecordRefused(
                f"HTTP {status}, expected {self._expect_status}: {_reason(status, body)}"
            )

        self.requests.append(sent)
        raw = self._redactor.sent(sent.raw)
        url = self._redactor.sent(sent.url)
        query = self._redactor.sent(sent.query)
        stored = self._redactor.json(body)
        self.responses.append(stored)
        headers = {
            k: http_response.headers[k] for k in RESPONSE_HEADERS if k in http_response.headers
        }
        self._interactions.append(
            Interaction(
                Request(sent.method, url, query, sent.headers, normalise_body(raw), raw),
                Response(status, headers, stored),
            )
        )

    def problems(self) -> list[str]:
        """Why the recording cannot be saved."""
        return list(self._problems)

    def build(self) -> Cassette:
        """The cassette as it would be saved."""
        raws = [i.request.raw for i in self._interactions]
        models = {r["model"] for r in raws if isinstance(r, dict) and "model" in r}
        # Gemini names the model in the URL.
        urls = (i.request.url for i in self._interactions)
        models |= {m.group(1) for m in (re.search(r"/models/([^/:]+):", u) for u in urls) if m}
        versions = {
            i.request.headers["anthropic-version"]
            for i in self._interactions
            if "anthropic-version" in i.request.headers
        }
        meta = {
            "schema": SCHEMA_VERSION,
            "scenario": self.name,
            "provider": self._provider,
            "model": ", ".join(sorted(models)),
            "recorded": datetime.date.today().isoformat(),
            **({"api_version": ", ".join(sorted(versions))} if versions else {}),
            **self._meta,
            "tokens": self.tokens,
        }
        return Cassette(self.name, meta, self._interactions)

    def finish(self) -> None:
        """Save the cassette.

        Raises:
            RecordRefused: When a response was unexpected, nothing was
                recorded, or the result holds anything that must stay private.
        """
        if self._problems:
            raise RecordRefused(f"{self.name} not saved:\n" + "\n".join(self._problems))
        if not self._interactions:
            raise RecordRefused(f"{self.name} not saved: no request was made")
        cassette = self.build()
        text = cassette.to_json()
        if contains_key(text, self._keys):
            raise RecordRefused(f"{self.name} not saved: it contains an API key")
        found = scan(text)
        if found:
            raise RecordRefused(f"{self.name} not saved: it contains {', '.join(found)}")
        cassette.save(self.path)
