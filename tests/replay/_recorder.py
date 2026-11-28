"""Record a cassette from the real API. Only used when ``ACCRUE_REPLAY=record``.

The recorder stores nothing but the pinned headers and redacted bodies, saves
only when every response had the expected status, and stops at a token ceiling.
"""

from __future__ import annotations

import datetime
import json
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
HOSTS = ("api.anthropic.com", "api.openai.com", "generativelanguage.googleapis.com")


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
    """An upper estimate of what a request could cost, from its size and limit.

    Raises:
        RecordRefused: When the request sets no output limit.
    """
    if body is None:
        return 0
    limit = None
    if isinstance(body, dict):
        config = body.get("generationConfig") or {}
        limit = (
            body.get("max_tokens")
            or body.get("max_completion_tokens")
            or body.get("max_output_tokens")
            or config.get("maxOutputTokens")
        )
    if not limit:
        raise RecordRefused("the request sets no output token limit")
    return int(limit) + size // 2


class TokenBudget:
    """A running token total for the whole recording session."""

    def __init__(self, ceiling: int = DEFAULT_TOKEN_CEILING):
        self.ceiling = ceiling
        self.spent = 0

    def check(self, estimate: int) -> None:
        """Refuse a request that could pass the ceiling.

        Raises:
            RecordRefused: When it could.
        """
        if self.spent + estimate > self.ceiling:
            raise RecordRefused(
                f"token ceiling: {self.spent} used, this request could use {estimate}, "
                f"the ceiling is {self.ceiling}"
            )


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
            sent = self._before(request, await request.aread())
            try:
                response = await original(client, request, **kwargs)
                content = await response.aread()
            except Exception as exc:
                raise self._refuse(f"the request failed: {type(exc).__name__}") from exc
            self._after(sent, response, content)
            return response

        return send

    def _sync_send(self, original: Any) -> Any:
        def send(client, request, **kwargs):
            sent = self._before(request, request.read())
            try:
                response = original(client, request, **kwargs)
                content = response.read()
            except Exception as exc:
                raise self._refuse(f"the request failed: {type(exc).__name__}") from exc
            self._after(sent, response, content)
            return response

        return send

    def _refuse(self, problem: str) -> RecordRefused:
        # CI logs are public too: a provider's error can name the organisation.
        problem = self._redactor.text(problem)
        if contains_key(problem, self._keys) or scan(problem):
            problem = problem.split(":")[0] + ": (details withheld: they identify the account)"
        self._problems.append(problem)
        return RecordRefused(problem)

    def _before(self, http_request: Any, content: bytes) -> Request:
        try:
            if self._problems:
                raise RecordRefused("an earlier request of this scenario was refused")
            if http_request.url.scheme != "https" or http_request.url.host not in HOSTS:
                raise RecordRefused(f"{http_request.url.host} is not a provider's own endpoint")
            sent = normalise_request(http_request, content)
            self._budget.check(worst_case_tokens(sent.raw, len(content)))
        except Exception as exc:
            raise self._refuse(str(exc)) from exc
        return sent

    def _after(self, sent: Request, http_response: Any, content: bytes) -> None:
        status = http_response.status_code
        try:
            body = json.loads(content)
        except ValueError as exc:
            raise self._refuse(f"HTTP {status} response is not JSON") from exc
        used = tokens_used(body)
        self._budget.spent += used
        self.tokens += used
        if status != self._expect_status:
            error = json.dumps(body.get("error")) if isinstance(body, dict) else ""
            raise self._refuse(f"HTTP {status}, expected {self._expect_status}: {error}")

        self.requests.append(sent)
        stored = self._redactor.json(body)
        self.responses.append(stored)
        raw = self._redactor.json(sent.raw)
        self._interactions.append(
            Interaction(
                Request(
                    method=sent.method,
                    url=self._redactor.text(sent.url),
                    query=self._redactor.json(sent.query),
                    headers=sent.headers,
                    json=normalise_body(raw),
                    raw=raw,
                ),
                Response(
                    status=status,
                    headers={
                        k: http_response.headers[k]
                        for k in RESPONSE_HEADERS
                        if k in http_response.headers
                    },
                    json=stored,
                ),
            )
        )

    def problems(self) -> list[str]:
        """Why the recording cannot be saved."""
        return list(self._problems)

    def build(self) -> Cassette:
        """The cassette as it would be saved."""
        raws = [i.request.raw for i in self._interactions]
        models = {r["model"] for r in raws if isinstance(r, dict) and "model" in r}
        versions = {
            i.request.headers["anthropic-version"]
            for i in self._interactions
            if "anthropic-version" in i.request.headers
        }
        meta = {
            "schema": SCHEMA_VERSION,
            "scenario": self.name,
            "provider": self.name.split("/")[0],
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
