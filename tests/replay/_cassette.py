"""Replay recorded provider conversations at the HTTP layer.

A cassette is one ordered conversation: the requests accrue put on the wire and
the responses the provider sent back. :class:`Player` answers requests from it
and fails when a request differs. The real provider SDK runs in full above it.

Standard library only, apart from whichever HTTP library the SDK itself uses.
How to replay, record and read a failure: ``tests/replay/README.md``.
"""

from __future__ import annotations

import datetime
import difflib
import hashlib
import importlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import parse_qsl, urlsplit

SCHEMA_VERSION = 1

#: How prompt wording is compared. ``"loose"``: a difference only in prompt text
#: passes and is listed as prose drift at the end of the run. ``"strict"``: it
#: fails like any other difference, so every wording change needs a re-record.
PROSE_MATCHING = "loose"

#: Where prompt text lives in each provider's request body. Nothing else is loose.
PROSE_PATHS = (
    # Anthropic Messages, OpenAI Chat Completions
    "$.system[*].text",
    "$.messages[*].content",
    "$.messages[*].content[*].text",
    # OpenAI Responses
    "$.instructions",
    "$.input[*].content",
    # Gemini
    "$.contents[*].parts[*].text",
    "$.systemInstruction.parts[*].text",
)

#: Request headers that are part of the contract. No other header is stored.
PINNED_HEADERS = ("anthropic-version", "anthropic-beta", "openai-beta", "content-type")
#: Response headers that are stored. Everything else is dropped.
RESPONSE_HEADERS = ("content-type", "retry-after")

#: Strings longer than this in a request are stored as a hash and a length.
BLOB_THRESHOLD = 2000
#: Prompt text is kept in full up to here, so that wording drift can be read.
PROSE_BLOB_THRESHOLD = 6000

CASSETTE_DIR = Path(__file__).parent / "cassettes"
HTTP_MODULES = ("httpx", "httpx2")


class CassetteMismatch(Exception):
    """A replayed run did not make the requests its cassette holds."""


# ---------------------------------------------------------------------------
# Normalising
# ---------------------------------------------------------------------------


def _blob(text: str) -> dict[str, Any]:
    data = text.encode("utf-8")
    return {"$blob": "sha256:" + hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def normalise_body(value: Any, _path: str = "$", *, _is_document: bool = False) -> Any:
    """Replace long strings and base64 document data with a hash and a length."""
    if isinstance(value, str):
        limit = PROSE_BLOB_THRESHOLD if _is_prose_path(_path) else BLOB_THRESHOLD
        return _blob(value) if _is_document or len(value) > limit else value
    if isinstance(value, list):
        return [normalise_body(v, f"{_path}[{i}]") for i, v in enumerate(value)]
    if isinstance(value, dict):
        # Anthropic: {"type": "base64", "data": ...}. Gemini: {"mimeType": ..., "data": ...}.
        document = value.get("type") == "base64" or "mimeType" in value
        return {
            k: normalise_body(v, f"{_path}.{k}", _is_document=document and k == "data")
            for k, v in value.items()
        }
    return value


@dataclass
class Request:
    """One request in comparable form. ``raw`` is the parsed body before blobs."""

    method: str
    url: str
    query: list[list[str]]
    headers: dict[str, str]
    json: Any
    raw: Any = None

    def to_dict(self) -> dict[str, Any]:
        """The stored form."""
        out: dict[str, Any] = {"method": self.method, "url": self.url}
        if self.query:
            out["query"] = self.query
        out["headers"] = self.headers
        out["json"] = encode_text(self.json)
        return out

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Request:
        """Read the stored form."""
        body = decode_text(data.get("json"))
        return cls(
            method=data["method"],
            url=data["url"],
            query=[list(pair) for pair in data.get("query", [])],
            headers=dict(data["headers"]),
            json=body,
            raw=body,
        )


def normalise_request(request: Any, content: bytes) -> Request:
    """Build a :class:`Request` from an ``httpx``/``httpx2`` request and its body.

    Raises:
        CassetteMismatch: When the body is neither empty nor JSON.
    """
    parts = urlsplit(str(request.url))
    headers = {name: request.headers[name] for name in PINNED_HEADERS if name in request.headers}
    media_type = headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type:
        headers["content-type"] = media_type
    body: Any = None
    if content:
        if media_type != "application/json":
            raise CassetteMismatch(
                f"{request.method} {parts.path}: cannot compare a {media_type or 'untyped'} body; "
                "only JSON bodies are supported so far."
            )
        body = json.loads(content)
    return Request(
        method=request.method,
        url=f"{parts.scheme}://{parts.netloc}{parts.path}",
        # An API key in the query string is never stored or compared.
        query=sorted([k, v] for k, v in parse_qsl(parts.query, True) if k != "key"),
        headers=headers,
        json=normalise_body(body),
        raw=body,
    )


def encode_text(value: Any) -> Any:
    """Store multi-line strings as a list of lines, so a change is a line diff."""
    if isinstance(value, str) and "\n" in value:
        return {"$text": value.split("\n")}
    if isinstance(value, list):
        return [encode_text(v) for v in value]
    if isinstance(value, dict):
        return {k: encode_text(v) for k, v in value.items()}
    return value


def decode_text(value: Any) -> Any:
    """Reverse :func:`encode_text`."""
    if isinstance(value, dict):
        if set(value) == {"$text"}:
            return "\n".join(value["$text"])
        return {k: decode_text(v) for k, v in value.items()}
    if isinstance(value, list):
        return [decode_text(v) for v in value]
    return value


# ---------------------------------------------------------------------------
# Comparing
# ---------------------------------------------------------------------------


@dataclass
class Difference:
    """One JSON path that differs between the recorded and the sent request."""

    kind: str  # "+" sent, not in cassette; "-" in cassette, not sent; "~" changed
    path: str
    recorded: Any = None
    sent: Any = None
    prose: bool = False

    def __str__(self) -> str:
        if self.kind == "+":
            return f"+ {self.path}: {_short(self.sent)} (sent, not in cassette)"
        if self.kind == "-":
            return f"- {self.path}: {_short(self.recorded)} (in cassette, not sent)"
        return f"~ {self.path}: {_short(self.recorded)} (cassette) -> {_short(self.sent)} (sent)"


def wording_diff(recorded: Any, sent: Any) -> list[str]:
    """The lines that differ between two prompt texts, or how their sizes changed."""
    if isinstance(recorded, str) and isinstance(sent, str):
        diff = difflib.unified_diff(recorded.split("\n"), sent.split("\n"), n=0, lineterm="")
        changed = list(diff)[2:]  # without the file header
        lines = [f"{line[0]} {line[1:]}" for line in changed if line[0] in "-+"]
        if recorded.split() == sent.split():
            return ["only white space differs:"] + [f"{line[0]} {line[2:]!r}" for line in lines]
        return lines
    sizes = [
        v["bytes"] if isinstance(v, dict) else len(v.encode("utf-8")) for v in (recorded, sent)
    ]
    return [
        f"content differs (too long to store): {sizes[0]} bytes in the cassette, {sizes[1]} sent"
    ]


def _short(value: Any, limit: int = 100) -> str:
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _is_prose_path(path: str) -> bool:
    return re.sub(r"\[\d+\]", "[*]", path) in PROSE_PATHS


def _is_text(value: Any) -> bool:
    return isinstance(value, str) or (isinstance(value, dict) and "$blob" in value)


def _is_blank(value: Any) -> bool:
    return isinstance(value, str) and not value.strip()


def diff_json(recorded: Any, sent: Any, path: str = "$") -> list[Difference]:
    """Differences between two bodies. Key order is ignored, list order is not."""
    if _is_prose_path(path) and _is_text(recorded) and _is_text(sent):
        # Other words are drift. Losing the prompt altogether is not.
        loose = PROSE_MATCHING == "loose" and _is_blank(recorded) == _is_blank(sent)
        return [] if recorded == sent else [Difference("~", path, recorded, sent, prose=loose)]
    out: list[Difference] = []
    if isinstance(recorded, dict) and isinstance(sent, dict):
        for key in sorted(set(recorded) | set(sent)):
            child = f"{path}.{key}"
            if key not in recorded:
                out.append(Difference("+", child, sent=sent[key]))
            elif key not in sent:
                out.append(Difference("-", child, recorded=recorded[key]))
            else:
                out.extend(diff_json(recorded[key], sent[key], child))
    elif isinstance(recorded, list) and isinstance(sent, list):
        for i in range(max(len(recorded), len(sent))):
            child = f"{path}[{i}]"
            if i >= len(recorded):
                out.append(Difference("+", child, sent=sent[i]))
            elif i >= len(sent):
                out.append(Difference("-", child, recorded=recorded[i]))
            else:
                out.extend(diff_json(recorded[i], sent[i], child))
    # JSON tells 1, 1.0 and true apart; Python's == does not.
    elif type(recorded) is not type(sent) or recorded != sent:
        out.append(Difference("~", path, recorded, sent))
    return out


def diff_request(recorded: Request, sent: Request) -> list[Difference]:
    """Every difference between two requests, headers and query included."""
    out = [
        Difference("~", what, getattr(recorded, what), getattr(sent, what))
        for what in ("method", "url", "query")
        if getattr(recorded, what) != getattr(sent, what)
    ]
    out.extend(diff_json(recorded.headers, sent.headers, "header"))
    out.extend(diff_json(recorded.json, sent.json))
    return out


# ---------------------------------------------------------------------------
# Cassettes
# ---------------------------------------------------------------------------


@dataclass
class Response:
    """One stored response."""

    status: int
    headers: dict[str, str]
    json: Any


@dataclass
class Interaction:
    """One request and its response. ``synthetic`` marks a hand-written response."""

    request: Request
    response: Response
    synthetic: bool = False


@dataclass
class Cassette:
    """An ordered conversation with a provider."""

    name: str
    meta: dict[str, Any] = field(default_factory=dict)
    interactions: list[Interaction] = field(default_factory=list)

    def to_json(self) -> str:
        """The file's text."""
        items = []
        for i in self.interactions:
            item: dict[str, Any] = {
                "request": i.request.to_dict(),
                "response": {
                    "status": i.response.status,
                    "headers": i.response.headers,
                    "json": encode_text(i.response.json),
                },
            }
            if i.synthetic:
                item["synthetic"] = True
            items.append(item)
        data = {"meta": self.meta, "interactions": items}
        return json.dumps(data, indent=2, ensure_ascii=False) + "\n"

    def save(self, path: Path) -> None:
        """Write the cassette to *path*."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(self.to_json().encode("utf-8"))

    @classmethod
    def load(cls, path: Path, name: str | None = None) -> Cassette:
        """Read the cassette at *path*.

        Raises:
            CassetteMismatch: When the file is missing or has another schema.
        """
        name = name or f"{path.parent.name}/{path.stem}"
        if not path.is_file():
            raise CassetteMismatch(
                f"no cassette {name!r}: a missing cassette is a failure, not a recording.\n"
                f"{record_hint(name)}"
            )
        data = json.loads(path.read_text(encoding="utf-8"))
        schema = data["meta"].get("schema")
        if schema != SCHEMA_VERSION:
            raise CassetteMismatch(f"cassette {name!r} has schema {schema}, not {SCHEMA_VERSION}")
        interactions = [
            Interaction(
                request=Request.from_dict(item["request"]),
                response=Response(
                    status=item["response"]["status"],
                    headers=dict(item["response"]["headers"]),
                    json=decode_text(item["response"]["json"]),
                ),
                synthetic=item.get("synthetic", False),
            )
            for item in data["interactions"]
        ]
        return cls(name=name, meta=data["meta"], interactions=interactions)


def cassette_path(name: str) -> Path:
    """Where the cassette called ``provider/scenario`` lives."""
    return CASSETTE_DIR.joinpath(*name.split("/")).with_suffix(".json")


def record_hint(name: str) -> str:
    """How to record *name*."""
    scenario = name.split("/")[-1]
    return (
        "If the change is intended, re-record it:\n"
        f'  ACCRUE_REPLAY=record pytest tests/replay -k "{scenario}"\n'
        "or with the replay-record workflow (tests/replay/README.md)."
    )


# ---------------------------------------------------------------------------
# Replaying
# ---------------------------------------------------------------------------


def http_modules() -> list[Any]:
    """The installed HTTP libraries a provider SDK may use."""
    found = []
    for name in HTTP_MODULES:
        try:
            found.append(importlib.import_module(name))
        except ModuleNotFoundError as exc:
            if exc.name != name:  # installed, but broken
                raise
    return found


class Player:
    """Answers requests from one cassette, and reports everything that differs.

    An exception raised inside ``send`` is not enough to fail a test: the SDK
    wraps it as a connection error and the pipeline records a failed row. So
    every mismatch is also kept, and :meth:`finish` raises if there were any.

    Attributes:
        requests: The requests sent so far, in order.
        responses: The stored response bodies served so far, in order.
        prose_drift: Wording differences that were let through.
    """

    def __init__(self, cassette: Cassette):
        self.cassette = cassette
        self.requests: list[Request] = []
        self.responses: list[Any] = []
        self.prose_drift: list[str] = []
        self._problems: list[str] = []
        self._used: dict[int, Request] = {}

    def install(self, monkeypatch: Any) -> None:
        """Patch the same four ``send`` methods the network kill patches."""
        for module in http_modules():

            async def async_send(_client, request, *, _module=module, **_kwargs):
                try:
                    content = await request.aread()
                except Exception as exc:
                    raise self._fail(f"cannot read the request body: {exc!r}") from exc
                return self.answer(request, content, _module)

            def sync_send(_client, request, *, _module=module, **_kwargs):
                try:
                    content = request.read()
                except Exception as exc:
                    raise self._fail(f"cannot read the request body: {exc!r}") from exc
                return self.answer(request, content, _module)

            monkeypatch.setattr(module.AsyncClient, "send", async_send)
            monkeypatch.setattr(module.Client, "send", sync_send)

    def answer(self, http_request: Any, content: bytes, module: Any) -> Any:
        """Return the recorded response for *http_request*, or raise."""
        response = self._match(http_request, content)
        http_response = module.Response(
            response.status,
            headers=response.headers,
            content=json.dumps(response.json).encode("utf-8"),
            request=http_request,
        )
        http_response.elapsed = datetime.timedelta(0)
        return http_response

    def _match(self, http_request: Any, content: bytes) -> Response:
        try:
            sent = normalise_request(http_request, content)
        except Exception as exc:
            raise self._fail(str(exc)) from exc
        self.requests.append(sent)

        candidates = [
            (index, diff_request(interaction.request, sent))
            for index, interaction in enumerate(self.cassette.interactions)
            if index not in self._used
        ]
        # An exact match wins, then the one that differs least in wording. Equal
        # candidates are used first-in, first-out, which replays polling.
        usable = [c for c in candidates if all(d.prose for d in c[1])]
        chosen = min(usable, key=lambda c: len(c[1]), default=None)
        if chosen is None:
            raise self._fail(self._explain(sent, candidates))

        index, drift = chosen
        self._used[index] = sent
        for d in drift:
            changed = "".join(f"\n  {line}" for line in wording_diff(d.recorded, d.sent))
            self.prose_drift.append(f"{self.cassette.name} [{index}] {d.path}{changed}")
        response = self.cassette.interactions[index].response
        self.responses.append(response.json)
        return response

    # -- reporting ---------------------------------------------------------

    def _fail(self, problem: str) -> CassetteMismatch:
        self._problems.append(problem)
        return CassetteMismatch(problem)

    def _explain(self, sent: Request, candidates: list[tuple[int, list[Difference]]]) -> str:
        head = f"request {len(self.requests)}: {sent.method} {sent.url}"
        if not candidates:
            total = len(self.cassette.interactions)
            return f"{head}\n  was not expected: all {total} recorded requests are already used"
        # Show the closest candidate, preferring one for the same endpoint.
        index, differences = min(
            candidates,
            key=lambda c: (
                sum(d.path in ("method", "url") for d in c[1]),
                sum(not d.prose for d in c[1]),
            ),
        )
        lines = [f"{head}\n  differs from interaction [{index}]:"]
        lines += [f"  {d}" for d in differences if not d.prose]
        return "\n".join(lines)

    def problems(self) -> list[str]:
        """Everything that differed, including recorded requests never made."""
        out = list(self._problems)
        recorded = [i.request.json for i in self.cassette.interactions]
        used = sorted(self._used)
        for n, i in enumerate(used):
            for j in used[n + 1 :]:
                # Loose wording must not hide every row getting the same prompt.
                same = self._used[i].json == self._used[j].json
                if same and recorded[i] != recorded[j]:
                    out.append(f"interactions [{i}] and [{j}] differ, but the same body was sent")
        total = len(self.cassette.interactions)
        unused = [i for i in range(total) if i not in self._used]
        if unused:
            named = (self.cassette.interactions[i].request for i in unused)
            out.append(
                f"cassette has {total} requests, replay used {len(self._used)}; never requested: "
                + ", ".join(f"[{i}] {r.method} {r.url}" for i, r in zip(unused, named))
            )
        return out

    def finish(self) -> None:
        """Fail if anything differed.

        Raises:
            CassetteMismatch: Naming the cassette and every differing field.
        """
        problems = self.problems()
        if problems:
            raise CassetteMismatch(
                f"cassette {self.cassette.name!r} does not match this run\n"
                + "\n".join(problems)
                + f"\n{record_hint(self.cassette.name)}"
            )
