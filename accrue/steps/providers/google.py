"""Google Gemini provider adapter — optional extra: pip install 'accrue[google]'."""

from __future__ import annotations

import logging
import os
import re
from typing import Any
from urllib.parse import urlsplit

from ...schemas.base import UsageInfo
from ...schemas.grounding import Citation
from ..billing import usage_on_error
from .base import LLMAPIError, LLMResponse, is_json
from .documents import PDF, check_documents, document_bytes, pdf_problem

logger = logging.getLogger(__name__)

# Word-boundary regex for rate-limit detection in Option-B fallback.
# Avoids false positives on words like "iterate", "accelerator", "rated".
_RATE_LIMIT_RE = re.compile(r"\b(rate[\s_-]?limit|resource\s+exhausted)\b", re.IGNORECASE)

# google-api-core is not a dependency of google-genai (which raises its own
# ``google.genai.errors``), so this is usually ``None``.  It is used when the
# package happens to be installed.
try:
    import google.api_core.exceptions as _gax_exc
except ImportError:  # pragma: no cover
    _gax_exc = None  # type: ignore[assignment]


class GoogleClient:
    """Adapter for Google's Gemini models.

    Requires: pip install 'accrue[google]'

    Supports the ``google_search`` grounding tool.  When grounding is active,
    structured outputs (``response_json_schema``) are not sent: Gemini 2.x
    rejects the combination, so the request falls back to JSON mode.

    Gemini often leaves ``grounding_metadata`` (so the sources) out of JSON
    answers, even when it searched.  On Gemini 3 and 4 the request asks for the
    server-side tool calls, which show whether a search ran; they carry no
    source URLs.

    There is no batch path: Gemini steps always run realtime.

    Attributes:
        max_request_bytes: 50 MB, Gemini's inline limit for PDFs, which accrue
            checks before sending (:mod:`accrue.steps.providers.limits`).
    """

    max_request_bytes: int | None = 50_000_000

    def __init__(
        self,
        api_key: str | None = None,
        http_client: Any | None = None,
    ):
        self._api_key = api_key
        self._http_client = http_client
        self._client: Any = None

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from google import genai
            except ImportError:
                raise ImportError("google-genai package required: pip install 'accrue[google]'")
            key = self._api_key or os.environ.get("GOOGLE_API_KEY")
            kwargs: dict[str, Any] = {"api_key": key}
            if self._http_client is not None:
                # google-genai's HttpOptions names the async client
                # ``httpx_async_client``; ``client`` is rejected (#192).
                kwargs["http_options"] = {"httpx_async_client": self._http_client}
            self._client = genai.Client(**kwargs)
        return self._client

    def _document_problem(self, messages: list[dict[str, Any]], model: str) -> str | None:
        """Why this client cannot send *messages*' documents to *model*, or ``None``."""
        if _NO_PDF_MODEL.search(model.lower()):
            return "it does not read documents. Use a Gemini text model"
        return pdf_problem(messages, "Gemini")

    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        provider_kwargs: dict[str, Any] | None = None,
    ) -> LLMResponse:
        check_documents(self, messages, model)
        client = self._get_client()

        # Convert messages to Gemini format
        system_instruction = ""
        contents = []
        for msg in messages:
            if msg["role"] == "system":
                system_instruction = msg["content"]
            elif msg["role"] == "user":
                contents.append({"role": "user", "parts": _parts(msg["content"])})
            elif msg["role"] == "assistant":
                contents.append({"role": "model", "parts": _parts(msg["content"])})

        try:
            from google.genai import types

            config: dict[str, Any] = {
                "temperature": temperature,
                "max_output_tokens": max_tokens,
            }
            if system_instruction:
                config["system_instruction"] = system_instruction

            # Translate tools (e.g. web_search → google_search)
            gemini_tools = _translate_tools(tools, types) if tools else None
            if gemini_tools:
                config["tools"] = gemini_tools

            if response_format:
                fmt_type = response_format.get("type")
                if fmt_type == "json_schema":
                    # Structured outputs: extract schema, pass as response_json_schema.
                    # Not with google_search (see the class docstring).
                    if not gemini_tools:
                        inner = response_format.get("json_schema", {})
                        schema = inner.get("schema", {})
                        config["response_mime_type"] = "application/json"
                        if schema:
                            config["response_json_schema"] = schema
                    else:
                        config["response_mime_type"] = "application/json"
                elif fmt_type == "json_object":
                    config["response_mime_type"] = "application/json"

            # Only for JSON answers: plain text comes back with its metadata.
            reports_searches = bool(gemini_tools and response_format) and _can_report_searches(
                client, model, provider_kwargs, types
            )
            if reports_searches:
                config["tool_config"] = {"include_server_side_tool_invocations": True}

            # Merge provider-specific kwargs into config
            if provider_kwargs:
                config.update(provider_kwargs)

            response = await client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=types.GenerateContentConfig(**config),
            )
        except Exception as exc:
            raise _classify_google_exc(exc, model) from exc

        with usage_on_error(lambda: _usage_from_metadata(response.usage_metadata, model)):
            searched = bool(gemini_tools) and _search_ran(response)
            if reports_searches:
                _drop_tool_parts(response)
            content = response.text or ""

            # Cut off at max_output_tokens: a parse retry would send the same
            # request, documents included, only to be cut off again.
            if response_format and _truncated_at_max_tokens(response) and not is_json(content):
                raise LLMAPIError(
                    f"Google response for model '{model}' was truncated at "
                    f"max_tokens={max_tokens}; the JSON is incomplete. Raise the step's "
                    f"max_tokens (thinking tokens count towards it).",
                    retryable=False,
                )

            # Extract citations from grounding metadata
            citations = _extract_citations(response) if gemini_tools else []

            usage = _usage_from_metadata(response.usage_metadata, model)

            result = LLMResponse(content=content, usage=usage, citations=citations)
            if searched:
                result._searched = True
            elif reports_searches and content:
                # Only now does the absence of a search mean anything.  An empty
                # response (a blocked prompt, say) says nothing either way.
                result._searched = False
            return result


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Speech and embedding models take text only.
_NO_PDF_MODEL = re.compile(r"-tts|embedding")


def _parts(content: Any) -> list[Any]:
    """Convert accrue's message content to Gemini parts.

    Document blocks become inline data.  The Gemini API has no filename field
    for inline data, so a title goes in a text part ahead of its document.
    """
    if not isinstance(content, list):
        return [{"text": content}]
    parts: list[Any] = []
    for block in content:
        kind = block.get("type") if isinstance(block, dict) else None
        if kind == "document":
            if block.get("title"):
                parts.append({"text": f"Document: {block['title']}"})
            parts.append({"inline_data": {"mime_type": PDF, "data": document_bytes(block)}})
        elif kind == "text":
            parts.append({"text": block.get("text", "")})
        else:
            parts.append(block)
    return parts


def _truncated_at_max_tokens(response: Any) -> bool:
    """Whether a Gemini *response* stopped at ``max_output_tokens``."""
    candidates = getattr(response, "candidates", None)
    if not isinstance(candidates, (list, tuple)) or not candidates:
        return False
    reason = getattr(candidates[0], "finish_reason", None)
    return getattr(reason, "value", reason) == "MAX_TOKENS"


def _usage_from_metadata(meta: Any, model: str) -> UsageInfo | None:
    """Map Gemini ``usage_metadata`` onto :class:`UsageInfo` (#194).

    Gemini's ``prompt_token_count`` already includes cached-content tokens, so
    they are split out into ``cache_read_tokens`` and ``prompt_tokens`` keeps
    only the uncached part, the same split the Anthropic adapter reports.
    Thinking tokens (``thoughts_token_count``) are billed as output, so they
    count towards ``completion_tokens``; tool-result tokens
    (``tool_use_prompt_token_count``) are billed as input.
    """
    if not meta:
        return None
    prompt_total = getattr(meta, "prompt_token_count", None) or 0
    cached = getattr(meta, "cached_content_token_count", None) or 0
    tool_use = getattr(meta, "tool_use_prompt_token_count", None) or 0
    candidates = getattr(meta, "candidates_token_count", None) or 0
    thoughts = getattr(meta, "thoughts_token_count", None) or 0
    prompt_tokens = max(prompt_total - cached, 0) + tool_use
    completion_tokens = candidates + thoughts
    return UsageInfo(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cache_read_tokens=cached,
        total_tokens=prompt_tokens + completion_tokens + cached,
        model=model,
    )


def _genai_api_error_class() -> type | None:
    """Return ``google.genai.errors.APIError``, or ``None`` when unavailable."""
    try:
        from google.genai import errors as genai_errors
    except Exception:  # ImportError, or a stubbed module in tests
        return None
    cls = getattr(genai_errors, "APIError", None)
    return cls if isinstance(cls, type) else None


# Leading HTTP status in a google-genai error message: "503 UNAVAILABLE. {...}".
_LEADING_STATUS_RE = re.compile(r"^\s*([45]\d\d)\b")


def _classify_google_exc(exc: Exception, model: str) -> LLMAPIError:
    """Classify a Google SDK exception into a typed LLMAPIError.

    Tries typed ``google.api_core.exceptions`` first (Option A); falls back to
    substring heuristics (Option B) for unknown exception types or when the
    ``google-api-core`` package is unavailable.
    """
    # google-genai's own errors (ClientError / ServerError) carry the HTTP
    # status in ``.code``.  This is what ``client.aio.models`` raises (#193).
    genai_api_error = _genai_api_error_class()
    if genai_api_error is not None and isinstance(exc, genai_api_error):
        code = getattr(exc, "code", None)
        if isinstance(code, int):
            return _error_for_status(code, model, exc)

    # Option A — typed classification via google.api_core.exceptions.  Every
    # GoogleAPICallError subclass carries its HTTP status as ``.code``
    # (ResourceExhausted and TooManyRequests 429, GatewayTimeout 504, ...).
    if _gax_exc is not None:
        deadline = getattr(_gax_exc, "DeadlineExceeded", None)
        if deadline is not None and isinstance(exc, deadline):
            return LLMAPIError(
                f"Google deadline exceeded for model '{model}': {exc}",
                retryable=True,
                status_code=408,
            )
        call_error = getattr(_gax_exc, "GoogleAPICallError", None)
        if call_error is not None and isinstance(exc, call_error):
            code = getattr(exc, "code", None)
            if isinstance(code, int):
                return _error_for_status(int(code), model, exc)

    # Option B — substring heuristics (fallback for unknown types)
    exc_str = str(exc)
    if "429" in exc_str or _RATE_LIMIT_RE.search(exc_str):
        return LLMAPIError(
            f"Google rate limit for model '{model}': {exc}",
            is_rate_limit=True,
            status_code=429,
        )
    exc_str_lower = exc_str.lower()
    for code, marker in [
        (500, "internal server error"),
        (502, "bad gateway"),
        (503, "service unavailable"),
        (504, "gateway timeout"),
    ]:
        if marker in exc_str_lower:
            return LLMAPIError(
                f"Google server error for model '{model}': {exc}",
                status_code=code,
            )
    if "deadline exceeded" in exc_str_lower or "timeout" in exc_str_lower:
        return LLMAPIError(
            f"Google timeout for model '{model}': {exc}",
            retryable=True,
            status_code=408,
        )
    leading = _LEADING_STATUS_RE.match(exc_str)
    if leading:
        return _error_for_status(int(leading.group(1)), model, exc)
    return LLMAPIError(f"Google API error for model '{model}': {exc}")


def _error_for_status(code: int, model: str, exc: Exception) -> LLMAPIError:
    """Build an ``LLMAPIError`` from an HTTP status code.

    429 is a rate limit, 408 and 5xx are retryable server-side failures, and
    any other 4xx is a request problem that retrying will not fix.  The
    retry decision itself is :attr:`LLMAPIError.retryable`.
    """
    if code == 429:
        return LLMAPIError(
            f"Google rate limit for model '{model}': {exc}",
            is_rate_limit=True,
            status_code=429,
        )
    if code >= 500:
        return LLMAPIError(
            f"Google server error for model '{model}': {exc}",
            status_code=code,
        )
    if code == 408:
        return LLMAPIError(
            f"Google timeout for model '{model}': {exc}",
            status_code=408,
        )
    return LLMAPIError(f"Google API error for model '{model}': {exc}", status_code=code)


def _translate_tools(tools: list[dict[str, Any]], types: Any) -> list[Any]:
    """Translate generic Accrue tool dicts to Gemini Tool objects."""
    gemini_tools: list[Any] = []
    for tool in tools:
        if tool.get("type") == "web_search":
            gs_kwargs: dict[str, Any] = {}
            # Google supports exclude_domains (mapped from blocked_domains)
            if "blocked_domains" in tool:
                gs_kwargs["exclude_domains"] = tool["blocked_domains"]
            # Google does not support allowed_domains
            if "allowed_domains" in tool:
                logger.warning(
                    "GoogleClient: allowed_domains is not supported by Google Search. "
                    "The parameter will be ignored."
                )
            # Google Search has no approximate-location or search-count option
            if "user_location" in tool:
                logger.warning(
                    "GoogleClient: user_location is not supported by Google Search. "
                    "The parameter will be ignored."
                )
            if "max_searches" in tool:
                logger.warning(
                    "GoogleClient: max_searches is not supported by Google Search. "
                    "The parameter will be ignored."
                )
            # Merge provider-specific kwargs (pass-through)
            if "provider_kwargs" in tool:
                gs_kwargs.update(tool["provider_kwargs"])
            gemini_tools.append(types.Tool(google_search=types.GoogleSearch(**gs_kwargs)))
    return gemini_tools


# Model families that accept include_server_side_tool_invocations.
_REPORTS_SEARCHES_RE = re.compile(r"^(models/)?gemini-[34](?![0-9a-z])")


def _can_report_searches(
    client: Any, model: str, provider_kwargs: dict[str, Any] | None, types: Any
) -> bool:
    """True when the request may ask Gemini to return its server-side tool calls.

    Left out wherever it could make a working request fail: Vertex AI, older
    models and SDKs, gateways, and requests whose tools the caller replaced.
    """
    if not _REPORTS_SEARCHES_RE.match(model) or re.search("image|tts", model):
        return False
    if getattr(client, "vertexai", False) is True:
        return False
    replaced = {"tools", "tool_config", "toolConfig", "http_options", "httpOptions"}
    if replaced & set(provider_kwargs or {}):
        return False
    # A gateway (GOOGLE_GEMINI_BASE_URL, say) may reject fields it doesn't know.
    http_options = getattr(getattr(client, "_api_client", None), "_http_options", None)
    base_url = getattr(http_options, "base_url", None)
    if isinstance(base_url, str):
        if urlsplit(base_url).hostname != "generativelanguage.googleapis.com":
            return False
    fields = getattr(getattr(types, "ToolConfig", None), "model_fields", None)
    return isinstance(fields, dict) and "include_server_side_tool_invocations" in fields


def _search_ran(response: Any) -> bool:
    """True when the response shows that Google Search ran.

    Either a server-side search call in the content, or grounding metadata
    with queries or chunks.
    """
    candidates = getattr(response, "candidates", None)
    if not isinstance(candidates, list) or not candidates:
        return False
    parts = getattr(getattr(candidates[0], "content", None), "parts", None)
    for part in parts if isinstance(parts, list) else []:
        call = getattr(part, "tool_call", None) or getattr(part, "tool_response", None)
        if "GOOGLE_SEARCH" in str(getattr(call, "tool_type", "")):
            return True
    metadata = getattr(candidates[0], "grounding_metadata", None)
    for name in ("web_search_queries", "grounding_chunks"):
        found = getattr(metadata, name, None)
        if isinstance(found, list) and found:
            return True
    return False


def _drop_tool_parts(response: Any) -> None:
    """Remove server-side tool parts, so ``response.text`` doesn't warn about them."""
    for candidate in getattr(response, "candidates", None) or []:
        parts = getattr(getattr(candidate, "content", None), "parts", None)
        if isinstance(parts, list):
            parts[:] = [p for p in parts if not (p.tool_call or p.tool_response)]


def _extract_citations(response: Any) -> list[Citation]:
    """Extract citations from Gemini grounding metadata."""
    citations: list[Citation] = []
    seen_urls: set[str] = set()

    candidates = getattr(response, "candidates", None)
    if not candidates:
        return citations

    metadata = getattr(candidates[0], "grounding_metadata", None)
    if not metadata:
        return citations

    chunks = getattr(metadata, "grounding_chunks", None)
    if not chunks:
        return citations

    for chunk in chunks:
        web = getattr(chunk, "web", None)
        if not web:
            continue
        url = getattr(web, "uri", "") or ""
        if url and url not in seen_urls:
            seen_urls.add(url)
            citations.append(
                Citation(
                    url=url,
                    title=getattr(web, "title", "") or "",
                )
            )
    return citations
