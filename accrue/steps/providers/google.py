"""Google Gemini provider adapter — optional extra: pip install 'accrue[google]'."""

from __future__ import annotations

import logging
import os
import re
from typing import Any

from ...schemas.base import UsageInfo
from ...schemas.grounding import Citation
from .base import LLMAPIError, LLMResponse, reject_document_blocks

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

    Supports the ``google_search`` grounding tool.  With grounding, strict
    structured outputs (``response_json_schema``) are sent only to Gemini 3
    and later, the models Google documents as supporting the combination;
    Gemini 2.x falls back to JSON mode.
    """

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
        reject_document_blocks(messages, "GoogleClient")
        client = self._get_client()

        # Convert messages to Gemini format
        system_instruction = ""
        contents = []
        for msg in messages:
            if msg["role"] == "system":
                system_instruction = msg["content"]
            elif msg["role"] == "user":
                contents.append({"role": "user", "parts": [{"text": msg["content"]}]})
            elif msg["role"] == "assistant":
                contents.append({"role": "model", "parts": [{"text": msg["content"]}]})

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
                    # With google_search only Gemini 3+ accepts a schema.
                    if not gemini_tools or _supports_schema_with_search(model):
                        inner = response_format.get("json_schema", {})
                        schema = inner.get("schema", {})
                        config["response_mime_type"] = "application/json"
                        if schema:
                            config["response_json_schema"] = schema
                    else:
                        config["response_mime_type"] = "application/json"
                elif fmt_type == "json_object":
                    config["response_mime_type"] = "application/json"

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

        content = response.text or ""

        # Extract citations from grounding metadata
        citations = _extract_citations(response) if gemini_tools else []

        usage = _usage_from_metadata(response.usage_metadata, model)

        return LLMResponse(content=content, usage=usage, citations=citations)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


# Gemini major version, e.g. 3 for "gemini-3.1-flash-lite" or "models/gemini-3-pro".
_GEMINI_MAJOR_RE = re.compile(r"(?:^|/)gemini-(\d+)")


def _supports_schema_with_search(model: str) -> bool:
    """True when *model* accepts ``response_json_schema`` alongside ``google_search``.

    Google documents structured outputs with built-in tools for the Gemini 3
    and Gemini 4 series only.  Unknown names (no version) are treated as not
    supporting it, so they keep the JSON-mode fallback.
    """
    match = _GEMINI_MAJOR_RE.search(model.lower())
    return match is not None and int(match.group(1)) >= 3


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
