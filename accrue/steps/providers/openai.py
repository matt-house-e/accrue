"""OpenAI provider adapter — default, covers all OpenAI-compatible APIs.

Uses the Responses API (``client.responses.create``).  For OpenAI-compatible
third-party providers that only expose the Chat Completions endpoint (Ollama,
Groq, etc.), the adapter falls back to ``client.chat.completions.create``
when a ``base_url`` is configured.

Batch API support: native OpenAI (no ``base_url``) supports the Batch API
for 50% cost savings.  The adapter implements ``submit_batch()``,
``poll_batch()``, and ``cancel_batch()`` using JSONL file upload with the
``/v1/chat/completions`` endpoint.
"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import logging
import os
import re
import time
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

from ...core.exceptions import StepError
from ...schemas.base import UsageInfo
from ...schemas.grounding import Citation
from ..billing import usage_on_error
from .base import (
    BatchRequest,
    BatchResult,
    LLMAPIError,
    LLMResponse,
    is_json,
    replaces_tools,
)
from .documents import PDF, check_documents, document_bytes, pdf_problem

logger = logging.getLogger(__name__)


class OpenAIClient:
    """Adapter for OpenAI and OpenAI-compatible providers.

    Native OpenAI (no ``base_url``) uses the Responses API which supports
    web search tools, structured output via ``text.format``, and inline
    citations.

    Third-party providers with a ``base_url`` (Ollama, Groq, DeepSeek,
    Together, Fireworks, vLLM, Mistral, LM Studio) use the Chat Completions
    API for maximum compatibility.

    Size limits (bytes) — accrue checks these before sending, see
    :mod:`accrue.steps.providers.limits`.

    Attributes:
        max_request_bytes: 50 MB, OpenAI's combined limit for a request's
            files.  Its docs don't say whether base64 counts, so accrue assumes
            it does.
        max_batch_bytes: Batch API input file cap (200 MB).
    """

    max_request_bytes: int | None = 50_000_000
    max_batch_bytes: int | None = 200_000_000

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        http_client: Any | None = None,
    ):
        self._api_key = api_key
        self._base_url = base_url
        self._http_client = http_client
        self._client: Any = None
        # Once per client instance, like the Anthropic adapter (#109, #195).
        self._warned_temperature_dropped: bool = False

    def _apply_temperature(self, kwargs: dict[str, Any], model: str, temperature: float) -> None:
        """Set ``temperature`` on *kwargs* unless *model* rejects it (#195).

        OpenAI reasoning models answer an explicit ``temperature`` with a 400
        ("Unsupported parameter").  For those models the value is dropped and
        a warning logged once.  ``provider_kwargs={"temperature": ...}`` is
        merged afterwards, so it still forces the parameter through, e.g. for
        a GPT-5.1+ model run with ``reasoning={"effort": "none"}``.
        """
        if _supports_temperature(model):
            kwargs["temperature"] = temperature
            return
        if temperature == _IMPLICIT_TEMPERATURE or self._warned_temperature_dropped:
            return
        logger.warning(
            "Model '%s' does not accept an explicit temperature; the requested "
            "temperature=%s was not sent. Pass provider_kwargs={'temperature': ...} "
            "to force it (e.g. a GPT-5.1+ model with reasoning effort 'none').",
            model,
            temperature,
        )
        self._warned_temperature_dropped = True

    def _get_client(self) -> Any:
        if self._client is None:
            from openai import AsyncOpenAI

            key = self._api_key or os.environ.get("OPENAI_API_KEY")
            kwargs: dict[str, Any] = {"api_key": key}
            if self._base_url:
                kwargs["base_url"] = self._base_url
            if self._http_client is not None:
                kwargs["http_client"] = self._http_client
            # max_retries=0: disable SDK-level retry so LLMStep's retry loop
            # is the single source of truth and retries are not double-stacked.
            kwargs["max_retries"] = 0
            self._client = AsyncOpenAI(**kwargs)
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
        check_documents(self, messages, model)
        if self._base_url:
            return await self._complete_chat(
                messages,
                model,
                temperature,
                max_tokens,
                response_format,
                provider_kwargs=provider_kwargs,
            )
        return await self._complete_responses(
            messages,
            model,
            temperature,
            max_tokens,
            response_format,
            tools,
            provider_kwargs=provider_kwargs,
        )

    def _document_problem(self, messages: list[dict[str, Any]], model: str) -> str | None:
        """Why this client cannot send *messages*' documents to *model*, or ``None``."""
        gateway = self._base_url or _env_gateway()
        if gateway:
            return (
                f"attachments are not supported through base_url '{gateway}', "
                f"because OpenAI-compatible gateways differ in how they handle files. "
                f"Use native OpenAI, or a claude-* or gemini-* model"
            )
        if _TEXT_ONLY_MODEL.match(model.lower()):
            return (
                "it takes text input only, and OpenAI needs a model that accepts images "
                "to read a PDF"
            )
        return pdf_problem(messages, "OpenAI")

    # -- Responses API (native OpenAI) ------------------------------------

    async def _complete_responses(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        provider_kwargs: dict[str, Any] | None = None,
    ) -> LLMResponse:
        from openai import APIError, APITimeoutError, RateLimitError

        client = self._get_client()

        # Separate system/instructions from conversation input
        instructions: str | None = None
        input_items: list[dict[str, Any]] = []
        for msg in messages:
            if msg["role"] == "system":
                instructions = msg["content"]
            else:
                input_items.append(
                    {"role": msg["role"], "content": _responses_content(msg["content"])}
                )

        kwargs: dict[str, Any] = dict(
            model=model,
            input=input_items,
            max_output_tokens=max_tokens,
        )
        self._apply_temperature(kwargs, model, temperature)
        if instructions:
            kwargs["instructions"] = instructions

        # Structured outputs: response_format → text.format
        if response_format:
            kwargs["text"] = {"format": _translate_response_format(response_format)}

        # Tools (e.g. web_search)
        if tools:
            kwargs["tools"] = _translate_tools(tools)
            # The URLs each search consulted: the sources fallback when the
            # answer carries no url_citation annotations (strict JSON output
            # often has none).  web_search_preview does not offer it.
            if any(t.get("type") == "web_search" for t in kwargs["tools"]):
                kwargs["include"] = ["web_search_call.action.sources"]

        # Merge provider-specific kwargs (escape hatch for new features).  ``text``
        # is merged key by key, so a verbosity keeps accrue's output format.
        if provider_kwargs:
            extra = _to_responses_kwargs(provider_kwargs)
            if isinstance(extra.get("text"), Mapping):
                extra["text"] = {**kwargs.get("text", {}), **extra["text"]}
            kwargs.update(extra)

        try:
            response = await client.responses.create(**kwargs)
        except RateLimitError as exc:
            raise LLMAPIError(
                f"OpenAI rate limit for model '{model}': {exc}",
                status_code=429,
                retry_after=_retry_after(exc),
                is_rate_limit=True,
            ) from exc
        except APITimeoutError as exc:
            raise LLMAPIError(
                f"OpenAI timeout for model '{model}': {exc}",
                status_code=408,
            ) from exc
        except APIError as exc:
            exc_status = getattr(exc, "status_code", None)
            # Promote generic 429 to is_rate_limit (covers third-party OpenAI-compatible servers)
            raise LLMAPIError(
                f"OpenAI API error for model '{model}': {exc}",
                status_code=exc_status,
                is_rate_limit=(exc_status == 429),
            ) from exc

        with usage_on_error(lambda: _responses_usage(response, model)):
            # Extract content
            content = response.output_text or ""
            if getattr(response, "status", None) == "incomplete":
                details = getattr(response, "incomplete_details", None)
                logger.warning(
                    "OpenAI response for model '%s' is incomplete (%s); raise max_tokens "
                    "if it was cut off.",
                    model,
                    getattr(details, "reason", None) or "no reason given",
                )

            # Output cut off at max_output_tokens with a structured response.
            # Reasoning models (gpt-5.x and later, including the gpt-6-luna
            # default) spend part of the budget on reasoning, so a low max_tokens
            # can leave no room for the JSON.  LLMStep's parse retry would resend
            # the identical request only to be cut off again, so fail the row
            # once with the fix in the message.  Free text (a web_search() step)
            # keeps what came back, with the warning above.
            if response_format and _truncated_at_max_tokens(response) and not is_json(content):
                raise LLMAPIError(
                    f"OpenAI response for model '{model}' was truncated at "
                    f"max_tokens={max_tokens}; the JSON is incomplete. Raise the "
                    f"step's max_tokens, or lower reasoning effort with "
                    f"provider_kwargs={{'reasoning': {{'effort': 'low'}}}}.",
                    retryable=False,
                )

            # Extract citations from url_citation annotations, else the URLs the
            # searches consulted
            citations = _extract_citations(response) or _extract_search_sources(response)

            result = LLMResponse(
                content=content, usage=_responses_usage(response, model), citations=citations
            )
            if tools and not replaces_tools(provider_kwargs):
                result._searched = True if citations else _search_ran(response)
                # A gateway's Responses API may search without reporting the call.
                if not result._searched and _env_gateway():
                    result._searched = None
            return result

    # -- Chat Completions API (base_url providers) ------------------------

    async def _complete_chat(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
        provider_kwargs: dict[str, Any] | None = None,
    ) -> LLMResponse:
        from openai import APIError, APITimeoutError, RateLimitError

        client = self._get_client()
        kwargs: dict[str, Any] = dict(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
        )
        self._apply_temperature(kwargs, model, temperature)
        if response_format:
            kwargs["response_format"] = response_format

        # Merge provider-specific kwargs (escape hatch for new features)
        if provider_kwargs:
            kwargs.update(provider_kwargs)

        try:
            response = await client.chat.completions.create(**kwargs)
        except RateLimitError as exc:
            raise LLMAPIError(
                f"OpenAI rate limit for model '{model}': {exc}",
                status_code=429,
                retry_after=_retry_after(exc),
                is_rate_limit=True,
            ) from exc
        except APITimeoutError as exc:
            raise LLMAPIError(
                f"OpenAI timeout for model '{model}': {exc}",
                status_code=408,
            ) from exc
        except APIError as exc:
            exc_status = getattr(exc, "status_code", None)
            # Promote generic 429 to is_rate_limit (covers third-party OpenAI-compatible servers)
            raise LLMAPIError(
                f"OpenAI API error for model '{model}': {exc}",
                status_code=exc_status,
                is_rate_limit=(exc_status == 429),
            ) from exc

        with usage_on_error(lambda: _chat_usage(response, model)):
            content = response.choices[0].message.content or ""
            return LLMResponse(content=content, usage=_chat_usage(response, model))

    # -- Batch API ---------------------------------------------------------

    @property
    def supports_batch(self) -> bool:
        """True only for native OpenAI.

        The Batch API (file upload + ``/v1/batches``) is not part of the
        OpenAI-compatible surface third-party gateways implement, so a
        configured ``base_url`` means no batch path.  Read by
        :func:`~accrue.steps.providers.base.is_batch_capable`.
        """
        return self._base_url is None

    def _require_native_batch(self) -> None:
        """Raise unless this client talks to native OpenAI.

        Raises:
            StepError: When a ``base_url`` is configured.
        """
        if self._base_url:
            raise StepError(
                f"The OpenAI Batch API is not available through base_url "
                f"'{self._base_url}'. OpenAI-compatible gateways (OpenRouter, Groq, "
                f"Together, vLLM, Ollama) implement chat completions but not the "
                f"batch endpoints. Set batch=False on this step to run in realtime.",
                step_name="batch",
            )

    async def submit_batch(
        self,
        requests: list[BatchRequest],
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Submit a batch of requests via the OpenAI Batch API.

        Builds a JSONL file with one request per line, uploads it, and
        creates a batch job.  Uses the ``/v1/chat/completions`` endpoint
        (the Batch API does not support Responses API format).

        Args:
            requests: Batch requests to submit.
            metadata: Optional key-value metadata attached to the batch.

        Returns:
            The OpenAI batch job ID.

        Raises:
            StepError: When a ``base_url`` is configured (no batch endpoint).
        """
        from openai import APIError

        self._require_native_batch()
        client = self._get_client()

        # Validate custom_id uniqueness before touching the network
        seen: set[str] = set()
        for req in requests:
            if not req.custom_id:
                raise ValueError("BatchRequest.custom_id must be non-empty")
            if req.custom_id in seen:
                raise ValueError(f"Duplicate custom_id in batch: {req.custom_id!r}")
            seen.add(req.custom_id)
            check_documents(self, req.messages, req.model)

        # Build JSONL content
        jsonl_lines: list[str] = []
        for req in requests:
            body: dict[str, Any] = {
                "model": req.model,
                "messages": [
                    {**msg, "content": _chat_content(msg["content"])} for msg in req.messages
                ],
            }
            # Chat Completions reasoning models reject ``max_tokens`` and take
            # ``max_completion_tokens`` instead (#195).
            if _supports_temperature(req.model):
                body["max_tokens"] = req.max_tokens
            else:
                body["max_completion_tokens"] = req.max_tokens
            self._apply_temperature(body, req.model, req.temperature)
            if req.response_format:
                body["response_format"] = req.response_format
            # Forward provider_kwargs into batch request body
            if req.provider_kwargs:
                extra = _to_chat_kwargs(req.provider_kwargs, req.model)
                if "max_tokens" in extra or "max_completion_tokens" in extra:
                    # The API rejects a request with both spellings of the limit.
                    body.pop("max_tokens", None)
                    body.pop("max_completion_tokens", None)
                body.update(extra)
            line = {
                "custom_id": req.custom_id,
                "method": "POST",
                "url": "/v1/chat/completions",
                "body": body,
            }
            jsonl_lines.append(json.dumps(line, separators=(",", ":")))

        jsonl_bytes = ("\n".join(jsonl_lines) + "\n").encode("utf-8")

        try:
            # Upload JSONL file
            uploaded = await client.files.create(
                file=("batch_input.jsonl", io.BytesIO(jsonl_bytes)),
                purpose="batch",
            )

            # Create batch job
            batch_kwargs: dict[str, Any] = {
                "input_file_id": uploaded.id,
                "endpoint": "/v1/chat/completions",
                "completion_window": "24h",
            }
            if metadata:
                batch_kwargs["metadata"] = metadata

            batch = await client.batches.create(**batch_kwargs)
            logger.info("OpenAI batch submitted: %s (%d requests)", batch.id, len(requests))
            return batch.id

        except APIError as exc:
            raise LLMAPIError(
                f"OpenAI batch submission failed: {exc}",
                status_code=getattr(exc, "status_code", None),
            ) from exc

    async def poll_batch(
        self,
        batch_id: str,
        poll_interval: float = 60.0,
        timeout: float = 86400.0,
    ) -> BatchResult:
        """Poll an OpenAI batch job until completion or timeout.

        Args:
            batch_id: Batch job ID from ``submit_batch()``.
            poll_interval: Seconds between status checks.
            timeout: Maximum seconds to wait.

        Returns:
            Aggregated batch result.

        Raises:
            StepError: On failure, expiration, timeout, or when a ``base_url``
                is configured (no batch endpoint).
        """
        from openai import APIError

        self._require_native_batch()
        client = self._get_client()
        start = time.monotonic()

        try:
            while True:
                try:
                    batch = await client.batches.retrieve(batch_id)
                except APIError as exc:
                    raise StepError(
                        f"OpenAI batch status check failed for {batch_id}: {exc}",
                        step_name="batch",
                    ) from exc

                status = batch.status
                elapsed = time.monotonic() - start

                if status == "completed":
                    logger.info("OpenAI batch %s completed (%.0fs elapsed)", batch_id, elapsed)
                    return await self._download_batch_results(batch, batch_id)

                if status in ("failed", "expired", "cancelled"):
                    error_info = ""
                    if hasattr(batch, "errors") and batch.errors:
                        error_data = getattr(batch.errors, "data", [])
                        if error_data:
                            msgs = [getattr(e, "message", str(e)) for e in error_data[:3]]
                            error_info = f" Errors: {msgs}"
                    raise StepError(
                        f"OpenAI batch {batch_id} {status} after {elapsed:.0f}s.{error_info} "
                        f"Check the OpenAI dashboard for details.",
                        step_name="batch",
                    )

                if elapsed > timeout:
                    raise StepError(
                        f"OpenAI batch {batch_id} timed out after {elapsed:.0f}s "
                        f"(status={status}). The batch may still be processing — "
                        f"check the OpenAI dashboard with batch ID {batch_id}.",
                        step_name="batch",
                    )

                logger.info(
                    "OpenAI batch %s status=%s (%.0fs elapsed), next check in %.0fs",
                    batch_id,
                    status,
                    elapsed,
                    poll_interval,
                )
                await asyncio.sleep(poll_interval)
        except (asyncio.CancelledError, KeyboardInterrupt):
            # User cancelled — best-effort cancel the upstream batch to avoid
            # orphaning a billable job.
            try:
                await self.cancel_batch(batch_id)
            except Exception:
                pass  # cancel_batch is best-effort; don't mask the original interruption
            raise

    async def cancel_batch(self, batch_id: str) -> None:
        """Best-effort cancel an OpenAI batch job.

        Args:
            batch_id: Batch job ID to cancel.
        """
        try:
            client = self._get_client()
            await client.batches.cancel(batch_id)
            logger.info("OpenAI batch %s cancel requested", batch_id)
        except Exception:
            logger.warning("Failed to cancel OpenAI batch %s", batch_id, exc_info=True)

    async def _download_batch_results(self, batch: Any, batch_id: str) -> BatchResult:
        """Download and parse the output file from a completed batch."""
        client = self._get_client()
        responses: dict[str, LLMResponse] = {}
        failed_ids: list[str] = []
        errors: dict[str, str] = {}

        if not batch.output_file_id:
            return BatchResult(
                responses=responses,
                failed_ids=failed_ids,
                batch_id=batch_id,
                errors=errors,
            )

        file_content = await client.files.content(batch.output_file_id)
        raw_text = file_content.text if hasattr(file_content, "text") else str(file_content)

        for line in raw_text.strip().split("\n"):
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue

            custom_id = entry.get("custom_id", "")
            resp_body = entry.get("response", {})
            status_code = resp_body.get("status_code", 0)

            if status_code == 200:
                body = resp_body.get("body", {})
                choices = body.get("choices", [])
                content = ""
                if choices:
                    content = choices[0].get("message", {}).get("content", "")

                usage_data = body.get("usage") or {}
                usage = _usage(
                    input_tokens=usage_data.get("prompt_tokens", 0),
                    output_tokens=usage_data.get("completion_tokens", 0),
                    total_tokens=usage_data.get("total_tokens", 0),
                    input_details=usage_data.get("prompt_tokens_details"),
                    model=body.get("model", ""),
                )
                responses[custom_id] = LLMResponse(content=content, usage=usage)
            else:
                failed_ids.append(custom_id)
                error_body = resp_body.get("body", {})
                error_msg = error_body.get("error", {}).get("message", f"status {status_code}")
                errors[custom_id] = error_msg

        # Also check error file for additional failures
        if batch.error_file_id:
            try:
                err_content = await client.files.content(batch.error_file_id)
                err_text = err_content.text if hasattr(err_content, "text") else str(err_content)
                for line in err_text.strip().split("\n"):
                    if not line.strip():
                        continue
                    entry = json.loads(line)
                    cid = entry.get("custom_id", "")
                    if cid and cid not in errors:
                        failed_ids.append(cid)
                        errors[cid] = entry.get("error", {}).get("message", "unknown error")
            except Exception:
                logger.warning("Failed to read batch error file for %s", batch_id)

        return BatchResult(
            responses=responses,
            failed_ids=failed_ids,
            batch_id=batch_id,
            errors=errors,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# OpenAI reasoning models reject an explicit ``temperature`` with a 400
# ("Unsupported parameter: 'temperature' is not supported with this model"):
# the o-series (o1, o3, o4-mini, ...) and the GPT-5 family onwards.  The
# retired ``-chat`` variants (gpt-5-chat-latest) accepted it; their successor,
# the bare ``chat-latest`` alias, does not (checked against the API, 2026-11-28).
# Matched after any vendor prefix ("openai/o3" on a gateway).  Issue #195.
_NO_EXPLICIT_TEMPERATURE = re.compile(r"^(?:o\d|gpt-(?:[5-9]|\d{2,}))")

# The value these models use when ``temperature`` is omitted.  Dropping a
# request for this exact value changes nothing, so it is not worth warning about.
_IMPLICIT_TEMPERATURE = 1.0


def _supports_temperature(model: str) -> bool:
    """Whether *model* accepts an explicit ``temperature`` parameter.

    Args:
        model: OpenAI model identifier, optionally vendor-prefixed.

    Returns:
        ``False`` for OpenAI reasoning models (o-series, GPT-5 and later,
        except ``-chat`` variants) and ``chat-latest``, ``True`` otherwise.
    """
    name = model.lower().rsplit("/", 1)[-1]
    if name == "chat-latest":
        return False
    if "-chat" in name:
        return True
    return _NO_EXPLICIT_TEMPERATURE.match(name) is None


# OpenAI models that take text input only, so cannot read a PDF's pages.  The
# API decides for any model not listed here.
_TEXT_ONLY_MODEL = re.compile(
    r"^(?:ft:)?(?:gpt-3\.5|gpt-4(?:-32k|-\d{4}|:|$)|o1-mini|o1-preview|o3-mini|gpt-oss)"
)


def _env_gateway() -> str | None:
    """``OPENAI_BASE_URL``, which the SDK reads itself, unless it is OpenAI's own host."""
    url = os.environ.get("OPENAI_BASE_URL", "").strip()
    host = urlsplit(url).hostname or ""
    return url if url and host != "openai.com" and not host.endswith(".openai.com") else None


def _pdf_parts(content: list[Any]) -> list[tuple[Any, dict[str, str] | None]]:
    """Pair each block with its ``filename``/``file_data``, or ``None`` if not a document."""
    parts: list[tuple[Any, dict[str, str] | None]] = []
    count = 0
    for block in content:
        if not (isinstance(block, dict) and block.get("type") == "document"):
            parts.append((block, None))
            continue
        count += 1
        # Sent with every file, with the extension of its type.
        name = block.get("title") or f"document-{count}"
        if not name.lower().endswith(".pdf"):
            name += ".pdf"
        data = base64.standard_b64encode(document_bytes(block)).decode("ascii")
        parts.append((block, {"filename": name, "file_data": f"data:{PDF};base64,{data}"}))
    return parts


def _responses_content(content: Any) -> Any:
    """Convert accrue's message content to Responses API input.

    A string passes through.  Document blocks become ``input_file``, text
    blocks ``input_text``, and any other block passes through.
    """
    if not isinstance(content, list):
        return content
    out: list[Any] = []
    for block, pdf in _pdf_parts(content):
        if pdf is not None:
            out.append({"type": "input_file", **pdf})
        elif isinstance(block, dict) and block.get("type") == "text":
            out.append({"type": "input_text", "text": block.get("text", "")})
        else:
            out.append(block)
    return out


def _chat_content(content: Any) -> Any:
    """Convert accrue's message content to Chat Completions parts (batch requests)."""
    if not isinstance(content, list):
        return content
    return [
        {"type": "file", "file": pdf} if pdf is not None else block
        for block, pdf in _pdf_parts(content)
    ]


def _truncated_at_max_tokens(response: Any) -> bool:
    """Whether a Responses API *response* stopped at ``max_output_tokens``."""
    if getattr(response, "status", None) != "incomplete":
        return False
    details = getattr(response, "incomplete_details", None)
    return getattr(details, "reason", None) == "max_output_tokens"


def _retry_after(exc: Any) -> float | None:
    """Seconds from a ``retry-after`` header on *exc*'s response, if parseable."""
    response = getattr(exc, "response", None)
    if response is None:
        return None
    header = response.headers.get("retry-after")
    if not header:
        return None
    try:
        return float(header)
    except (ValueError, TypeError):
        return None


def _detail(details: Any, name: str) -> int:
    """An int field from an OpenAI token-details object or dict, else 0."""
    if details is None:
        return 0
    value = details.get(name) if isinstance(details, dict) else getattr(details, name, None)
    return value if isinstance(value, int) else 0


def _responses_usage(response: Any, model: str) -> UsageInfo | None:
    """Token usage of a Responses API *response*, or ``None`` if it has none."""
    u = response.usage
    if not u:
        return None
    return _usage(
        input_tokens=u.input_tokens,
        output_tokens=u.output_tokens,
        total_tokens=u.total_tokens,
        input_details=getattr(u, "input_tokens_details", None),
        model=model,
    )


def _chat_usage(response: Any, model: str) -> UsageInfo | None:
    """Token usage of a Chat Completions *response*, or ``None`` if it has none."""
    u = response.usage
    if not u:
        return None
    return _usage(
        input_tokens=u.prompt_tokens,
        output_tokens=u.completion_tokens,
        total_tokens=u.total_tokens,
        input_details=getattr(u, "prompt_tokens_details", None),
        model=model,
    )


def _usage(
    *,
    input_tokens: int | None,
    output_tokens: int | None,
    total_tokens: int | None,
    input_details: Any,
    model: str,
) -> UsageInfo:
    """Build :class:`UsageInfo` from OpenAI token counts (#194).

    OpenAI's input count includes the tokens read from the prompt cache
    (``cached_tokens``) and, on SDKs that report it, the tokens written to it
    (``cache_write_tokens``).  Both are split out into ``cache_read_tokens``
    and ``cache_write_tokens``, so ``prompt_tokens`` is the uncached part: the
    same split the Anthropic adapter reports.  ``total_tokens`` is unchanged.
    """
    input_tokens = input_tokens or 0
    output_tokens = output_tokens or 0
    cache_read = min(_detail(input_details, "cached_tokens"), input_tokens)
    cache_write = min(_detail(input_details, "cache_write_tokens"), input_tokens - cache_read)
    return UsageInfo(
        prompt_tokens=input_tokens - cache_read - cache_write,
        completion_tokens=output_tokens,
        cache_read_tokens=cache_read,
        cache_write_tokens=cache_write,
        total_tokens=total_tokens or (input_tokens + output_tokens),
        model=model,
    )


# Realtime uses the Responses API and batch uses Chat Completions, and a batch row can
# fall back to realtime.  Settings the two spell differently are converted to the
# endpoint's own spelling, so either works on both.  Anything else passes through.
#: Chat Completions name -> where the Responses API nests it.
_NESTED_IN_RESPONSES = {
    "reasoning_effort": ("reasoning", "effort"),
    "verbosity": ("text", "verbosity"),
    "response_format": ("text", "format"),
}


def _put(target: dict[str, Any], key: str, value: Any, spelled: str, other: str) -> None:
    """Set ``target[key]``, raising if it already holds a different value."""
    if key in target and target[key] != value:
        raise LLMAPIError(
            f"provider_kwargs sets '{spelled}' and '{other}' to different values. They are "
            f"two spellings of one OpenAI setting (Chat Completions, used for batch, and "
            f"Responses, used for realtime). accrue accepts either, so keep one.",
            retryable=False,
        )
    target[key] = value


def _rename(extra: dict[str, Any], own: str, *others: str) -> None:
    """Move any of *others* found in *extra* to *own*."""
    for name in others:
        if name in extra:
            _put(extra, own, extra.pop(name), name, own)


def _format_to_responses(value: Any) -> Any:
    """A Chat Completions ``response_format`` as ``text.format``, keeping every key."""
    if isinstance(value, Mapping) and isinstance(value.get("json_schema"), Mapping):
        rest = {k: v for k, v in value.items() if k != "json_schema"}
        return {**value["json_schema"], **rest}
    return value


def _format_to_chat(value: Any) -> Any:
    """A Responses ``text.format`` as ``response_format``, keeping every key."""
    if (
        isinstance(value, Mapping)
        and value.get("type") == "json_schema"
        and "json_schema" not in value
    ):
        inner = {k: v for k, v in value.items() if k != "type"}
        return {"type": "json_schema", "json_schema": inner}
    return value


def _to_responses_kwargs(provider_kwargs: Mapping[str, Any]) -> dict[str, Any]:
    """*provider_kwargs* with Chat Completions spellings converted for the Responses API.

    Raises:
        LLMAPIError: When both spellings of a setting are given with different values.
    """
    extra = dict(provider_kwargs)
    for chat, (parent, child) in _NESTED_IN_RESPONSES.items():
        # An unreadable parent (an SDK sentinel, say) is left for the SDK to judge.
        if chat not in extra or not isinstance(extra.get(parent) or {}, Mapping):
            continue
        nested = dict(extra.get(parent) or {})
        value = extra.pop(chat)
        if chat == "response_format":
            value = _format_to_responses(value)
        _put(nested, child, value, chat, f"{parent}.{child}")
        extra[parent] = nested
    _rename(extra, "max_output_tokens", "max_completion_tokens", "max_tokens")
    return extra


def _to_chat_kwargs(provider_kwargs: Mapping[str, Any], model: str) -> dict[str, Any]:
    """*provider_kwargs* with Responses spellings converted for Chat Completions (batch).

    What has no Chat Completions equivalent, such as ``reasoning.summary``, stays where
    it is for the API to judge.

    Raises:
        LLMAPIError: When both spellings of a setting are given with different values.
    """
    extra = dict(provider_kwargs)
    for chat, (parent, child) in _NESTED_IN_RESPONSES.items():
        nested = extra.get(parent)
        if nested == {}:
            del extra[parent]  # Holds nothing, and batch has no such parameter.
            continue
        if not isinstance(nested, Mapping) or child not in nested:
            continue
        nested = dict(nested)
        value = nested.pop(child)
        if chat == "response_format":
            value = _format_to_chat(value)
        _put(extra, chat, value, f"{parent}.{child}", chat)
        if nested:
            extra[parent] = nested
        else:
            del extra[parent]
    # Reasoning models take only max_completion_tokens (#195); others take both.
    if not _supports_temperature(model) or "max_completion_tokens" in extra:
        _rename(extra, "max_completion_tokens", "max_output_tokens", "max_tokens")
    else:
        _rename(extra, "max_tokens", "max_output_tokens")
    return extra


def _translate_response_format(response_format: dict[str, Any]) -> dict[str, Any]:
    """Translate Chat Completions ``response_format`` to Responses API ``text.format``.

    Chat Completions nests the schema under ``json_schema.schema``;
    the Responses API flattens it into the format dict directly.
    """
    fmt_type = response_format.get("type")
    if fmt_type == "json_schema":
        inner = response_format.get("json_schema", {})
        return {
            "type": "json_schema",
            "name": inner.get("name", "response"),
            "strict": inner.get("strict", True),
            "schema": inner.get("schema", {}),
        }
    if fmt_type == "json_object":
        return {"type": "json_object"}
    return {"type": "text"}


def _translate_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate generic grounding tool dicts to OpenAI Responses API format.

    Maps cross-provider fields from :class:`GroundingConfig` into the native
    OpenAI ``web_search`` tool structure:

    - ``allowed_domains`` → ``filters.allowed_domains``
    - ``blocked_domains`` → ``filters.blocked_domains``
    - ``user_location``   → ``user_location`` with ``{"type": "approximate", ...}``
    - ``max_searches``    → *unsupported* (logged warning, dropped)
    - ``provider_kwargs`` → merged at top level (e.g. ``search_context_size``)
    """
    translated: list[dict[str, Any]] = []
    for tool in tools:
        out = dict(tool)

        # -- provider_kwargs: merge at top level -------------------------
        pk = out.pop("provider_kwargs", None)
        if pk:
            out.update(pk)

        # -- allowed_domains → filters.allowed_domains -------------------
        allowed = out.pop("allowed_domains", None)
        if allowed:
            out["filters"] = {**(out.get("filters") or {}), "allowed_domains": allowed}

        # -- blocked_domains → filters.blocked_domains -------------------
        blocked = out.pop("blocked_domains", None)
        if blocked:
            out["filters"] = {**(out.get("filters") or {}), "blocked_domains": blocked}

        # -- user_location → {"type": "approximate", ...} ---------------
        location = out.pop("user_location", None)
        if location:
            out["user_location"] = {"type": "approximate", **location}

        # -- max_searches: not supported by OpenAI -----------------------
        max_searches = out.pop("max_searches", None)
        if max_searches is not None:
            logger.warning(
                "OpenAI web_search does not support max_searches; this setting will be ignored."
            )

        translated.append(out)
    return translated


def _extract_search_sources(response: Any) -> list[Citation]:
    """URLs from ``web_search_call`` items (``include=["web_search_call.action.sources"]``)."""
    citations: list[Citation] = []
    seen_urls: set[str] = set()
    for item in getattr(response, "output", None) or []:
        if getattr(item, "type", None) != "web_search_call":
            continue
        action = getattr(item, "action", None)
        for source in getattr(action, "sources", None) or []:
            url = getattr(source, "url", "") or ""
            if url and url not in seen_urls:
                seen_urls.add(url)
                citations.append(Citation(url=url))
    return citations


def _search_ran(response: Any) -> bool | None:
    """True when the output holds a web search call that didn't fail."""
    output = getattr(response, "output", None)
    if not isinstance(output, list):
        return None
    return any(
        getattr(item, "type", None) == "web_search_call"
        and getattr(item, "status", None) != "failed"
        for item in output
    )


def _extract_citations(response: Any) -> list[Citation]:
    """Extract url_citation annotations from a Responses API response."""
    citations: list[Citation] = []
    seen_urls: set[str] = set()
    for item in response.output:
        # A reasoning item's content is None unless the API returns its text.
        for part in getattr(item, "content", None) or []:
            for annotation in getattr(part, "annotations", None) or []:
                if getattr(annotation, "type", None) == "url_citation":
                    url = getattr(annotation, "url", "")
                    if url and url not in seen_urls:
                        seen_urls.add(url)
                        citations.append(
                            Citation(
                                url=url,
                                title=getattr(annotation, "title", ""),
                            )
                        )
    return citations
