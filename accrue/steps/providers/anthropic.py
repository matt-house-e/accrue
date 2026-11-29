"""Anthropic provider adapter — optional extra: pip install 'accrue[anthropic]'.

Batch API support: Anthropic Message Batches API for 50% cost savings.
Implements ``submit_batch()``, ``poll_batch()``, and ``cancel_batch()``.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import logging
import os
import re
import time
from typing import Any

from ...core.exceptions import StepError
from ...schemas.base import UsageInfo
from ...schemas.grounding import Citation
from ..billing import usage_on_error
from .base import BatchRequest, BatchResult, LLMAPIError, LLMResponse, is_json, replaces_tools

logger = logging.getLogger(__name__)


class AnthropicClient:
    """Adapter for Anthropic's Claude models.

    Requires: pip install 'accrue[anthropic]'

    Supports the ``web_search_20250305`` server tool for grounded responses.
    Strict structured outputs (``output_config.format``) are sent with web
    search too.  The API then returns no inline citations, so the sources are
    taken from the search results instead.

    A long search turn can come back with ``stop_reason: "pause_turn"`` when
    the API's server-side tool loop hits its per-request iteration limit.  The
    adapter resumes it, as Anthropic documents: it resends the request with
    the paused assistant content appended, up to ``max_pause_continuations``
    times, and sums usage and sources across the requests.

    Size limits (bytes, decimal MB as Anthropic states them) — accrue checks
    these before sending, see :mod:`accrue.steps.providers.limits`.  Override
    on an instance for a gateway with tighter caps.

    Attributes:
        max_request_bytes: Messages API request cap (32 MB).
        max_batch_bytes: Message Batches API cap per batch (256 MB).
        max_pause_continuations: Follow-up requests sent to resume a paused
            search turn before accrue gives up and uses the partial answer.
    """

    max_request_bytes: int | None = 32_000_000
    max_batch_bytes: int | None = 256_000_000

    def __init__(
        self,
        api_key: str | None = None,
        http_client: Any | None = None,
        timeout: float | None = None,
        max_pause_continuations: int = 5,
    ):
        """Configure the Anthropic adapter.

        Args:
            api_key: Anthropic API key.  Falls back to ``ANTHROPIC_API_KEY``.
            http_client: Pre-configured async HTTP client to reuse
                (``httpx2.AsyncClient`` on current SDKs, ``httpx.AsyncClient``
                on older ones).
            timeout: Request timeout in seconds, forwarded to ``AsyncAnthropic``.
                Needed when ``max_tokens`` exceeds roughly 21,000: the SDK
                refuses a non-streaming request whose estimated duration
                exceeds 10 minutes unless a non-default ``timeout`` was set.
            max_pause_continuations: How many times to resume a search turn
                that came back with ``stop_reason: "pause_turn"`` (default 5,
                ``0`` disables resuming).  Each continuation is a full request
                and is billed; its usage is added to the step's.
        """
        if max_pause_continuations < 0:
            raise ValueError(
                f"max_pause_continuations must be 0 or more, got {max_pause_continuations}"
            )
        self.max_pause_continuations = max_pause_continuations
        self._api_key = api_key
        self._http_client = http_client
        self._timeout = timeout
        self._client: Any = None
        self._warned_temperature_dropped: bool = False
        # Models whose temperature the API rejected during this run (#190):
        # later requests to them omit it without another failed round trip.
        self._temperature_rejected: set[str] = set()

    def _sends_temperature(
        self, model: str, temperature: float | None, api_version: str | None
    ) -> bool:
        """Whether accrue should send *temperature* for *model* (#109, #190).

        Args:
            model: Model the request is being made against.
            temperature: The resolved temperature, or ``None`` if none was set.
            api_version: The ``anthropic-version`` the request will carry, or
                ``None`` when it cannot be read.

        Returns:
            ``True`` only when the API version, the model and this run's
            earlier responses all allow an explicit temperature.
        """
        return (
            temperature is not None
            and _api_version_accepts_temperature(api_version)
            and _supports_temperature(model)
            and model not in self._temperature_rejected
        )

    def _warn_temperature_dropped(self, model: str, temperature: float | None) -> None:
        """Warn once when a requested temperature is dropped for *model*.

        The adapter cannot tell a user-set value from ``EnrichmentConfig``'s
        default — both arrive as a plain float — so the trigger is whether the
        drop actually changes anything.  These models sample at
        :data:`_IMPLICIT_TEMPERATURE` when the parameter is omitted, so dropping
        that exact value is a no-op and stays silent.

        Args:
            model: Model the request is being made against.
            temperature: The resolved temperature, or ``None`` if none was set.
        """
        if temperature is None or temperature == _IMPLICIT_TEMPERATURE:
            return
        if self._warned_temperature_dropped:
            return
        logger.warning(
            "Model '%s' does not accept an explicit temperature on this Anthropic "
            "API version; the requested value %s was dropped and the default of %s "
            "applies. Set temperature=%s (or None) to silence this warning.",
            model,
            temperature,
            _IMPLICIT_TEMPERATURE,
            _IMPLICIT_TEMPERATURE,
        )
        self._warned_temperature_dropped = True

    def _get_client(self) -> Any:
        if self._client is None:
            try:
                from anthropic import AsyncAnthropic
            except ImportError:
                raise ImportError("anthropic package required: pip install 'accrue[anthropic]'")
            key = self._api_key or os.environ.get("ANTHROPIC_API_KEY")
            if not key:
                raise StepError(
                    "No Anthropic API key found. Pass api_key= to "
                    "AnthropicClient() or set ANTHROPIC_API_KEY in the "
                    "environment before constructing the client."
                )
            kwargs: dict[str, Any] = {"api_key": key}
            if self._http_client is not None:
                kwargs["http_client"] = self._http_client
            if self._timeout is not None:
                kwargs["timeout"] = self._timeout
            # max_retries=0: disable SDK-level retry so LLMStep's retry loop
            # is the single source of truth and retries are not double-stacked.
            kwargs["max_retries"] = 0
            self._client = AsyncAnthropic(**kwargs)
        return self._client

    async def complete(
        self,
        messages: list[dict[str, Any]],
        model: str,
        temperature: float | None,
        max_tokens: int,
        response_format: dict[str, Any] | None = None,
        tools: list[dict[str, Any]] | None = None,
        provider_kwargs: dict[str, Any] | None = None,
    ) -> LLMResponse:
        client = self._get_client()

        # Separate system message from conversation messages
        system_content = ""
        chat_messages = []
        for msg in messages:
            if msg["role"] == "system":
                system_content = msg["content"]
            else:
                chat_messages.append(msg)

        kwargs: dict[str, Any] = dict(
            model=model,
            messages=_convert_messages(chat_messages),
            max_tokens=max_tokens,
        )
        # Omit temperature where the API rejects it: on API version 2026-10-21
        # (anthropic SDK 2.0+) for every model (#190), and before that for the
        # Claude 5 family and Opus 4.7/4.8 (#109).  The warning is deferred
        # until after provider_kwargs is merged below, so the documented
        # escape hatch does not trigger a "value was dropped" warning about a
        # value it puts straight back.
        api_version = _api_version(client, provider_kwargs)
        if self._sends_temperature(model, temperature, api_version):
            kwargs["temperature"] = temperature

        if system_content:
            # Prompt caching: wrap system content in a content block with
            # cache_control so Anthropic caches the system prompt prefix.
            # Rows 2-N pay 0.1x on the cached system prompt (90% savings).
            #
            # This only pays off because LLMStep keeps row-specific content out
            # of the system message (see accrue.steps.prompt_builder). Anything
            # per-row in here makes the prefix change every call, so every call
            # writes a fresh entry at 1.25x and none ever reads one.
            kwargs["system"] = [
                {
                    "type": "text",
                    "text": system_content,
                    "cache_control": {"type": "ephemeral"},
                }
            ]

        # Translate tools (e.g. web_search → web_search_20250305 server tool)
        anthropic_tools = _translate_tools(tools) if tools else None
        if anthropic_tools:
            kwargs["tools"] = anthropic_tools

        # Structured outputs: Anthropic uses output_config.format (GA)
        # json_schema → constrained decoding; json_object → no equivalent, skip.
        # This works with the web search tool: the API accepts the pair and
        # drops inline citations, so sources come from the search results.
        if response_format and response_format.get("type") == "json_schema":
            inner = response_format.get("json_schema", {})
            schema = inner.get("schema", {})
            if schema:
                kwargs["output_config"] = {
                    "format": {
                        "type": "json_schema",
                        "schema": schema,
                    }
                }

        # Merge provider-specific kwargs (escape hatch for new features like
        # thinking, effort, etc.); output_config is deep-merged (#188).  A
        # temperature set here is the user's own and is never retried away.
        user_extra_body = (provider_kwargs or {}).get("extra_body")
        user_temperature = "temperature" in (provider_kwargs or {}) or (
            isinstance(user_extra_body, dict) and "temperature" in user_extra_body
        )
        _merge_provider_kwargs(kwargs, provider_kwargs)

        if "temperature" in kwargs:
            # anthropic>=1.0 removed the sampling parameters from the
            # ``messages.create()`` signature (TypeError: unexpected keyword
            # argument 'temperature') while the API still accepts them in the
            # body. ``extra_body`` merges into the JSON body on every SDK
            # version, so it is the one place the value always reaches the API.
            # A temperature the user put in ``extra_body`` themselves wins.
            extra_body = dict(kwargs.pop("extra_body", None) or {})
            extra_body.setdefault("temperature", kwargs.pop("temperature"))
            kwargs["extra_body"] = extra_body
        # Batch sends every field in the body, so one the SDK's create() does not name
        # (``top_p`` since anthropic 1.0) works there.  Send it in the body here too,
        # or the batch row's realtime fallback is a TypeError.
        for name in _unnamed_params(client.messages.create, provider_kwargs):
            _refuse_conflict(provider_kwargs, name)
            kwargs["extra_body"] = {**(kwargs.get("extra_body") or {}), name: kwargs.pop(name)}
        # Warn only when no temperature reaches the API at all (issue #109).
        if "temperature" not in (kwargs.get("extra_body") or {}):
            self._warn_temperature_dropped(model, temperature)

        from anthropic import APIError, APITimeoutError, RateLimitError

        async def _send() -> Any:
            # A second attempt happens only when the API rejected a temperature
            # accrue chose to send (#190); the retry carries none, so it ends here.
            while True:
                try:
                    return await client.messages.create(**kwargs)
                except RateLimitError as exc:
                    raise LLMAPIError(
                        f"Anthropic rate limit for model '{model}': {exc}",
                        status_code=429,
                        is_rate_limit=True,
                    ) from exc
                except APITimeoutError as exc:
                    raise LLMAPIError(
                        f"Anthropic timeout for model '{model}': {exc}",
                        status_code=408,
                    ) from exc
                except APIError as exc:
                    exc_status = getattr(exc, "status_code", None)
                    if _is_schema_too_complex(exc):
                        raise LLMAPIError(
                            _schema_too_complex_message(model, exc),
                            status_code=exc_status,
                            retryable=False,
                        ) from exc
                    # Only claim a temperature problem when we actually sent one.
                    sent_temperature = "temperature" in (kwargs.get("extra_body") or {})
                    if sent_temperature and not user_temperature and _is_temperature_rejection(exc):
                        # A model or API version the static rules do not know:
                        # drop the value, remember the model for the rest of the
                        # run, and retry once without it.
                        extra_body = dict(kwargs["extra_body"])
                        dropped = extra_body.pop("temperature")
                        if extra_body:
                            kwargs["extra_body"] = extra_body
                        else:
                            del kwargs["extra_body"]
                        self._temperature_rejected.add(model)
                        self._warn_temperature_dropped(model, dropped)
                        continue
                    hint = _temperature_hint(model, exc) if sent_temperature else ""
                    # Promote generic 429 to is_rate_limit (covers cases where
                    # RateLimitError is not raised but status_code is 429)
                    raise LLMAPIError(
                        f"Anthropic API error for model '{model}': {exc}{hint}",
                        status_code=exc_status,
                        is_rate_limit=(exc_status == 429),
                    ) from exc

        response = await _send()
        responses = [response]
        with usage_on_error(lambda: _sum_usage(responses, model)):
            # pause_turn: the server-side search loop hit its per-request iteration
            # limit.  Resume it by resending the request with the paused assistant
            # content appended (every paused response, in order: a continuation
            # holds only new content).  The tools stay the same, as the API needs.
            base_messages = kwargs["messages"]
            paused: list[Any] = []
            while (
                getattr(response, "stop_reason", None) == "pause_turn"
                and len(responses) <= self.max_pause_continuations
            ):
                paused.extend(response.content)
                kwargs["messages"] = [
                    *base_messages,
                    {"role": "assistant", "content": list(paused)},
                ]
                response = await _send()
                responses.append(response)

            # Extract text from potentially multi-block response.  Strict output
            # parses the final response alone: text in a paused response comes
            # before a search, so it is narration, not the answer.  Free text keeps
            # all of it, as it does across the blocks of one response.
            content = (
                _extract_text(response)
                if response_format
                else "".join(_extract_text(r) for r in responses)
            )

            # Output cut off at max_tokens: the JSON is incomplete, and LLMStep's
            # parse retry would resend the identical request (every attachment
            # included) only to be cut off again.  Fail the row once, loudly.
            stop_reason = getattr(response, "stop_reason", None)
            if stop_reason == "max_tokens" and not response_format:
                # Free text (e.g. a web_search() step): keep what came back.
                logger.warning(
                    "Anthropic response for model '%s' was cut off at max_tokens=%s.",
                    model,
                    max_tokens,
                )
            elif stop_reason == "max_tokens" and not is_json(content):
                raise LLMAPIError(
                    f"Anthropic response for model '{model}' was truncated at "
                    f"max_tokens={max_tokens}; the JSON is incomplete. Raise the "
                    f"step's max_tokens (above ~21,000 also pass "
                    f"AnthropicClient(timeout=...)).",
                    retryable=False,
                )

            if stop_reason == "pause_turn":
                # Still paused after every continuation accrue was allowed to send.
                if response_format and not is_json(content):
                    raise LLMAPIError(
                        f"Anthropic search turn for model '{model}' was still paused after "
                        f"{len(responses) - 1} continuations, with no JSON answer yet. Lower "
                        f"max_searches, or raise AnthropicClient(max_pause_continuations=...).",
                        retryable=False,
                    )
                logger.warning(
                    "Anthropic search turn for model '%s' was still paused after %d "
                    "continuations; the answer may be incomplete. Lower max_searches or "
                    "raise AnthropicClient(max_pause_continuations=...).",
                    model,
                    len(responses) - 1,
                )

            # Extract citations from web_search_result_location blocks.  With
            # strict output there are none, so fall back to the search results.
            # A resumed turn takes them from every response.
            citations: list[Citation] = []
            if anthropic_tools:
                blocks = [block for r in responses for block in r.content]
                citations = _extract_citations(blocks) or _extract_search_results(blocks)

            result = LLMResponse(
                content=content, usage=_sum_usage(responses, model), citations=citations
            )
            if anthropic_tools and not replaces_tools(provider_kwargs):
                result._searched = bool(citations) or _search_ran(responses)
            return result

    # -- Batch API ---------------------------------------------------------

    async def submit_batch(
        self,
        requests: list[BatchRequest],
        metadata: dict[str, str] | None = None,
    ) -> str:
        """Submit a batch via the Anthropic Message Batches API.

        Args:
            requests: Batch requests to submit.
            metadata: Optional metadata (stored in first request custom_id prefix).

        Returns:
            The Anthropic batch ID.
        """
        client = self._get_client()

        # Validate custom_id uniqueness before touching the network
        seen: set[str] = set()
        for req in requests:
            if not req.custom_id:
                raise ValueError("BatchRequest.custom_id must be non-empty")
            if req.custom_id in seen:
                raise ValueError(f"Duplicate custom_id in batch: {req.custom_id!r}")
            seen.add(req.custom_id)

        # ``extra_headers`` and ``extra_body`` are SDK request options, not body
        # fields.  A batch is one HTTP request, so headers apply to the whole
        # batch (and must agree), and decide the API version every request in
        # it is validated against.
        header_sets = {
            repr(sorted(((r.provider_kwargs or {}).get("extra_headers") or {}).items()))
            for r in requests
        }
        if len(header_sets) > 1:
            raise ValueError("All requests in one batch must share the same extra_headers")
        batch_headers = (
            (requests[0].provider_kwargs or {}).get("extra_headers") if requests else None
        )
        api_version = _api_version(client, {"extra_headers": batch_headers})
        anthropic_requests = []
        for req in requests:
            # Separate system from messages (Anthropic format)
            system_content = ""
            chat_messages = []
            for msg in req.messages:
                if msg["role"] == "system":
                    system_content = msg["content"]
                else:
                    chat_messages.append(msg)

            params: dict[str, Any] = {
                "model": req.model,
                "max_tokens": req.max_tokens,
                "messages": _convert_messages(chat_messages),
            }
            # Same temperature rule as the realtime path (issue #109), including
            # deferring the warning until after provider_kwargs is merged below.
            if self._sends_temperature(req.model, req.temperature, api_version):
                params["temperature"] = req.temperature
            if system_content:
                # Prompt caching for batch requests — same static-prefix
                # requirement as the realtime path above.
                params["system"] = [
                    {
                        "type": "text",
                        "text": system_content,
                        "cache_control": {"type": "ephemeral"},
                    }
                ]

            # Structured outputs
            if req.response_format and req.response_format.get("type") == "json_schema":
                inner = req.response_format.get("json_schema", {})
                schema = inner.get("schema", {})
                if schema:
                    params["output_config"] = {"format": {"type": "json_schema", "schema": schema}}

            # Forward provider_kwargs (e.g. thinking, effort); output_config
            # is deep-merged so the schema survives (#188).
            for name in _unnamed_params(client.messages.create, req.provider_kwargs):
                _refuse_conflict(req.provider_kwargs, name)
            request_kwargs = dict(req.provider_kwargs or {})
            request_kwargs.pop("extra_headers", None)
            extra_body = request_kwargs.pop("extra_body", None)
            _merge_provider_kwargs(params, request_kwargs)
            if isinstance(extra_body, dict):
                params.update(extra_body)

            # Warn only when no temperature reaches the API at all (issue #109).
            if "temperature" not in params:
                self._warn_temperature_dropped(req.model, req.temperature)

            anthropic_requests.append(
                {
                    "custom_id": req.custom_id,
                    "params": params,
                }
            )

        try:
            create_kwargs: dict[str, Any] = {"requests": anthropic_requests}
            if batch_headers:
                create_kwargs["extra_headers"] = batch_headers
            batch = await client.messages.batches.create(**create_kwargs)
            logger.info("Anthropic batch submitted: %s (%d requests)", batch.id, len(requests))
            return batch.id
        except Exception as exc:
            # Name a model we actually sent a temperature for.  accrue's own
            # batches are single-model, but submit_batch() is public and a
            # caller can mix them, so do not assume requests[0] is the culprit.
            culprit = next(
                (r["params"]["model"] for r in anthropic_requests if "temperature" in r["params"]),
                None,
            )
            hint = _temperature_hint(culprit, exc) if culprit else ""
            raise LLMAPIError(
                f"Anthropic batch submission failed: {exc}{hint}",
                status_code=getattr(exc, "status_code", None),
            ) from exc

    async def poll_batch(
        self,
        batch_id: str,
        poll_interval: float = 60.0,
        timeout: float = 86400.0,
    ) -> BatchResult:
        """Poll an Anthropic batch until completion or timeout.

        Args:
            batch_id: Batch ID from ``submit_batch()``.
            poll_interval: Seconds between status checks.
            timeout: Maximum seconds to wait.

        Returns:
            Aggregated batch result.

        Raises:
            StepError: On failure or timeout.
        """
        client = self._get_client()
        start = time.monotonic()

        try:
            while True:
                try:
                    batch = await client.messages.batches.retrieve(batch_id)
                except Exception as exc:
                    raise StepError(
                        f"Anthropic batch status check failed for {batch_id}: {exc}",
                        step_name="batch",
                    ) from exc

                status = batch.processing_status
                elapsed = time.monotonic() - start

                if status == "ended":
                    logger.info("Anthropic batch %s ended (%.0fs elapsed)", batch_id, elapsed)
                    return await self._collect_batch_results(client, batch_id)

                if elapsed > timeout:
                    raise StepError(
                        f"Anthropic batch {batch_id} timed out after {elapsed:.0f}s "
                        f"(status={status}). Check the Anthropic dashboard with "
                        f"batch ID {batch_id}.",
                        step_name="batch",
                    )

                logger.info(
                    "Anthropic batch %s status=%s (%.0fs elapsed), next check in %.0fs",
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
        """Best-effort cancel an Anthropic batch.

        Args:
            batch_id: Batch ID to cancel.
        """
        try:
            client = self._get_client()
            await client.messages.batches.cancel(batch_id)
            logger.info("Anthropic batch %s cancel requested", batch_id)
        except Exception:
            logger.warning("Failed to cancel Anthropic batch %s", batch_id, exc_info=True)

    async def _collect_batch_results(self, client: Any, batch_id: str) -> BatchResult:
        """Stream and parse results from a completed Anthropic batch."""
        responses: dict[str, LLMResponse] = {}
        failed_ids: list[str] = []
        errors: dict[str, str] = {}

        async for entry in await client.messages.batches.results(batch_id):
            custom_id = entry.custom_id
            result = entry.result

            if result.type == "succeeded":
                message = result.message
                content = _extract_text(message)
                usage = None
                if message.usage:
                    u = message.usage
                    cache_write = getattr(u, "cache_creation_input_tokens", 0) or 0
                    cache_read = getattr(u, "cache_read_input_tokens", 0) or 0
                    usage = UsageInfo(
                        prompt_tokens=u.input_tokens,
                        completion_tokens=u.output_tokens,
                        cache_write_tokens=cache_write,
                        cache_read_tokens=cache_read,
                        total_tokens=u.input_tokens + u.output_tokens + cache_write + cache_read,
                        model=message.model,
                    )
                responses[custom_id] = LLMResponse(content=content, usage=usage)
            else:
                failed_ids.append(custom_id)
                error_msg = getattr(result, "error", {})
                if hasattr(error_msg, "message"):
                    error_msg = error_msg.message
                errors[custom_id] = str(error_msg) if error_msg else f"result type: {result.type}"

        return BatchResult(
            responses=responses,
            failed_ids=failed_ids,
            batch_id=batch_id,
            errors=errors,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


# Anthropic models that reject an explicit ``temperature`` (issue #109).
#
# The Claude 5 family and Claude Opus 4.7/4.8 removed the sampling parameters.
# Any explicit value other than the model's own default returns
# ``400 - `temperature` is deprecated for this model.``  Omitting the parameter
# is always accepted, so the fix is to not send it at all.
#
# Matched on model-family prefix rather than an exhaustive list of dated model
# ids, so unreleased Claude 5 variants and vendor-prefixed ids
# (``anthropic.claude-sonnet-5``, ``us.anthropic.claude-sonnet-5-v1:0``) are
# covered without a code change.  The first branch requires an alphabetic tier
# segment between ``claude-`` and the major version, so Claude 3/4 ids that
# merely contain a 5 do not match: ``claude-3-5-sonnet-20241022`` (digit after
# ``claude-``), ``claude-sonnet-4-5`` and ``claude-haiku-4-5`` (major version 4).
_NO_EXPLICIT_TEMPERATURE = re.compile(r"claude-(?:[a-z]+-5|opus-4-[78])(?!\d)")

# The value these models use when ``temperature`` is omitted.  Dropping a
# request for this exact value changes nothing, so it is not worth warning about.
_IMPLICIT_TEMPERATURE = 1.0


# The API version that removed ``temperature``, ``top_p`` and ``top_k`` from
# Messages requests on every model (#190).  The anthropic Python SDK sends it
# by default from 2.0.0; earlier releases send ``2023-06-01``.  On it any
# sampling parameter, even at its default value, returns
# ``400 - temperature: Extra inputs are not permitted``.  Versions are ISO
# dates, so string comparison orders them.
_SAMPLING_REMOVED_API_VERSION = "2026-10-21"


def _api_version(client: Any, provider_kwargs: dict[str, Any] | None) -> str | None:
    """The ``anthropic-version`` a request will carry, if it can be read.

    A per-request ``extra_headers`` override in *provider_kwargs* wins over the
    client's default headers, as it does when the SDK builds the request.

    Args:
        client: The ``AsyncAnthropic`` instance (or a test double).
        provider_kwargs: The step's ``provider_kwargs``, if any.

    Returns:
        The version string, or ``None`` when neither source names one.
    """
    extra_headers = (provider_kwargs or {}).get("extra_headers")
    if isinstance(extra_headers, dict):
        for key, value in extra_headers.items():
            if isinstance(key, str) and key.lower() == "anthropic-version":
                if isinstance(value, str):
                    return value
                break  # an SDK sentinel (Omit/NotGiven): fall back to the client
    headers = getattr(client, "default_headers", None)
    if isinstance(headers, dict):
        value = headers.get("anthropic-version")
        if isinstance(value, str):
            return value
    return None


def _api_version_accepts_temperature(api_version: str | None) -> bool:
    """Whether *api_version* still accepts sampling parameters (#190).

    An unreadable version counts as accepting: the model rule and the
    retry-once fallback in ``complete()`` cover that case.  Batches have no
    fallback: a batch's requests fail at result time, after submission.
    """
    return api_version is None or api_version < _SAMPLING_REMOVED_API_VERSION


def _is_temperature_rejection(exc: Exception) -> bool:
    """True when a 400 says the explicit ``temperature`` was not accepted."""
    return getattr(exc, "status_code", None) in (None, 400) and "temperature" in str(exc).lower()


def _unnamed_params(create: Any, provider_kwargs: dict[str, Any] | None) -> list[str]:
    """The *provider_kwargs* keys that *create* does not accept as arguments.

    ``temperature`` is left out: ``complete()`` places it itself.
    """
    if not provider_kwargs:
        return []
    try:
        params = inspect.signature(create).parameters.values()
    except (TypeError, ValueError):
        return []
    if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params):
        return []
    names = {p.name for p in params}
    return [k for k in provider_kwargs if k not in names and k != "temperature"]


def _refuse_conflict(provider_kwargs: dict[str, Any] | None, name: str) -> None:
    """Raise if *name* has one value at the top level and another in ``extra_body``."""
    kwargs = provider_kwargs or {}
    extra_body = kwargs.get("extra_body")
    if isinstance(extra_body, dict) and extra_body.get(name, kwargs[name]) != kwargs[name]:
        raise LLMAPIError(
            f"provider_kwargs sets '{name}' to different values at the top level "
            f"and in 'extra_body'. Keep one.",
            retryable=False,
        )


def _merge_provider_kwargs(params: dict[str, Any], provider_kwargs: dict[str, Any] | None) -> None:
    """Merge *provider_kwargs* into *params* in place.

    Top-level keys replace accrue's, except ``output_config``, which is merged
    key by key so ``{"effort": "low"}`` keeps accrue's ``format`` (#188).  A
    ``format`` the user passes still wins.

    Args:
        params: The request parameters accrue built.
        provider_kwargs: The step's ``provider_kwargs``, if any.
    """
    if not provider_kwargs:
        return
    extra = dict(provider_kwargs)
    user_output_config = extra.pop("output_config", None)
    params.update(extra)
    if isinstance(user_output_config, dict) and isinstance(params.get("output_config"), dict):
        params["output_config"] = {**params["output_config"], **user_output_config}
    elif user_output_config is not None:
        params["output_config"] = user_output_config


def _supports_temperature(model: str) -> bool:
    """Whether *model* accepts an explicit ``temperature`` parameter.

    Args:
        model: Anthropic model identifier, optionally vendor-prefixed.

    Returns:
        ``False`` for models that reject an explicit value (Claude 5 family,
        Claude Opus 4.7/4.8), ``True`` otherwise.
    """
    return _NO_EXPLICIT_TEMPERATURE.search(model.lower()) is None


_SCHEMA_TOO_COMPLEX_MARKERS = (
    "schema is too complex for compilation",
    "compiled grammar is too large",
)


def _is_schema_too_complex(exc: Exception) -> bool:
    """True when Anthropic rejected the strict output schema for its size."""
    text = str(exc).lower()
    return any(marker in text for marker in _SCHEMA_TOO_COMPLEX_MARKERS)


def _schema_too_complex_message(model: str, exc: Exception) -> str:
    """Plain-words explanation of Anthropic's strict-schema size limit."""
    return (
        f"Anthropic could not compile this step's output schema for model '{model}': "
        "the strict (structured-outputs) schema is too large. Anthropic turns the "
        "schema into a decoding grammar and refuses grammars above an undocumented "
        "size, so this fails the same way every time and accrue does not retry it. "
        "Shrink the schema: reuse one nested class through a shared $ref instead of "
        "many separate sub-classes; use fewer Literal/enum fields and validate the "
        "allowed values after parsing instead; flatten nested objects into strings "
        "that your code parses; or split the fields across more steps. "
        f"Provider message: {exc}"
    )


def _temperature_hint(model: str, exc: Exception) -> str:
    """Actionable suffix for API errors caused by an unsupported ``temperature``.

    Reached when a temperature came from ``provider_kwargs`` (realtime calls
    retry accrue's own temperature away instead), or on batch submission: the
    raw SDK message reads like an API problem rather than an accrue one.

    Args:
        model: Model the request was made against.
        exc: The provider exception.

    Returns:
        A hint string, or ``""`` when the error is unrelated to temperature.
    """
    if "temperature" not in str(exc).lower():
        return ""
    return (
        f" — the model '{model}' rejects an explicit temperature. Anthropic API "
        f"version {_SAMPLING_REMOVED_API_VERSION} (the anthropic SDK's default from "
        "2.0.0) accepts none on any model, and earlier versions accept none on "
        "Claude 5 or Claude Opus 4.7/4.8. Remove any temperature set in "
        "provider_kwargs; if accrue sent it, please report it at "
        "https://github.com/matt-house-e/accrue/issues."
    )


def _to_anthropic_content(content: Any) -> Any:
    """Convert accrue's neutral message content to Anthropic content blocks (#153).

    A plain string passes through unchanged.  A list of blocks is mapped:
    ``text`` blocks stay text, ``document`` blocks (raw bytes) become
    base64 ``document`` source blocks.  Unknown blocks pass through untouched
    so a future block type is not silently dropped here.

    Args:
        content: A string, or accrue's list-of-blocks form.

    Returns:
        Content in Anthropic's message format.
    """
    if not isinstance(content, list):
        return content

    blocks: list[Any] = []
    for block in content:
        if not isinstance(block, dict):
            blocks.append(block)
            continue
        if block.get("type") == "document":
            data = block.get("data", b"")
            if isinstance(data, str):
                data = data.encode("utf-8")
            doc_block: dict[str, Any] = {
                "type": "document",
                "source": {
                    "type": "base64",
                    "media_type": block.get("media_type", "application/pdf"),
                    "data": base64.standard_b64encode(data).decode("ascii"),
                },
            }
            if block.get("title") is not None:
                doc_block["title"] = block["title"]
            blocks.append(doc_block)
        elif block.get("type") == "text":
            blocks.append({"type": "text", "text": block.get("text", "")})
        else:
            blocks.append(block)
    return blocks


def _convert_messages(chat_messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Apply :func:`_to_anthropic_content` to every chat message."""
    return [{**msg, "content": _to_anthropic_content(msg.get("content"))} for msg in chat_messages]


def _translate_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Translate generic Accrue tool dicts to Anthropic server tool format."""
    anthropic_tools: list[dict[str, Any]] = []
    for tool in tools:
        if tool.get("type") == "web_search":
            if tool.get("allowed_domains") and tool.get("blocked_domains"):
                # The API answers 400 on every row; say why, once per row, no retry.
                raise LLMAPIError(
                    "Anthropic web search takes allowed_domains or blocked_domains, "
                    "not both. Drop one of them from the grounding config.",
                    retryable=False,
                )
            server_tool: dict[str, Any] = {
                "type": "web_search_20250305",
                "name": "web_search",
            }
            # Map config fields
            if "allowed_domains" in tool:
                server_tool["allowed_domains"] = tool["allowed_domains"]
            if "blocked_domains" in tool:
                server_tool["blocked_domains"] = tool["blocked_domains"]
            if "user_location" in tool:
                loc = tool["user_location"]
                server_tool["user_location"] = {"type": "approximate", **loc}
            if "max_searches" in tool:
                server_tool["max_uses"] = tool["max_searches"]
            # Merge provider-specific kwargs (pass-through)
            if "provider_kwargs" in tool:
                server_tool.update(tool["provider_kwargs"])
            anthropic_tools.append(server_tool)
    return anthropic_tools


def _extract_text(response: Any) -> str:
    """Extract all text content from an Anthropic response (may have multiple blocks)."""
    parts: list[str] = []
    for block in response.content:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts)


def _sum_usage(responses: list[Any], model: str) -> UsageInfo | None:
    """Token usage summed over *responses*, one per request of a resumed turn."""
    usages = [r.usage for r in responses if getattr(r, "usage", None)]
    if not usages:
        return None
    prompt = sum(u.input_tokens for u in usages)
    completion = sum(u.output_tokens for u in usages)
    cache_write = sum(getattr(u, "cache_creation_input_tokens", 0) or 0 for u in usages)
    cache_read = sum(getattr(u, "cache_read_input_tokens", 0) or 0 for u in usages)
    return UsageInfo(
        prompt_tokens=prompt,
        completion_tokens=completion,
        cache_write_tokens=cache_write,
        cache_read_tokens=cache_read,
        total_tokens=prompt + completion + cache_write + cache_read,
        model=model,
    )


def _extract_search_results(blocks: list[Any]) -> list[Citation]:
    """Sources from ``web_search_tool_result`` blocks, deduplicated by URL.

    Used when a response carries no inline citations, as with strict
    structured outputs.  An errored search has an error object, not a list,
    as its ``content`` and is skipped.
    """
    citations: list[Citation] = []
    seen_urls: set[str] = set()
    for block in blocks:
        if getattr(block, "type", None) != "web_search_tool_result":
            continue
        results = getattr(block, "content", None)
        if not isinstance(results, list):
            continue
        for result in results:
            url = getattr(result, "url", "") or ""
            if url and url not in seen_urls:
                seen_urls.add(url)
                citations.append(Citation(url=url, title=getattr(result, "title", "") or ""))
    return citations


def _search_ran(responses: list[Any]) -> bool:
    """True when any response of the turn shows a search that returned.

    A failed search has an error object, not a list, as its content.  The usage
    count covers searches made from inside code execution.
    """
    for response in responses:
        for block in response.content:
            if getattr(block, "type", None) == "web_search_tool_result" and isinstance(
                getattr(block, "content", None), list
            ):
                return True
        server_tools = getattr(getattr(response, "usage", None), "server_tool_use", None)
        count = getattr(server_tools, "web_search_requests", None)
        if isinstance(count, int) and count > 0:
            return True
    return False


def _extract_citations(blocks: list[Any]) -> list[Citation]:
    """Extract web_search_result_location citations from response content blocks."""
    citations: list[Citation] = []
    seen_urls: set[str] = set()
    for block in blocks:
        if getattr(block, "type", None) != "text":
            continue
        block_citations = getattr(block, "citations", None)
        if not block_citations:
            continue
        for cite in block_citations:
            if getattr(cite, "type", None) == "web_search_result_location":
                url = getattr(cite, "url", "")
                if url and url not in seen_urls:
                    seen_urls.add(url)
                    citations.append(
                        Citation(
                            url=url,
                            title=getattr(cite, "title", ""),
                            snippet=getattr(cite, "cited_text", ""),
                        )
                    )
    return citations
