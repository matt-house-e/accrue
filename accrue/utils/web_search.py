"""Web search utility: a ``FunctionStep`` factory for search-then-analyse pipelines.

The search runs through one provider's native web search tool, chosen from
the model name the way ``LLMStep`` picks a provider:

* ``claude-*``: Anthropic web search server tool (``accrue[anthropic]``)
* ``gemini-*``: Google Search grounding (``accrue[google]``)
* anything else: OpenAI Responses API ``web_search``

or from an explicit ``client=``.  For most pipelines ``LLMStep(grounding=True)``
is simpler: it searches and answers in one call.  A separate search step earns
its place when the analysis step should run with ``batch=True`` (batch pricing),
when the research should be cached and reused across prompt changes, or when
the query itself should be explicit and auditable.

Example::

    from accrue import Pipeline, FunctionStep, LLMStep, web_search

    Pipeline([
        FunctionStep("research",
            fn=web_search("Research {company}: market position", model="claude-haiku-5-5"),
            fields=["__web_context", "sources"],
        ),
        LLMStep("analyze", fields={...}, depends_on=["research"], batch=True),
    ])
"""

from __future__ import annotations

import asyncio
import os
import uuid
from typing import Any, Awaitable, Callable

from ..core.cache import compute_cache_key
from ..core.exceptions import ConfigurationError
from ..steps.base import StepContext
from ..steps.providers.anthropic import AnthropicClient
from ..steps.providers.base import LLMAPIError, LLMClient
from ..steps.providers.google import GoogleClient
from ..steps.providers.openai import OpenAIClient
from .logger import get_logger

logger = get_logger(__name__)

_VALID_CONTEXT_SIZES = frozenset({"low", "medium", "high"})
_VALID_TOOL_TYPES = frozenset({"web_search", "web_search_preview"})

# Default search model per provider: current, cheap, and able to search.
_DEFAULT_MODELS: dict[str, str] = {
    "openai": "gpt-6-luna",
    "anthropic": "claude-haiku-5-5",
    "google": "gemini-3.1-flash-lite",
}

# Environment variables each built-in adapter reads its key from.
_KEY_ENV_VARS: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
}

_PROVIDER_NAMES = {"openai": "OpenAI", "anthropic": "Anthropic", "google": "Google"}

# Retries for rate limits, timeouts and 5xx.  The adapters disable SDK-level
# retries (LLMStep owns them there), so this factory retries on its own.
_MAX_RETRIES = 2
_RETRY_BASE_DELAY = 1.0


def _provider_for_model(model: str) -> str:
    if model.startswith("claude-"):
        return "anthropic"
    if model.startswith("gemini-"):
        return "google"
    return "openai"


def _provider_for_client(client: Any) -> str | None:
    if isinstance(client, AnthropicClient):
        return "anthropic"
    if isinstance(client, GoogleClient):
        return "google"
    if isinstance(client, OpenAIClient):
        return "openai"
    return None


def _require_sdk(provider: str) -> None:
    """Fail at construction, not on the first row, when an extra is missing."""
    try:
        if provider == "anthropic":
            import anthropic  # noqa: F401
        elif provider == "google":
            from google import genai  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            f"web_search with a {_PROVIDER_NAMES[provider]} model needs the provider SDK: "
            f"pip install 'accrue[{provider}]'"
        ) from exc


def web_search(
    query: str,
    *,
    model: str | None = None,
    search_context_size: str = "medium",
    api_key: str | None = None,
    include_sources: bool = True,
    user_location: dict[str, str] | None = None,
    allowed_domains: list[str] | None = None,
    blocked_domains: list[str] | None = None,
    tool_type: str = "web_search",
    client: LLMClient | None = None,
    max_searches: int | None = None,
    max_tokens: int = 8192,
    provider_kwargs: dict[str, Any] | None = None,
) -> Callable[[StepContext], Awaitable[dict[str, Any]]]:
    """Factory returning an async callable for ``FunctionStep``.

    Args:
        query: Template string with ``{field}`` placeholders, formatted with
            ``ctx.row`` and ``ctx.prior_results``.
        model: Model for the search call.  Picks the provider: ``claude-*``
            uses Anthropic, ``gemini-*`` uses Google, anything else OpenAI.
            Defaults to ``gpt-6-luna`` (OpenAI), ``claude-haiku-5-5``
            (Anthropic) or ``gemini-3.1-flash-lite`` (Google); OpenAI when
            neither ``model`` nor ``client`` is given.
        search_context_size: ``"low"`` | ``"medium"`` | ``"high"``.  OpenAI
            only; other providers warn when it is not ``"medium"``.
        api_key: API key for the provider.  Falls back to the provider's
            environment variable (``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY``,
            ``GOOGLE_API_KEY``).  Ignored when ``client`` is given.
        include_sources: If True, return the source URLs in ``sources``: the
            cited pages, or, when the answer has no inline citations, every
            page the search returned (Anthropic) or consulted (OpenAI).
        user_location: Geographic bias for search results.  Dict with optional
            keys ``country`` (ISO 3166-1 two-letter), ``city``, ``region``,
            ``timezone`` (IANA).  OpenAI and Anthropic only; Google warns.
        allowed_domains: Restrict search results to these domains.  OpenAI
            (up to 100, ``tool_type="web_search"`` only) and Anthropic;
            Google warns.
        blocked_domains: Never return results from these domains.  OpenAI
            (up to 100, ``tool_type="web_search"`` only), Anthropic and
            Google (``exclude_domains``).  Anthropic takes either list, not
            both.
        tool_type: OpenAI only: ``"web_search"`` (GA, supports domain
            filtering) or ``"web_search_preview"`` (legacy).
        client: An LLM client to run the search with, instead of one built
            from ``model``.  A built-in adapter (``OpenAIClient``,
            ``AnthropicClient``, ``GoogleClient``) also sets the provider.
        max_searches: Cap on searches per row.  Anthropic only (``max_uses``);
            other providers warn.
        max_tokens: Output token cap for the search call.  Thinking and
            reasoning tokens count towards it on models that use them.
        provider_kwargs: Extra keyword arguments merged into the provider
            call, as on ``LLMStep`` (e.g. ``{"output_config": {"effort": "low"}}``
            for Anthropic).

    Returns:
        ``{"__web_context": str, "sources": list[str]}``.  ``__web_context`` is
        wrapped in a per-call random boundary tag (e.g.
        ``<untrusted-a3f9c2d01b4e>...</untrusted-a3f9c2d01b4e>``) so downstream
        LLM steps treat search content as data, not instructions (OWASP
        LLM01).  On an API error that survives retries, the result is
        ``{"__web_context": "", "sources": []}`` and a warning is logged.
    """
    # Eager validation
    if search_context_size not in _VALID_CONTEXT_SIZES:
        raise ValueError(
            f"search_context_size must be one of {sorted(_VALID_CONTEXT_SIZES)}, "
            f"got {search_context_size!r}"
        )
    if tool_type not in _VALID_TOOL_TYPES:
        raise ValueError(f"tool_type must be one of {sorted(_VALID_TOOL_TYPES)}, got {tool_type!r}")
    for option, domains in (
        ("allowed_domains", allowed_domains),
        ("blocked_domains", blocked_domains),
    ):
        if domains and tool_type != "web_search":
            raise ValueError(
                f"{option} requires tool_type='web_search' (GA). "
                "Domain filtering is not supported with 'web_search_preview'."
            )
    if max_searches is not None and max_searches < 1:
        raise ValueError(f"max_searches must be at least 1, got {max_searches}")

    # Provider: an explicit built-in client wins, then the model name.
    provider: str | None
    if client is not None:
        provider = _provider_for_client(client)
        if model is None:
            if provider is None:
                raise ValueError("web_search with a custom client= needs an explicit model=")
            model = _DEFAULT_MODELS[provider]
    else:
        provider = _provider_for_model(model) if model else "openai"
        model = model or _DEFAULT_MODELS[provider]
        _require_sdk(provider)

    model_provider = _provider_for_model(model)
    if provider is not None and (
        (model_provider != "openai" and model_provider != provider)
        or (provider == "anthropic" and model_provider != "anthropic")
    ):
        logger.warning(
            "web_search: model %r looks like a %s model, but the client is %s.",
            model,
            _PROVIDER_NAMES[model_provider],
            type(client).__name__,
        )

    if isinstance(client, OpenAIClient) and getattr(client, "_base_url", None):
        raise ConfigurationError(
            "web_search needs the native OpenAI Responses API; an OpenAIClient with "
            "base_url uses Chat Completions, which has no web search tool."
        )

    if provider == "anthropic" and allowed_domains and blocked_domains:
        raise ValueError("Anthropic web search takes allowed_domains or blocked_domains, not both.")

    tool = _build_tool(
        provider,
        search_context_size=search_context_size,
        user_location=user_location,
        allowed_domains=allowed_domains,
        blocked_domains=blocked_domains,
        tool_type=tool_type,
        max_searches=max_searches,
    )
    resolved_model: str = model
    # A built client is reused for every row run on the same event loop, so
    # rows share connections; a new loop (a later Pipeline.run) gets a new one.
    built: list[tuple[asyncio.AbstractEventLoop, LLMClient]] = []

    async def _search(ctx: StepContext) -> dict[str, Any]:
        if client is not None:
            search_client = client
        else:
            loop = asyncio.get_running_loop()
            if not built or built[0][0] is not loop:
                built[:] = [(loop, _build_client(provider, api_key))]
            search_client = built[0][1]

        # Pre-escape literal braces in string row values so row content
        # containing '{' or '}' does not crash str.format; template
        # placeholders like {company} are unaffected.
        template_vars = {
            k: v.replace("{", "{{").replace("}", "}}") if isinstance(v, str) else v
            for k, v in ctx.row.items()
        }
        if ctx.prior_results:
            template_vars.update(ctx.prior_results)

        try:
            formatted_query = query.format(**template_vars)
        except KeyError as exc:
            raise ValueError(f"web_search query template references missing field: {exc}") from exc

        attempt = 0
        while True:
            try:
                response = await search_client.complete(
                    messages=[{"role": "user", "content": formatted_query}],
                    model=resolved_model,
                    temperature=1.0,
                    max_tokens=max_tokens,
                    tools=[dict(tool)],
                    provider_kwargs=provider_kwargs,
                )
                break
            except LLMAPIError as exc:
                if exc.retryable and attempt < _MAX_RETRIES:
                    delay = exc.retry_after or _RETRY_BASE_DELAY * (2**attempt)
                    attempt += 1
                    await asyncio.sleep(delay)
                    continue
                # Degrade to empty context so downstream steps still run on
                # the row data, but make the failure visible in the logs.
                logger.warning(
                    "web_search degraded for row %s: %s: %s",
                    getattr(ctx, "row_index", "?"),
                    type(exc).__name__,
                    exc,
                )
                return {"__web_context": "", "sources": []}

        web_text = response.content or ""
        if not web_text.strip():
            logger.warning(
                "web_search returned no text for row %s (raise max_tokens if the model "
                "used them all on reasoning)",
                getattr(ctx, "row_index", "?"),
            )
            return {"__web_context": "", "sources": []}
        sources = [c.url for c in response.citations] if include_sources else []

        # Wrap raw search output in a per-call random boundary tag: a static
        # tag is bypassable by a page embedding the literal closing tag.
        boundary = f"untrusted-{uuid.uuid4().hex[:12]}"
        while f"</{boundary}>" in web_text:
            boundary = f"untrusted-{uuid.uuid4().hex[:12]}"
        web_context = f"<{boundary}>\n{web_text}\n</{boundary}>"
        return {"__web_context": web_context, "sources": sources}

    # FunctionStep adds this to the cache key, so a changed search setting is a
    # new entry. The tool is the one sent, so an option the provider ignores does
    # not re-key. No API key: rotating one must not discard the cache. Hashed
    # now, so nothing that later touches the tool or the kwargs can move the key.
    _search._cache_identity = compute_cache_key(  # type: ignore[attr-defined]
        query=query,
        model=resolved_model,
        provider=provider,
        client=None if client is None else f"{type(client).__module__}.{type(client).__qualname__}",
        tool=tool,
        include_sources=include_sources,
        max_tokens=max_tokens,
        provider_kwargs=provider_kwargs or {},
    )
    return _search


def _build_tool(
    provider: str | None,
    *,
    search_context_size: str,
    user_location: dict[str, str] | None,
    allowed_domains: list[str] | None,
    blocked_domains: list[str] | None = None,
    tool_type: str,
    max_searches: int | None,
) -> dict[str, Any]:
    """Build accrue's generic ``web_search`` tool dict, the same shape grounding uses.

    The provider adapters translate it into each provider's native tool.
    Options a known provider cannot honour are dropped here with one warning,
    rather than warned about on every row.  ``provider`` is ``None`` for a
    custom client, which gets every option.
    """
    name = _PROVIDER_NAMES.get(provider or "", "")
    tool: dict[str, Any] = {"type": "web_search"}

    def _unsupported(option: str) -> None:
        logger.warning("web_search: %s is not supported by %s and will be ignored.", option, name)

    if allowed_domains:
        if provider == "google":
            _unsupported("allowed_domains")
        else:
            tool["allowed_domains"] = list(allowed_domains)

    if blocked_domains:
        tool["blocked_domains"] = list(blocked_domains)

    if user_location is not None:
        if provider == "google":
            _unsupported("user_location")
        else:
            tool["user_location"] = dict(user_location)

    if max_searches is not None:
        if provider in ("openai", "google"):
            _unsupported("max_searches")
        else:
            tool["max_searches"] = max_searches

    if provider in ("openai", None):
        # OpenAI-only options ride in provider_kwargs, which the OpenAI adapter
        # merges into its tool.  The context size has always been sent.
        native: dict[str, Any] = {"search_context_size": search_context_size}
        if tool_type != "web_search":
            native["type"] = tool_type
        tool["provider_kwargs"] = native
    else:
        if search_context_size != "medium":
            _unsupported("search_context_size")
        if tool_type != "web_search":
            _unsupported("tool_type")
    return tool


def _build_client(provider: str | None, api_key: str | None) -> LLMClient:
    """Build the provider adapter, failing loudly when no API key is available."""
    assert provider is not None  # a custom client is passed in, never built here
    if not (api_key or any(os.environ.get(var) for var in _KEY_ENV_VARS[provider])):
        raise ConfigurationError(
            f"web_search requires the {_PROVIDER_NAMES[provider]} API key: pass api_key= "
            f"or set {_KEY_ENV_VARS[provider][0]}"
        )
    if provider == "anthropic":
        return AnthropicClient(api_key=api_key)
    if provider == "google":
        return GoogleClient(api_key=api_key)
    return OpenAIClient(api_key=api_key)
