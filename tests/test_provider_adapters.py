"""OpenAI and Google adapter fixes: #192, #193, #194, #195, plus error paths.

Tests that need a real provider SDK skip when it is not installed (CI's
required ``test`` jobs install ``.[dev]`` only, so ``google-genai`` may be
absent; ``openai`` is a base dependency and always present).
"""

from __future__ import annotations

import json
import logging
import sys
import typing
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

# Imported at module scope so whatever it imports (google.api_core, when
# installed) is already in the snapshot _isolate_google_modules restores.
import accrue.steps.providers.google as google_mod
from accrue.steps.providers.base import BatchRequest, LLMAPIError
from accrue.steps.providers.openai import (
    OpenAIClient,
    _retry_after,
    _supports_temperature,
    _translate_response_format,
)

# openai>=3 is built on httpx2, older releases on httpx; its error classes
# want request/response objects from whichever one it uses.
try:
    import httpx2 as _http
except ImportError:
    import httpx as _http

_REQUEST = _http.Request("POST", "https://api.example.test/v1/responses")


@pytest.fixture(autouse=True)
def _isolate_google_modules():
    """Undo any ``google.*`` imports a test makes.

    ``tests/test_providers.py`` stubs ``google.genai`` with ``setdefault``, so
    a real SDK imported here first would leak into those tests.
    """
    before = {k: v for k, v in sys.modules.items() if k == "google" or k.startswith("google.")}
    yield
    for key in [k for k in sys.modules if k == "google" or k.startswith("google.")]:
        if key not in before:
            del sys.modules[key]
    sys.modules.update(before)


def _real_genai():
    """Return the real ``google.genai`` package, or skip.

    Other tests stub ``google.genai`` in ``sys.modules`` with a MagicMock when
    the SDK is absent, so a plain import can "succeed" on the stub.
    """
    try:
        from google import genai
        from google.genai import errors
    except Exception:
        pytest.skip("google-genai not installed")
    if not isinstance(getattr(errors, "APIError", None), type) or not isinstance(
        getattr(genai, "Client", None), type
    ):
        pytest.skip("google-genai is stubbed in this process")
    return genai


def _responses_reply(usage=None):
    return SimpleNamespace(output_text="{}", output=[], usage=usage)


def _openai_inner(reply=None):
    inner = MagicMock()
    inner.responses.create = AsyncMock(return_value=reply or _responses_reply())
    inner.chat.completions.create = AsyncMock(
        return_value=SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))], usage=None
        )
    )
    return inner


async def _complete(client, model="gpt-4.1-mini", temperature=0.2, **kw):
    return await client.complete(
        messages=[{"role": "user", "content": "hi"}],
        model=model,
        temperature=temperature,
        max_tokens=10,
        **kw,
    )


# -- #192: GoogleClient(http_client=...) ------------------------------------


class TestGoogleHttpClient:
    def test_custom_async_client_is_used(self):
        _real_genai()
        from google.genai import types as genai_types

        from accrue.steps.providers.google import GoogleClient

        # google-genai 3.x types this option as httpx2.AsyncClient, older
        # releases as httpx.AsyncClient: build whichever the installed SDK takes.
        annotation = genai_types.HttpOptions.model_fields["httpx_async_client"].annotation
        async_client_cls = next(
            (a for a in typing.get_args(annotation) if a is not type(None)), annotation
        )
        http = async_client_cls()
        inner = GoogleClient(api_key="test", http_client=http)._get_client()
        assert inner._api_client._http_options.httpx_async_client is http

    def test_passes_httpx_async_client_option(self, monkeypatch):
        """Runs without the SDK: checks the option name handed to genai.Client."""
        fake_genai = MagicMock()
        fake_google = MagicMock()
        fake_google.genai = fake_genai
        monkeypatch.setitem(sys.modules, "google", fake_google)
        monkeypatch.setitem(sys.modules, "google.genai", fake_genai)
        http = object()
        google_mod.GoogleClient(api_key="test", http_client=http)._get_client()
        kwargs = fake_genai.Client.call_args.kwargs
        assert kwargs["http_options"] == {"httpx_async_client": http}


# -- #193: Google error classification --------------------------------------


class _FakeGenaiAPIError(Exception):
    def __init__(self, code: int, status: str):
        self.code = code
        super().__init__(f"{code} {status}. {{'error': {{'code': {code}}}}}")


class TestClassifyGoogleExc:
    @pytest.fixture
    def classify(self, monkeypatch):
        monkeypatch.setattr(google_mod, "_genai_api_error_class", lambda: _FakeGenaiAPIError)
        monkeypatch.setattr(google_mod, "_gax_exc", None)
        return google_mod._classify_google_exc

    @pytest.mark.parametrize(
        ("code", "status", "retryable", "rate_limit"),
        [
            (500, "INTERNAL", True, False),
            (502, "BAD_GATEWAY", True, False),
            (503, "UNAVAILABLE", True, False),
            (504, "DEADLINE_EXCEEDED", True, False),
            (429, "RESOURCE_EXHAUSTED", True, True),
            (408, "REQUEST_TIMEOUT", True, False),
            (400, "INVALID_ARGUMENT", False, False),
            (403, "PERMISSION_DENIED", False, False),
            (404, "NOT_FOUND", False, False),
        ],
    )
    def test_genai_api_error_uses_status_code(self, classify, code, status, retryable, rate_limit):
        err = classify(_FakeGenaiAPIError(code, status), "gemini-2.5-flash")
        assert err.status_code == code
        assert err.retryable is retryable
        assert err.is_rate_limit is rate_limit

    @pytest.mark.parametrize(
        ("code", "status", "retryable"),
        [(500, "INTERNAL", True), (503, "UNAVAILABLE", True), (400, "INVALID_ARGUMENT", False)],
    )
    def test_real_sdk_errors(self, code, status, retryable):
        _real_genai()
        from google.genai import errors

        cls = errors.ServerError if code >= 500 else errors.ClientError
        exc = cls(code, {"error": {"code": code, "message": "x", "status": status}})
        err = google_mod._classify_google_exc(exc, "gemini-2.5-flash")
        assert err.status_code == code
        assert err.retryable is retryable

    @pytest.mark.parametrize(
        ("message", "code", "retryable"),
        [
            ("503 UNAVAILABLE. {'error': {}}", 503, True),
            ("500 INTERNAL. {'error': {}}", 500, True),
            ("404 NOT_FOUND. {'error': {}}", 404, False),
        ],
    )
    def test_untyped_message_with_leading_status(self, classify, message, code, retryable):
        err = classify(Exception(message), "gemini-2.5-flash")
        assert err.status_code == code
        assert err.retryable is retryable

    def test_unknown_error_is_not_retryable(self, classify):
        err = classify(Exception("something odd"), "gemini-2.5-flash")
        assert err.status_code is None
        assert err.retryable is False

    @pytest.mark.parametrize(
        ("name", "http", "code", "retryable", "rate_limit"),
        [
            ("ResourceExhausted", 429, 429, True, True),
            ("TooManyRequests", 429, 429, True, True),
            ("InternalServerError", 500, 500, True, False),
            ("BadGateway", 502, 502, True, False),
            ("ServiceUnavailable", 503, 503, True, False),
            ("GatewayTimeout", 504, 504, True, False),
            ("DeadlineExceeded", 504, 408, True, False),
            ("InvalidArgument", 400, 400, False, False),
            ("Unauthenticated", 401, 401, False, False),
            ("PermissionDenied", 403, 403, False, False),
            ("NotFound", 404, 404, False, False),
        ],
    )
    def test_api_core_exceptions(self, monkeypatch, name, http, code, retryable, rate_limit):
        """Mirrors google.api_core: subclasses of GoogleAPICallError with ``.code``."""
        base = type("GoogleAPICallError", (Exception,), {"code": None})
        fake_gax = SimpleNamespace(
            GoogleAPICallError=base,
            **{name: type(name, (base,), {"code": http})},
        )
        if name != "DeadlineExceeded":
            fake_gax.DeadlineExceeded = type("DeadlineExceeded", (base,), {"code": 504})
        monkeypatch.setattr(google_mod, "_gax_exc", fake_gax)
        monkeypatch.setattr(google_mod, "_genai_api_error_class", lambda: None)
        err = google_mod._classify_google_exc(getattr(fake_gax, name)("boom"), "gemini-2.5-flash")
        assert err.status_code == code
        assert err.retryable is retryable
        assert err.is_rate_limit is rate_limit


# -- #194: token accounting ---------------------------------------------------


class TestGeminiUsage:
    def test_thoughts_and_cached_content_counted(self):
        from accrue.steps.providers.google import _usage_from_metadata

        meta = SimpleNamespace(
            prompt_token_count=1000,  # includes the 600 cached
            cached_content_token_count=600,
            candidates_token_count=50,
            thoughts_token_count=200,
            tool_use_prompt_token_count=None,
            total_token_count=1250,
        )
        usage = _usage_from_metadata(meta, "gemini-2.5-pro")
        assert usage.prompt_tokens == 400
        assert usage.cache_read_tokens == 600
        assert usage.completion_tokens == 250
        assert usage.total_tokens == 1250 == meta.total_token_count

    def test_missing_fields_default_to_zero(self):
        from accrue.steps.providers.google import _usage_from_metadata

        usage = _usage_from_metadata(
            SimpleNamespace(prompt_token_count=10, candidates_token_count=5), "gemini-2.5-flash"
        )
        assert (usage.prompt_tokens, usage.completion_tokens, usage.cache_read_tokens) == (10, 5, 0)
        assert usage.total_tokens == 15
        assert _usage_from_metadata(None, "gemini-2.5-flash") is None

    def test_real_sdk_usage_metadata(self):
        _real_genai()
        from google.genai import types

        from accrue.steps.providers.google import _usage_from_metadata

        meta = types.GenerateContentResponseUsageMetadata(
            prompt_token_count=120,
            cached_content_token_count=100,
            candidates_token_count=7,
            thoughts_token_count=30,
            tool_use_prompt_token_count=3,
            total_token_count=160,
        )
        usage = _usage_from_metadata(meta, "gemini-2.5-pro")
        assert usage.prompt_tokens == 23
        assert usage.cache_read_tokens == 100
        assert usage.completion_tokens == 37
        assert usage.total_tokens == 160


class TestOpenAIUsage:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("cache_write", [0, 100])
    async def test_responses_cached_tokens(self, cache_write):
        """``cache_write_tokens`` is required on openai>=3 and an extra field before."""
        from openai.types.responses import ResponseUsage

        usage = ResponseUsage.model_validate(
            {
                "input_tokens": 1200,
                "input_tokens_details": {"cached_tokens": 1024, "cache_write_tokens": cache_write},
                "output_tokens": 40,
                "output_tokens_details": {"reasoning_tokens": 0},
                "total_tokens": 1240,
            }
        )
        client = OpenAIClient(api_key="test")
        client._client = _openai_inner(_responses_reply(usage))
        result = await _complete(client)
        assert result.usage.prompt_tokens == 176 - cache_write
        assert result.usage.cache_read_tokens == 1024
        assert result.usage.cache_write_tokens == cache_write
        assert result.usage.completion_tokens == 40
        assert result.usage.total_tokens == 1240

    @pytest.mark.asyncio
    async def test_chat_completions_cached_tokens(self):
        from openai.types import CompletionUsage

        usage = CompletionUsage.model_validate(
            {
                "prompt_tokens": 2000,
                "completion_tokens": 10,
                "total_tokens": 2010,
                "prompt_tokens_details": {"cached_tokens": 1536},
            }
        )
        inner = _openai_inner()
        inner.chat.completions.create = AsyncMock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))], usage=usage
            )
        )
        client = OpenAIClient(api_key="test", base_url="http://localhost:8080/v1")
        client._client = inner
        result = await _complete(client)
        assert result.usage.prompt_tokens == 464
        assert result.usage.cache_read_tokens == 1536
        assert result.usage.total_tokens == 2010

    @pytest.mark.asyncio
    async def test_chat_completions_without_details(self):
        from openai.types import CompletionUsage

        usage = CompletionUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15)
        inner = _openai_inner()
        inner.chat.completions.create = AsyncMock(
            return_value=SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))], usage=usage
            )
        )
        client = OpenAIClient(api_key="test", base_url="http://localhost:8080/v1")
        client._client = inner
        result = await _complete(client)
        assert (result.usage.prompt_tokens, result.usage.cache_read_tokens) == (10, 0)

    @pytest.mark.asyncio
    async def test_batch_results_cached_tokens(self):
        line = {
            "custom_id": "row-0",
            "response": {
                "status_code": 200,
                "body": {
                    "choices": [{"message": {"content": "{}"}}],
                    "usage": {
                        "prompt_tokens": 1500,
                        "completion_tokens": 5,
                        "total_tokens": 1505,
                        "prompt_tokens_details": {"cached_tokens": 1280},
                    },
                    "model": "gpt-4.1-mini",
                },
            },
        }
        inner = MagicMock()
        inner.files.content = AsyncMock(return_value=SimpleNamespace(text=json.dumps(line)))
        client = OpenAIClient(api_key="test")
        client._client = inner
        batch = SimpleNamespace(output_file_id="file-1", error_file_id=None)
        result = await client._download_batch_results(batch, "batch-1")
        usage = result.responses["row-0"].usage
        assert usage.prompt_tokens == 220
        assert usage.cache_read_tokens == 1280
        assert usage.total_tokens == 1505


# -- #195: temperature gate for reasoning models -----------------------------


class TestOpenAITemperatureGate:
    @pytest.mark.parametrize(
        "model",
        [
            "o1",
            "o3",
            "o3-mini",
            "o4-mini",
            "gpt-5",
            "gpt-5-mini",
            "gpt-5.1",
            "gpt-6-luna",  # accrue's default (#207)
            "gpt-6.2-astra",
            # Rejects a non-default temperature on both endpoints, unlike the
            # retired gpt-5.x-chat-latest models it replaced.
            "chat-latest",
        ],
    )
    def test_reasoning_models_reject(self, model):
        assert _supports_temperature(model) is False
        assert _supports_temperature(f"openai/{model}") is False

    @pytest.mark.parametrize(
        "model",
        ["gpt-4.1-mini", "gpt-4o", "gpt-5-chat-latest", "llama3.1", "omni-model", "deepseek-chat"],
    )
    def test_other_models_accept(self, model):
        assert _supports_temperature(model) is True

    @pytest.mark.asyncio
    async def test_responses_omits_for_reasoning_model(self, caplog):
        client = OpenAIClient(api_key="test")
        client._client = inner = _openai_inner()
        with caplog.at_level(logging.WARNING):
            await _complete(client, model="o3")
            await _complete(client, model="o3")
        assert "temperature" not in inner.responses.create.call_args.kwargs
        assert caplog.text.count("does not accept an explicit temperature") == 1

    @pytest.mark.asyncio
    async def test_no_warning_for_implicit_value(self, caplog):
        client = OpenAIClient(api_key="test")
        client._client = _openai_inner()
        with caplog.at_level(logging.WARNING):
            await _complete(client, model="gpt-5", temperature=1.0)
        assert "temperature" not in caplog.text

    @pytest.mark.asyncio
    async def test_responses_sends_for_other_models(self):
        client = OpenAIClient(api_key="test")
        client._client = inner = _openai_inner()
        await _complete(client, model="gpt-4.1-mini", temperature=0.3)
        assert inner.responses.create.call_args.kwargs["temperature"] == 0.3

    @pytest.mark.asyncio
    async def test_provider_kwargs_override(self):
        client = OpenAIClient(api_key="test")
        client._client = inner = _openai_inner()
        await _complete(
            client,
            model="gpt-5.1",
            provider_kwargs={"temperature": 0.0, "reasoning": {"effort": "none"}},
        )
        assert inner.responses.create.call_args.kwargs["temperature"] == 0.0

    @pytest.mark.asyncio
    async def test_chat_path_with_vendor_prefix(self):
        client = OpenAIClient(api_key="test", base_url="https://gateway.example/v1")
        client._client = inner = _openai_inner()
        await _complete(client, model="openai/o4-mini")
        assert "temperature" not in inner.chat.completions.create.call_args.kwargs

    @pytest.mark.asyncio
    async def test_batch_body_omits_for_reasoning_model(self):
        inner = MagicMock()
        inner.files.create = AsyncMock(return_value=SimpleNamespace(id="file-1"))
        inner.batches.create = AsyncMock(return_value=SimpleNamespace(id="batch-1"))
        client = OpenAIClient(api_key="test")
        client._client = inner
        reqs = [
            BatchRequest(
                custom_id=f"r{i}",
                messages=[{"role": "user", "content": "hi"}],
                model=model,
                temperature=0.2,
                max_tokens=10,
            )
            for i, model in enumerate(["o3", "gpt-4.1-mini"])
        ]
        await client.submit_batch(reqs)
        raw = inner.files.create.call_args.kwargs["file"][1].getvalue().decode()
        bodies = [json.loads(line)["body"] for line in raw.strip().splitlines()]
        assert "temperature" not in bodies[0]
        assert bodies[0]["max_completion_tokens"] == 10
        assert "max_tokens" not in bodies[0]
        assert bodies[1]["temperature"] == 0.2
        assert bodies[1]["max_tokens"] == 10


# -- OpenAI error paths -------------------------------------------------------


def _status_error(cls, status, headers=None):
    response = _http.Response(status, headers=headers or {}, request=_REQUEST)
    return cls("boom", response=response, body=None)


class TestOpenAIErrors:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("base_url", [None, "http://localhost:8080/v1"])
    async def test_rate_limit_with_retry_after(self, base_url):
        from openai import RateLimitError

        inner = _openai_inner()
        exc = _status_error(RateLimitError, 429, {"retry-after": "7"})
        inner.responses.create = AsyncMock(side_effect=exc)
        inner.chat.completions.create = AsyncMock(side_effect=exc)
        client = OpenAIClient(api_key="test", base_url=base_url)
        client._client = inner
        with pytest.raises(LLMAPIError) as info:
            await _complete(client)
        assert info.value.status_code == 429
        assert info.value.is_rate_limit is True
        assert info.value.retry_after == 7.0

    @pytest.mark.parametrize(
        ("headers", "expected"),
        [({"retry-after": "2.5"}, 2.5), ({"retry-after": "Wed, 21 Oct 2015"}, None), ({}, None)],
    )
    def test_retry_after_parsing(self, headers, expected):
        from openai import RateLimitError

        assert _retry_after(_status_error(RateLimitError, 429, headers)) == expected

    def test_retry_after_without_response(self):
        assert _retry_after(SimpleNamespace(response=None)) is None
        assert _retry_after(Exception("no response attr")) is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("base_url", [None, "http://localhost:8080/v1"])
    async def test_timeout(self, base_url):
        from openai import APITimeoutError

        inner = _openai_inner()
        exc = APITimeoutError(request=_REQUEST)
        inner.responses.create = AsyncMock(side_effect=exc)
        inner.chat.completions.create = AsyncMock(side_effect=exc)
        client = OpenAIClient(api_key="test", base_url=base_url)
        client._client = inner
        with pytest.raises(LLMAPIError) as info:
            await _complete(client)
        assert info.value.status_code == 408
        assert info.value.retryable is True

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("status", "retryable", "rate_limit"),
        [(500, True, False), (503, True, False), (400, False, False), (429, True, True)],
    )
    async def test_responses_api_error(self, status, retryable, rate_limit):
        """Generic APIError → LLMAPIError, including the 429 promotion."""
        from openai import APIStatusError

        inner = _openai_inner()
        inner.responses.create = AsyncMock(side_effect=_status_error(APIStatusError, status))
        client = OpenAIClient(api_key="test")
        client._client = inner
        with pytest.raises(LLMAPIError) as info:
            await _complete(client)
        assert info.value.status_code == status
        assert info.value.retryable is retryable
        assert info.value.is_rate_limit is rate_limit

    @pytest.mark.asyncio
    async def test_api_error_without_status(self):
        from openai import APIConnectionError

        inner = _openai_inner()
        inner.responses.create = AsyncMock(side_effect=APIConnectionError(request=_REQUEST))
        client = OpenAIClient(api_key="test")
        client._client = inner
        with pytest.raises(LLMAPIError) as info:
            await _complete(client)
        assert info.value.status_code is None
        assert info.value.is_rate_limit is False


# -- #207: output cut off at max_tokens ---------------------------------------


def _incomplete_reply(text, reason="max_output_tokens"):
    return SimpleNamespace(
        output_text=text,
        output=[],
        usage=None,
        status="incomplete",
        incomplete_details=SimpleNamespace(reason=reason),
    )


_JSON = {"type": "json_object"}


class TestOpenAITruncation:
    @pytest.mark.asyncio
    async def test_truncated_json_raises_non_retryable(self):
        client = OpenAIClient(api_key="test")
        client._client = _openai_inner(_incomplete_reply('{"f1": "cut o'))
        with pytest.raises(LLMAPIError, match="truncated at max_tokens=10") as info:
            await _complete(client, model="gpt-6-luna", response_format=_JSON)
        assert info.value.retryable is False
        assert "reasoning" in str(info.value)

    @pytest.mark.asyncio
    async def test_empty_output_when_reasoning_used_the_budget(self):
        client = OpenAIClient(api_key="test")
        client._client = _openai_inner(_incomplete_reply(""))
        with pytest.raises(LLMAPIError, match="truncated"):
            await _complete(client, model="gpt-6-luna", response_format=_JSON)

    @pytest.mark.asyncio
    async def test_complete_json_at_the_limit_is_kept(self):
        client = OpenAIClient(api_key="test")
        client._client = _openai_inner(_incomplete_reply('{"f1": "ok"}'))
        resp = await _complete(client, model="gpt-6-luna", response_format=_JSON)
        assert resp.content == '{"f1": "ok"}'

    @pytest.mark.asyncio
    async def test_free_text_is_kept(self):
        """No schema (a web_search() step): the cut-off text is kept, with a warning."""
        client = OpenAIClient(api_key="test")
        client._client = _openai_inner(_incomplete_reply("Acme was founded in"))
        resp = await _complete(client, model="gpt-6-luna")
        assert resp.content == "Acme was founded in"

    @pytest.mark.asyncio
    async def test_other_incomplete_reasons_pass_through(self):
        client = OpenAIClient(api_key="test")
        client._client = _openai_inner(_incomplete_reply("{", reason="content_filter"))
        resp = await _complete(client, model="gpt-6-luna", response_format=_JSON)
        assert resp.content == "{"


# -- response_format translation ---------------------------------------------


class TestTranslateResponseFormat:
    def test_json_object(self):
        assert _translate_response_format({"type": "json_object"}) == {"type": "json_object"}

    @pytest.mark.parametrize("fmt", [{"type": "text"}, {}, {"type": "unknown"}])
    def test_text_and_unknown(self, fmt):
        assert _translate_response_format(fmt) == {"type": "text"}

    def test_json_schema_defaults(self):
        out = _translate_response_format({"type": "json_schema", "json_schema": {}})
        assert out == {"type": "json_schema", "name": "response", "strict": True, "schema": {}}


# -- missing-SDK ImportError --------------------------------------------------


class TestMissingSDK:
    def test_anthropic(self, monkeypatch):
        from accrue.steps.providers.anthropic import AnthropicClient

        monkeypatch.setitem(sys.modules, "anthropic", None)
        with pytest.raises(ImportError, match=r"accrue\[anthropic\]"):
            AnthropicClient(api_key="test")._get_client()

    def test_google(self, monkeypatch):
        from accrue.steps.providers.google import GoogleClient

        monkeypatch.setitem(sys.modules, "google", None)
        monkeypatch.setitem(sys.modules, "google.genai", None)
        with pytest.raises(ImportError, match=r"accrue\[google\]"):
            GoogleClient(api_key="test")._get_client()

    def test_openai(self, monkeypatch):
        """openai is a base dependency, so there is no install hint: a plain ImportError."""
        monkeypatch.setitem(sys.modules, "openai", None)
        with pytest.raises(ImportError):
            OpenAIClient(api_key="test")._get_client()
