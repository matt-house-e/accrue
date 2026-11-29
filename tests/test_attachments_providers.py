"""PDF attachments on OpenAI (realtime and batch) and Gemini."""

from __future__ import annotations

import base64
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from accrue.core.config import EnrichmentConfig
from accrue.core.exceptions import StepError
from accrue.pipeline.pipeline import Pipeline
from accrue.steps.attachments import Document
from accrue.steps.llm import LLMStep
from accrue.steps.providers.anthropic import AnthropicClient
from accrue.steps.providers.base import BatchRequest, is_batch_capable
from accrue.steps.providers.google import GoogleClient
from accrue.steps.providers.limits import REQUEST_OVERHEAD_BYTES, estimate_request_bytes
from accrue.steps.providers.openai import OpenAIClient

ANSWER = '{"code": "K7"}'
PDF_A = b"%PDF-1.4 first document"
PDF_B = b"%PDF-1.4 second document"


def _b64(data: bytes) -> str:
    return base64.standard_b64encode(data).decode()


def _messages(*docs: Document) -> list[dict[str, Any]]:
    blocks: list[dict[str, Any]] = [
        {"type": "document", "media_type": d.media_type, "data": d.data, "title": d.title}
        for d in docs
    ]
    return [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": [*blocks, {"type": "text", "text": "Read it."}]},
    ]


TWO_DOCS = _messages(Document(PDF_A, title="a.pdf"), Document(PDF_B))


class FakeOpenAI:
    """OpenAI SDK stand-in.  Records what each endpoint is sent."""

    def __init__(self) -> None:
        self.responses_calls: list[dict[str, Any]] = []
        self.uploads: list[list[dict[str, Any]]] = []
        self.raw_uploads: list[bytes] = []
        self.responses = SimpleNamespace(create=self._respond)
        self.files = SimpleNamespace(create=self._upload, content=self._content)
        self.batches = SimpleNamespace(create=self._create_batch, retrieve=self._retrieve)

    async def _respond(self, **kwargs: Any) -> Any:
        self.responses_calls.append(kwargs)
        usage = SimpleNamespace(input_tokens=1, output_tokens=1, total_tokens=2)
        return SimpleNamespace(output_text=ANSWER, output=[], usage=usage)

    async def _upload(self, file: Any, purpose: str) -> Any:
        raw = file[1].read()
        self.raw_uploads.append(raw)
        self.uploads.append([json.loads(line) for line in raw.decode().splitlines()])
        return SimpleNamespace(id="file-1")

    async def _create_batch(self, **kwargs: Any) -> Any:
        assert kwargs["endpoint"] == "/v1/chat/completions"
        return SimpleNamespace(id=f"batch-{len(self.uploads)}")

    async def _retrieve(self, batch_id: str) -> Any:
        return SimpleNamespace(status="completed", output_file_id=batch_id, error_file_id=None)

    async def _content(self, file_id: str) -> Any:
        lines = self.uploads[int(file_id.split("-")[1]) - 1]
        body = {"choices": [{"message": {"content": ANSWER}}]}
        out = [
            {"custom_id": line["custom_id"], "response": {"status_code": 200, "body": body}}
            for line in lines
        ]
        return SimpleNamespace(text="\n".join(map(json.dumps, out)))


class FakeGoogle:
    """google-genai client stand-in."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []
        models = SimpleNamespace(generate_content=self._generate)
        self.aio = SimpleNamespace(models=models)
        self.reply = SimpleNamespace(text=ANSWER, usage_metadata=None)

    async def _generate(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return self.reply


@pytest.fixture
def openai() -> tuple[OpenAIClient, FakeOpenAI]:
    client, fake = OpenAIClient(api_key="k"), FakeOpenAI()
    client._client = fake
    return client, fake


@pytest.fixture
def google(monkeypatch) -> tuple[GoogleClient, FakeGoogle]:
    # google-genai is an extra that CI does not install.
    types = ModuleType("google.genai.types")
    types.GenerateContentConfig = lambda **kw: kw  # type: ignore[attr-defined]
    genai = ModuleType("google.genai")
    genai.types = types  # type: ignore[attr-defined]
    pkg = ModuleType("google")
    pkg.genai = genai  # type: ignore[attr-defined]
    for name, mod in (("google", pkg), ("google.genai", genai), ("google.genai.types", types)):
        monkeypatch.setitem(sys.modules, name, mod)
    client, fake = GoogleClient(api_key="k"), FakeGoogle()
    client._client = fake
    return client, fake


def _config(tmp_path: Path, **kwargs: Any) -> EnrichmentConfig:
    kwargs.setdefault("enable_caching", False)
    return EnrichmentConfig(enable_progress_bar=False, cache_dir=str(tmp_path / "cache"), **kwargs)


def _step(client: Any, model: str, **kwargs: Any) -> LLMStep:
    return LLMStep(
        "read",
        fields={"code": "The code in the document"},
        model=model,
        client=client,
        attachments="doc",
        **kwargs,
    )


async def _run(step: LLMStep, docs: list[Any], config: EnrichmentConfig, **kwargs: Any) -> Any:
    rows = [{"id": i, "doc": d} for i, d in enumerate(docs)]
    return await Pipeline([step]).run_async(rows, config=config, **kwargs)


# -- rendering ----------------------------------------------------------------


class TestOpenAIRealtime:
    async def _send(self, openai, messages):
        client, fake = openai
        await client.complete(messages=messages, model="gpt-6-luna", temperature=1.0, max_tokens=50)
        return fake.responses_calls[0]

    @pytest.mark.asyncio
    async def test_documents_become_input_file_parts_in_order(self, openai):
        call = await self._send(openai, TWO_DOCS)
        assert call["instructions"] == "sys"
        assert call["input"] == [
            {
                "role": "user",
                "content": [
                    {
                        "type": "input_file",
                        "filename": "a.pdf",
                        "file_data": f"data:application/pdf;base64,{_b64(PDF_A)}",
                    },
                    {
                        "type": "input_file",
                        "filename": "document-2.pdf",
                        "file_data": f"data:application/pdf;base64,{_b64(PDF_B)}",
                    },
                    {"type": "input_text", "text": "Read it."},
                ],
            }
        ]

    @pytest.mark.asyncio
    async def test_filename_gets_a_pdf_extension(self, openai):
        call = await self._send(openai, _messages(Document(PDF_A, title="Q3 report")))
        assert call["input"][0]["content"][0]["filename"] == "Q3 report.pdf"

    @pytest.mark.asyncio
    async def test_string_content_untouched(self, openai):
        call = await self._send(openai, [{"role": "user", "content": "plain"}])
        assert call["input"] == [{"role": "user", "content": "plain"}]


def _batch_request(messages, model="gpt-6-luna", cid="row-0") -> BatchRequest:
    return BatchRequest(
        custom_id=cid, messages=messages, model=model, temperature=1.0, max_tokens=50
    )


class TestOpenAIBatch:
    @pytest.mark.asyncio
    async def test_documents_become_chat_file_parts(self, openai):
        client, fake = openai
        await client.submit_batch([_batch_request(TWO_DOCS)])
        body = fake.uploads[0][0]["body"]
        assert body["messages"] == [
            {"role": "system", "content": "sys"},
            {
                "role": "user",
                "content": [
                    {
                        "type": "file",
                        "file": {
                            "filename": "a.pdf",
                            "file_data": f"data:application/pdf;base64,{_b64(PDF_A)}",
                        },
                    },
                    {
                        "type": "file",
                        "file": {
                            "filename": "document-2.pdf",
                            "file_data": f"data:application/pdf;base64,{_b64(PDF_B)}",
                        },
                    },
                    {"type": "text", "text": "Read it."},
                ],
            },
        ]

    @pytest.mark.asyncio
    async def test_unsupported_document_is_refused_before_upload(self, openai):
        client, fake = openai
        bad = _messages(Document(b"x", media_type="image/png", title="scan.png"))
        with pytest.raises(StepError, match="image/png"):
            await client.submit_batch([_batch_request(TWO_DOCS), _batch_request(bad, cid="b")])
        assert fake.uploads == []

    @pytest.mark.asyncio
    async def test_estimate_bounds_the_jsonl_line(self, openai):
        client, fake = openai
        messages = _messages(Document(PDF_A * 500, title="a.pdf"))
        await client.submit_batch([_batch_request(messages)])
        est = estimate_request_bytes(messages, model="gpt-6-luna", max_tokens=50)
        real = len(fake.raw_uploads[0])
        assert real <= est <= real + REQUEST_OVERHEAD_BYTES


class TestGemini:
    @pytest.mark.asyncio
    async def test_documents_become_inline_data(self, google):
        client, fake = google
        await client.complete(
            messages=TWO_DOCS, model="gemini-3.1-flash-lite", temperature=0.2, max_tokens=50
        )
        assert fake.calls[0]["contents"] == [
            {
                "role": "user",
                "parts": [
                    {"text": "Document: a.pdf"},
                    {"inline_data": {"mime_type": "application/pdf", "data": PDF_A}},
                    {"inline_data": {"mime_type": "application/pdf", "data": PDF_B}},
                    {"text": "Read it."},
                ],
            }
        ]
        assert fake.calls[0]["config"]["system_instruction"] == "sys"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("text,errors", [('{"code": "K', 1), (ANSWER, 0)])
    async def test_truncated_answer_is_not_sent_again(self, google, tmp_path, text, errors):
        client, fake = google
        fake.reply = SimpleNamespace(
            text=text,
            usage_metadata=None,
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value="MAX_TOKENS"))],
        )
        result = await _run(_step(client, "gemini-3.1-flash-lite"), [PDF_A], _config(tmp_path))
        assert len(fake.calls) == 1
        assert len(result.errors) == errors
        if errors:
            assert "truncated at max_tokens" in str(result.errors[0].error)

    @pytest.mark.asyncio
    async def test_truncated_answer_is_billed(self, google, tmp_path):
        client, fake = google
        fake.reply = SimpleNamespace(
            text='{"code": "K',
            usage_metadata=SimpleNamespace(prompt_token_count=50, candidates_token_count=5),
            candidates=[SimpleNamespace(finish_reason=SimpleNamespace(value="MAX_TOKENS"))],
        )
        result = await _run(_step(client, "gemini-3.1-flash-lite"), [PDF_A], _config(tmp_path))
        assert len(result.errors) == 1
        assert result.cost.total_tokens == 55

    def test_has_no_batch_path(self):
        assert not is_batch_capable(GoogleClient(api_key="k"))


# -- refusals -----------------------------------------------------------------


CHECKED = [("openai", "gpt-6-luna"), ("google", "gemini-3.1-flash-lite")]


def _sent(fake: Any) -> int:
    return len(fake.calls) if isinstance(fake, FakeGoogle) else len(fake.responses_calls)


class TestRefusals:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("provider,model", CHECKED)
    @pytest.mark.parametrize(
        "doc,reason",
        [
            (Document(b"x", media_type="text/csv", title="t.csv"), "'t.csv' has media type"),
            (Document(b"x", media_type="image/png"), "'attachment 1' has media type 'image/png'"),
            (b"", "is empty (0 bytes)"),
            ([PDF_A, Document(b"", title="e.pdf")], "'e.pdf' is empty (0 bytes)"),
        ],
    )
    async def test_row_fails_alone_before_the_call(
        self, provider, model, doc, reason, request, tmp_path
    ):
        client, fake = request.getfixturevalue(provider)
        result = await _run(_step(client, model), [PDF_A, doc], _config(tmp_path))
        assert [e.row_index for e in result.errors] == [1]
        msg = str(result.errors[0].error)
        assert "row 1" in msg and f"'{model}'" in msg and reason in msg
        assert _sent(fake) == 1
        assert [r["code"] for r in result.data] == ["K7", None]

    @pytest.mark.asyncio
    async def test_batch_row_fails_alone_before_submission(self, openai, tmp_path):
        client, fake = openai
        bad = Document(b"x", media_type="text/csv", title="t.csv")
        result = await _run(
            _step(client, "gpt-6-luna", batch=True), [PDF_A, bad, PDF_B], _config(tmp_path)
        )
        assert [line["custom_id"] for line in fake.uploads[0]] == ["row-0", "row-2"]
        assert fake.responses_calls == []  # no realtime retry either
        assert [e.row_index for e in result.errors] == [1]
        msg = str(result.errors[0].error)
        assert "row 1" in msg and "'gpt-6-luna'" in msg and "text/csv" in msg

    @pytest.mark.asyncio
    @pytest.mark.parametrize("batch", [False, True])
    async def test_text_only_openai_model(self, openai, tmp_path, batch):
        client, fake = openai
        step = _step(client, "gpt-4-0613", batch=batch)
        result = await _run(step, [PDF_A], _config(tmp_path))
        msg = str(result.errors[0].error)
        assert "row 0" in msg and "'gpt-4-0613'" in msg and "text input only" in msg
        assert fake.responses_calls == [] and fake.uploads == []

    @pytest.mark.parametrize(
        "model,text_only",
        [
            ("gpt-3.5-turbo", True),
            ("ft:gpt-3.5-turbo:org::id", True),
            ("gpt-4", True),
            ("gpt-4-32k", True),
            ("o3-mini", True),
            ("gpt-oss-120b", True),
            ("gpt-4-turbo", False),
            ("gpt-4.1-mini", False),
            ("gpt-4o-mini", False),
            ("o3", False),
            ("o4-mini", False),
            ("gpt-5-nano", False),
            ("gpt-6-luna", False),
        ],
    )
    def test_which_openai_models_are_text_only(self, model, text_only):
        problem = OpenAIClient(api_key="k")._document_problem(TWO_DOCS, model)
        assert (problem is not None) is text_only

    def test_gemini_speech_model(self):
        problem = GoogleClient(api_key="k")._document_problem(TWO_DOCS, "gemini-2.5-flash-tts")
        assert problem and "does not read documents" in problem

    @pytest.mark.asyncio
    @pytest.mark.parametrize("batch", [False, True])
    async def test_gateway_is_refused_even_for_a_batch_step(self, tmp_path, batch):
        client, fake = OpenAIClient(api_key="k", base_url="https://gw.example/v1"), FakeOpenAI()
        client._client = fake
        result = await _run(_step(client, "some-model", batch=batch), [PDF_A], _config(tmp_path))
        msg = str(result.errors[0].error)
        assert "row 0" in msg and "'some-model'" in msg and "https://gw.example/v1" in msg
        assert fake.uploads == []

    @pytest.mark.parametrize(
        "url,refused",
        [
            ("https://gw.example/v1", True),
            ("https://api.openai.com.example/v1", True),
            ("https://api.openai.com/v1", False),
            ("https://eu.api.openai.com/v1", False),
            ("", False),
        ],
    )
    def test_gateway_from_the_environment(self, monkeypatch, url, refused):
        monkeypatch.setenv("OPENAI_BASE_URL", url)
        problem = OpenAIClient(api_key="k")._document_problem(TWO_DOCS, "gpt-6-luna")
        assert (problem is not None) is refused

    def test_anthropic_is_not_checked(self):
        assert not hasattr(AnthropicClient, "_document_problem")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("provider,model", CHECKED)
    async def test_oversized_row_fails_alone(self, provider, model, request, tmp_path):
        client, fake = request.getfixturevalue(provider)
        client.max_request_bytes = 50_000
        result = await _run(_step(client, model), [PDF_A, b"x" * 40_000], _config(tmp_path))
        assert [e.row_index for e in result.errors] == [1]
        assert "limit of 0.05 MB (50,000 bytes)" in str(result.errors[0].error)
        assert _sent(fake) == 1

    @pytest.mark.asyncio
    async def test_batches_split_by_bytes(self, openai, tmp_path):
        client, fake = openai
        client.max_batch_bytes = 100_000
        step = _step(client, "gpt-6-luna", batch=True)
        result = await _run(step, [b"%PDF" * 7_500] * 3, _config(tmp_path))
        assert [len(u) for u in fake.uploads] == [2, 1]
        assert not result.errors


# -- unchanged behaviour ------------------------------------------------------


ALL = [*[(p, m, False) for p, m in CHECKED], ("openai", "gpt-6-luna", True)]


def _user_content(fake: Any, n: int = 0) -> Any:
    """What the fake was sent for request *n*, whichever endpoint it went to."""
    if isinstance(fake, FakeGoogle):
        return fake.calls[n]["contents"][0]["parts"]
    if fake.responses_calls:
        return fake.responses_calls[n]["input"][0]["content"]
    return [line for up in fake.uploads for line in up][n]["body"]["messages"][1]["content"]


def _requests(fake: Any) -> int:
    if isinstance(fake, FakeGoogle):
        return len(fake.calls)
    return len(fake.responses_calls) + sum(map(len, fake.uploads))


@pytest.mark.parametrize("provider,model,batch", ALL)
class TestEveryPath:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("cell", [None, "", [], float("nan")])
    async def test_empty_cell_sends_plain_text(
        self, provider, model, batch, cell, request, tmp_path
    ):
        client, fake = request.getfixturevalue(provider)
        result = await _run(_step(client, model, batch=batch), [cell], _config(tmp_path))
        assert not result.errors
        content = _user_content(fake)
        if provider == "google":
            assert [list(part) for part in content] == [["text"]]
        else:
            assert isinstance(content, str)

    @pytest.mark.asyncio
    async def test_missing_column_fails_before_the_call(
        self, provider, model, batch, request, tmp_path
    ):
        client, fake = request.getfixturevalue(provider)
        result = await Pipeline([_step(client, model, batch=batch)]).run_async(
            [{"id": 1}], config=_config(tmp_path)
        )
        assert "attachments column 'doc' is not in the row" in str(result.errors[0].error)
        assert _requests(fake) == 0

    @pytest.mark.asyncio
    async def test_strict_schema_goes_with_the_document(
        self, provider, model, batch, request, tmp_path
    ):
        client, fake = request.getfixturevalue(provider)
        step = _step(client, model, batch=batch, structured_outputs=True)
        result = await _run(step, [PDF_A], _config(tmp_path))
        assert result.data[0]["code"] == "K7"
        if provider == "google":
            schema = fake.calls[0]["config"]["response_json_schema"]
        elif batch:
            fmt = fake.uploads[0][0]["body"]["response_format"]
            assert fmt["json_schema"]["strict"] is True
            schema = fmt["json_schema"]["schema"]
        else:
            fmt = fake.responses_calls[0]["text"]["format"]
            assert fmt["strict"] is True
            schema = fmt["schema"]
        assert list(schema["properties"]) == ["code"]
        assert len(_user_content(fake)) == 2

    @pytest.mark.asyncio
    async def test_cache_is_keyed_on_the_bytes(self, provider, model, batch, request, tmp_path):
        client, fake = request.getfixturevalue(provider)
        config = _config(tmp_path, enable_caching=True)
        path, copy = tmp_path / "a.pdf", tmp_path / "copy.pdf"
        path.write_bytes(PDF_A)
        copy.write_bytes(PDF_A)

        await _run(_step(client, model, batch=batch), [str(path)], config)
        assert _requests(fake) == 1
        # Same bytes under another name: a hit.
        result = await _run(_step(client, model, batch=batch), [str(copy)], config)
        assert _requests(fake) == 1
        assert result.data[0]["code"] == "K7"
        # Edited in place: a miss.
        path.write_bytes(PDF_B)
        await _run(_step(client, model, batch=batch), [str(path)], config)
        assert _requests(fake) == 2

    @pytest.mark.asyncio
    async def test_no_document_bytes_in_the_run_log(
        self, provider, model, batch, request, tmp_path
    ):
        client, fake = request.getfixturevalue(provider)
        log = tmp_path / "runs"
        log.mkdir()
        await _run(
            _step(client, model, batch=batch),
            [Document(PDF_A, title="a.pdf")],
            _config(tmp_path),
            run_log=log / "run.jsonl",
            capture="prompts",
        )
        assert _requests(fake) == 1
        text = "\n".join(p.read_text(encoding="utf-8") for p in log.rglob("*") if p.is_file())
        assert text
        assert _b64(PDF_A) not in text and PDF_A.decode() not in text
        if not batch:  # the batch path records no prompts
            assert Document(PDF_A).sha256 in text

    @pytest.mark.asyncio
    async def test_internal_fields_are_unchanged(self, provider, model, batch, request, tmp_path):
        """A __ field from an earlier step reaches the prompt and not the output."""
        from accrue import FunctionStep

        client, fake = request.getfixturevalue(provider)
        before = FunctionStep("before", fn=lambda ctx: {"__note": "hidden"}, fields=["__note"])
        read = _step(client, model, batch=batch, depends_on=["before"])
        result = await Pipeline([before, read]).run_async(
            [{"id": 1, "doc": PDF_A}], config=_config(tmp_path)
        )
        assert not result.errors
        assert "hidden" in _user_content(fake)[-1]["text"]
        assert "__note" not in result.data[0]
