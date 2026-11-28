"""Attachments end to end: each provider reads a code out of a generated PDF."""

from __future__ import annotations

import os

import pytest

from accrue import Document, EnrichmentConfig, LLMStep, Pipeline

CODE = "ZX-4821"

PROVIDERS = [
    pytest.param("claude-haiku-5-5", "ANTHROPIC_API_KEY", {}, id="anthropic"),
    pytest.param("gpt-6-luna", "OPENAI_API_KEY", {"reasoning": {"effort": "none"}}, id="openai"),
    pytest.param("gemini-3.1-flash-lite", "GOOGLE_API_KEY", {}, id="google"),
]


def make_pdf(text: str) -> bytes:
    """A one-page PDF with one line of text."""
    stream = b"BT /F1 24 Tf 72 700 Td (" + text.encode() + b") Tj ET"
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objects, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, obj)
    xref = b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + xref + b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % len(out)


def _run(model: str, provider_kwargs: dict, batch: bool) -> str:
    step = LLMStep(
        "read",
        fields={"reference_code": "The reference code printed in the attached document"},
        model=model,
        attachments="doc",
        structured_outputs=True,
        batch=batch,
        max_tokens=256,
        provider_kwargs=provider_kwargs,
    )
    document = Document(make_pdf(f"Reference code: {CODE}"), title="code.pdf")
    config = EnrichmentConfig(
        enable_caching=False, enable_progress_bar=False, batch_poll_interval=15
    )
    result = Pipeline([step]).run([{"id": 1, "doc": document}], config=config)
    assert not result.errors
    return result.data[0]["reference_code"]


@pytest.mark.integration
@pytest.mark.parametrize("model,key,provider_kwargs", PROVIDERS)
def test_realtime(model, key, provider_kwargs):
    if not os.environ.get(key):
        pytest.skip(f"{key} not set")
    assert _run(model, provider_kwargs, batch=False) == CODE


@pytest.mark.integration
@pytest.mark.skipif(not os.environ.get("OPENAI_API_KEY"), reason="OPENAI_API_KEY not set")
def test_openai_batch():
    """Waits for the batch, which can take up to 24 hours."""
    assert _run("gpt-6-luna", {"reasoning_effort": "none"}, batch=True) == CODE
