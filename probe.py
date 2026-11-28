"""Throwaway live check for PDF attachments."""

import asyncio
import os

from accrue import Document, EnrichmentConfig, LLMStep, Pipeline
from accrue.providers import GoogleClient, OpenAIClient
from accrue.steps.base import StepContext
from accrue.steps.providers.base import BatchRequest
from accrue.steps.providers.openai import _chat_content

WANT = "ZX-4821"


def make_pdf(text: str) -> bytes:
    stream = b"BT /F1 24 Tf 72 700 Td (" + text.encode() + b") Tj ET"
    objs = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        b"/Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>\nstream\n%s\nendstream" % (len(stream), stream),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = b"%PDF-1.4\n", []
    for i, obj in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n%s\nendobj\n" % (i, obj)
    xref = len(out)
    out += b"xref\n0 6\n0000000000 65535 f \n" + b"".join(b"%010d 00000 n \n" % o for o in offsets)
    return out + b"trailer << /Size 6 /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % xref


DOC = Document(make_pdf(f"Reference code: {WANT}"), title="probe.pdf")
CONFIG = EnrichmentConfig(enable_caching=False, enable_progress_bar=False, max_retries=0)
ROW = {"id": 1, "doc": DOC}


def step(client, model, pk):
    return LLMStep(
        "read",
        fields={"reference_code": "The reference code printed in the attached document"},
        model=model,
        client=client,
        attachments="doc",
        structured_outputs=True,
        max_tokens=64,
        max_retries=0,
        temperature=1.0,
        provider_kwargs=pk,
    )


async def realtime(name, client, model, pk):
    try:
        r = await Pipeline([step(client, model, pk)]).run_async([ROW], config=CONFIG)
        if r.errors:
            print(f"{name}: ERROR {str(r.errors[0].error)[:600]}")
            return
        got = r.data[0]["reference_code"]
        u = r.cost
        print(
            f"{name}: value={got!r} correct={got == WANT} in={u.total_prompt_tokens} "
            f"out={u.total_completion_tokens}"
        )
    except Exception as exc:
        print(f"{name}: EXCEPTION {type(exc).__name__} {str(exc)[:600]}")


async def batch():
    client = OpenAIClient()
    s = step(client, "gpt-6-luna", {"reasoning_effort": "none"})
    messages, kw = s.build_messages(StepContext(row=ROW, fields=s._field_specs, prior_results={}))
    sdk = client._get_client()
    # The same body the batch line carries, sent once to the same endpoint.
    try:
        c = await sdk.chat.completions.create(
            model=kw["model"],
            messages=[{**m, "content": _chat_content(m["content"])} for m in messages],
            max_completion_tokens=64,
            response_format=kw["response_format"],
            reasoning_effort="none",
        )
        text = c.choices[0].message.content
        print(
            f"openai chat (batch body): value={text!r} correct={WANT in (text or '')} "
            f"in={c.usage.prompt_tokens} out={c.usage.completion_tokens}"
        )
    except Exception as exc:
        print(f"openai chat: EXCEPTION {type(exc).__name__} {str(exc)[:600]}")
    try:
        req = BatchRequest(custom_id="row-0", messages=messages, **kw)
        bid = await client.submit_batch([req])
        print("openai batch: submitted")
        for _ in range(60):
            b = await sdk.batches.retrieve(bid)
            if b.status != "validating":
                break
            await asyncio.sleep(5)
        errs = [e.message for e in (b.errors.data if b.errors else [])]
        print(
            f"openai batch: after validation status={b.status} counts={b.request_counts} "
            f"errors={errs}"
        )
        if b.status in ("validating", "in_progress", "finalizing"):
            await client.cancel_batch(bid)
        for _ in range(36):
            b = await sdk.batches.retrieve(bid)
            if b.status in ("cancelled", "completed", "failed", "expired"):
                break
            await asyncio.sleep(5)
        print(f"openai batch: final status={b.status}")
        if b.output_file_id:
            res = await client._download_batch_results(b, bid)
            print(
                f"openai batch: value={[r.content for r in res.responses.values()]} "
                f"errors={res.errors}"
            )
            await sdk.files.delete(b.output_file_id)
        await sdk.files.delete(b.input_file_id)
    except Exception as exc:
        print(f"openai batch: EXCEPTION {type(exc).__name__} {str(exc)[:600]}")


async def main():
    if not os.environ.get("ONLY") or os.environ["ONLY"] == "google":
        await realtime(
            "gemini realtime",
            GoogleClient(),
            "gemini-3.1-flash-lite",
            {"thinking_config": {"thinking_level": "minimal"}},
        )
    if not os.environ.get("ONLY"):
        await realtime(
            "openai realtime", OpenAIClient(), "gpt-6-luna", {"reasoning": {"effort": "none"}}
        )
        await batch()


if __name__ == "__main__" and os.environ.get("GITHUB_ACTIONS") == "true":
    asyncio.run(main())
