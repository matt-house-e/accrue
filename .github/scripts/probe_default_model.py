# ruff: noqa: E501
"""Temporary probe for #207: the gpt-6-luna default, realtime and batch. Do not merge."""

import asyncio
import json

from openai import AsyncOpenAI

from accrue import EnrichmentConfig, LLMStep, Pipeline
from accrue.steps.providers.base import BatchRequest
from accrue.steps.providers.openai import OpenAIClient

MODEL = LLMStep("x", fields=["a"]).model
print("default model:", MODEL)

SCHEMA = {
    "type": "json_schema",
    "json_schema": {
        "name": "r",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {"sector": {"type": "string", "enum": ["software", "retail", "other"]}},
            "required": ["sector"],
            "additionalProperties": False,
        },
    },
}
MSGS = [
    {"role": "system", "content": "Classify the company's sector. Reply in JSON."},
    {"role": "user", "content": "Company: a shop selling shoes online."},
]


def err(exc):
    return f"{type(exc).__name__} status={getattr(exc, 'status_code', None)} msg={str(exc)[:300]}"


async def raw_checks():
    c = AsyncOpenAI(max_retries=0)
    # 1. Responses API, strict schema, no temperature (what accrue sends).
    for effort in (None, "low"):
        kw = dict(
            model=MODEL,
            instructions=MSGS[0]["content"],
            input=[MSGS[1]],
            max_output_tokens=1500,
            text={
                "format": {
                    "type": "json_schema",
                    **{k: v for k, v in SCHEMA["json_schema"].items()},
                }
            },
        )
        if effort:
            kw["reasoning"] = {"effort": effort}
        try:
            r = await c.responses.create(**kw)
            u = r.usage
            print(
                f"responses effort={effort or 'default'}: status={r.status} text={r.output_text!r} "
                f"in={u.input_tokens} out={u.output_tokens} "
                f"reasoning={getattr(u.output_tokens_details, 'reasoning_tokens', None)}"
            )
        except Exception as exc:
            print("responses FAILED:", err(exc))
    # 2. temperature should be rejected (accrue's gate drops it).
    try:
        await c.responses.create(model=MODEL, input="hi", max_output_tokens=16, temperature=0.2)
        print("temperature=0.2: ACCEPTED")
    except Exception as exc:
        print("temperature=0.2:", err(exc))
    # 3. max_tokens vs max_completion_tokens on Chat Completions (batch body shape).
    for key in ("max_tokens", "max_completion_tokens"):
        try:
            r = await c.chat.completions.create(
                model=MODEL, messages=MSGS, response_format=SCHEMA, **{key: 1500}
            )
            print(
                f"chat {key}: ok finish={r.choices[0].finish_reason} text={r.choices[0].message.content!r} "
                f"out={r.usage.completion_tokens}"
            )
        except Exception as exc:
            print(f"chat {key}:", err(exc))
    # 4. Truncation: a tiny budget should come back incomplete.
    try:
        r = await c.responses.create(
            model=MODEL,
            instructions=MSGS[0]["content"],
            input=[MSGS[1]],
            max_output_tokens=16,
            text={"format": {"type": "json_schema", **SCHEMA["json_schema"]}},
        )
        print(
            f"tiny budget: status={r.status} reason={getattr(r.incomplete_details, 'reason', None)} "
            f"text={r.output_text!r}"
        )
    except Exception as exc:
        print("tiny budget:", err(exc))


def pipeline_check():
    step = LLMStep(
        "classify",
        fields={"sector": {"prompt": "Sector", "enum": ["software", "retail", "other"]}},
        max_tokens=1500,
    )
    res = Pipeline([step]).run(
        [{"company": "a shop selling shoes online"}, {"company": "a payroll SaaS"}],
        config=EnrichmentConfig(enable_caching=False),
    )
    print("pipeline values:", res.data.to_dict("records") if hasattr(res, "data") else res)
    print("pipeline errors:", [str(e)[:200] for e in getattr(res, "errors", [])])
    print("pipeline cost:", getattr(res, "cost", None))


async def batch_check():
    client = OpenAIClient()
    req = BatchRequest(
        custom_id="r0",
        model=MODEL,
        messages=MSGS,
        temperature=0.2,
        max_tokens=1500,
        response_format=SCHEMA,
    )
    try:
        bid = await client.submit_batch([req])
    except Exception as exc:
        print("batch submit FAILED:", err(exc))
        return
    raw = client._get_client()
    status = None
    for _ in range(30):
        b = await raw.batches.retrieve(bid)
        status = b.status
        if status != "validating":
            break
        await asyncio.sleep(5)
    print("batch status after validation:", status)
    if getattr(b, "errors", None):
        print(
            "batch errors:",
            json.dumps(b.errors.model_dump() if hasattr(b.errors, "model_dump") else str(b.errors))[
                :500
            ],
        )
    await client.cancel_batch(bid)
    b = await raw.batches.retrieve(bid)
    print("batch status after cancel:", b.status)


asyncio.run(raw_checks())
pipeline_check()
asyncio.run(batch_check())
