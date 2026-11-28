"""Temporary probe: what accrue's grounded Gemini request really does. Shapes only."""

import asyncio
import datetime as dt
import json
import logging

from accrue import LLMStep
from accrue.steps.base import StepContext
from accrue.steps.providers.google import GoogleClient

logging.disable(logging.CRITICAL)
MODEL = "gemini-3.1-flash-lite"
SEARCH_LINE = "Search the web with Google Search before answering."


def step_for(client, variant):
    return LLMStep(
        "s",
        fields={
            "close": {"prompt": "Most recent FTSE 100 closing value", "type": "Number"},
            "close_date": {"prompt": "Date of that close (YYYY-MM-DD)", "type": "Date"},
            "rose": {"prompt": "Did it rise that day?", "type": "Boolean"},
        },
        model=MODEL,
        client=client,
        grounding=True,
        max_tokens=1500,
        max_retries=0,
    )


async def one(variant, i):
    client = GoogleClient()
    real = client._get_client().aio.models
    original = real.generate_content

    async def spy(*, model, contents, config):
        update = {}
        if "line" in variant:
            update["system_instruction"] = f"{config.system_instruction}\n{SEARCH_LINE}"
        if "json" in variant:
            update["response_mime_type"] = "application/json"
        if "schema" in variant:
            update["response_mime_type"] = "application/json"
            update["response_json_schema"] = {
                "type": "object",
                "properties": {
                    "close": {"type": "number"},
                    "close_date": {"type": "string"},
                    "rose": {"type": "boolean"},
                },
                "required": ["close", "close_date", "rose"],
            }
        resp = await original(
            model=model, contents=contents, config=config.model_copy(update=update)
        )
        cand = resp.candidates[0] if resp.candidates else None
        meta = getattr(cand, "grounding_metadata", None)
        usage = resp.usage_metadata
        fresh = None
        try:
            text = (resp.text or "").strip().removeprefix("```json").removesuffix("```")
            day = dt.date.fromisoformat(str(json.loads(text)["close_date"])[:10])
            fresh = (dt.date.today() - day).days <= 7
        except Exception as exc:
            fresh = type(exc).__name__
        print(
            f"DIAG {variant} {i} meta={meta is not None} "
            f"queries={len(getattr(meta, 'web_search_queries', None) or [])} "
            f"chunks={len(getattr(meta, 'grounding_chunks', None) or [])} "
            f"tool_tokens={getattr(usage, 'tool_use_prompt_token_count', None)} fresh={fresh}",
            flush=True,
        )
        return resp

    real.generate_content = spy
    try:
        values = (await step_for(client, variant).run(StepContext({"i": 1}, {}, {}))).values
        types = {k: type(v).__name__ for k, v in values.items() if k != "sources"}
        print(f"STEP {variant} {i} types={types} sources={len(values.get('sources') or [])}")
    except Exception as exc:
        print(f"STEP {variant} {i} ERROR {type(exc).__name__} {str(exc)[:200]}")


async def main():
    for variant in ("text", "json", "schema", "text+line", "json+line", "schema+line"):
        for i in (1, 2, 3):
            await one(variant, i)


asyncio.run(main())
