"""Temporary probe: Gemini 3 search grounding on a paid key. Prints status and shapes only."""

import asyncio
import json
import os
import subprocess
import sys

MODEL = "gemini-3.1-flash-lite"
QUESTION = (
    "Use Google Search. What was the closing value of the FTSE 100 index on the most "
    "recent trading day, and what date was that?"
)
SCHEMA = {
    "type": "object",
    "properties": {
        "close": {"type": "number"},
        "date": {"type": "string"},
        "direction": {"type": "string", "enum": ["up", "down", "flat", "unknown"]},
    },
    "required": ["close", "date", "direction"],
    "additionalProperties": False,
}


def err(exc):
    return f"{type(exc).__name__}: code={getattr(exc, 'code', None)} {str(exc)[:300]}"


def grounding(resp):
    meta = resp.candidates[0].grounding_metadata if resp.candidates else None
    chunks = getattr(meta, "grounding_chunks", None) or []
    queries = getattr(meta, "web_search_queries", None) or []
    return len(chunks), len(queries)


async def variant(client, types, name, i, model=MODEL, **cfg):
    try:
        resp = await client.aio.models.generate_content(
            model=model,
            contents=QUESTION,
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                max_output_tokens=600,
                **cfg,
            ),
        )
    except Exception as exc:
        print(f"{name} {i} ERROR {err(exc)}")
        return False
    chunks, queries = grounding(resp)
    schema_ok = None
    if "response_mime_type" in cfg:
        try:
            data = json.loads(resp.text or "")
            schema_ok = (
                isinstance(data, dict)
                and set(data) == set(SCHEMA["required"])
                and isinstance(data["close"], (int, float))
                and isinstance(data["date"], str)
                and data["direction"] in SCHEMA["properties"]["direction"]["enum"]
            )
        except ValueError:
            schema_ok = "NOT_JSON"
    print(f"{name} {i} chunks={chunks} queries={queries} schema_ok={schema_ok}")
    return schema_ok is True and chunks > 0


async def accrue_paths():
    from accrue import LLMStep, web_search
    from accrue.steps.base import StepContext

    ctx = StepContext(row={"index": "FTSE 100"}, fields={}, prior_results={})
    out = await web_search(
        "Most recent closing value of the {index} and its date?", model=MODEL, max_tokens=800
    )(ctx)
    srcs = out["sources"]
    print(
        f"WEB_SEARCH context={bool(out['__web_context'])} sources={len(srcs)} "
        f"types={sorted({type(s).__name__ for s in srcs})}"
    )
    step = LLMStep(
        "s",
        fields={
            "close": {"prompt": "Most recent closing value of the {index}", "type": "Number"},
            "close_date": {"prompt": "Date of that close (YYYY-MM-DD)", "type": "Date"},
            "rose": {"prompt": "Did it rise that day?", "type": "Boolean"},
        },
        model=MODEL,
        grounding=True,
        max_tokens=800,
    )
    for i in (1, 2, 3):
        res = await step.run(ctx)
        vals = res.values
        srcs = vals.get("sources") or []
        print(
            f"GROUNDING {i} types="
            + json.dumps({k: type(v).__name__ for k, v in vals.items() if k != "sources"})
            + f" sources={len(srcs)} source_keys={sorted(srcs[0]) if srcs else []}"
        )


async def main():
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    try:
        await accrue_paths()
    except Exception as exc:
        print(f"ACCRUE ERROR {err(exc)}")
    names = []
    async for m in await client.aio.models.list():
        if m.name and "gemini-3" in m.name:
            names.append(m.name.removeprefix("models/"))
    print("MODELS " + " ".join(sorted(names)))
    others = [n for n in names if "flash" in n and "lite" not in n and "image" not in n]
    other = sorted(others)[0] if others else None
    ok = []
    for model in [m for m in (other,) if m]:
        for i in (1, 2, 3):
            ok.append(
                await variant(
                    client,
                    types,
                    f"STRICT[{model}]",
                    i,
                    model=model,
                    response_mime_type="application/json",
                    response_json_schema=SCHEMA,
                )
            )
    print(f"STRICT RESULT {sum(ok)}/3")
    rc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-rs",
            "tests/integration/test_web_search_live.py",
            "-k",
            "gemini",
            "-p",
            "no:cacheprovider",
        ],
        capture_output=True,
        text=True,
    )
    for line in rc.stdout.strip().splitlines()[-4:]:
        print("LIVE_TEST " + line[:300])
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
