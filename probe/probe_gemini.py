"""Temporary probe: Gemini 3 search grounding on a paid key. Prints status and shapes only."""

import asyncio
import json
import os
import subprocess
import sys

MODEL = "gemini-3.1-flash-lite"
SCHEMA = {
    "type": "object",
    "properties": {
        "latest_version": {"type": "string"},
        "release_year": {"type": "integer"},
        "channel": {"type": "string", "enum": ["stable", "beta", "unknown"]},
    },
    "required": ["latest_version", "release_year", "channel"],
    "additionalProperties": False,
}


def err(exc):
    return f"{type(exc).__name__}: code={getattr(exc, 'code', None)} {str(exc)[:400]}"


async def raw_search(client, types):
    resp = await client.aio.models.generate_content(
        model=MODEL,
        contents="In one sentence: latest stable Python release?",
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())], max_output_tokens=200
        ),
    )
    meta = resp.candidates[0].grounding_metadata if resp.candidates else None
    chunks = getattr(meta, "grounding_chunks", None) or []
    print(f"RAW OK text={bool(resp.text)} chunks={len(chunks)}")


async def strict(client, types, i):
    try:
        resp = await client.aio.models.generate_content(
            model=MODEL,
            contents="Search the web: what is the latest stable release of Python?",
            config=types.GenerateContentConfig(
                tools=[types.Tool(google_search=types.GoogleSearch())],
                response_mime_type="application/json",
                response_json_schema=SCHEMA,
                max_output_tokens=500,
            ),
        )
    except Exception as exc:
        print(f"STRICT {i} ERROR {err(exc)}")
        return False
    meta = resp.candidates[0].grounding_metadata if resp.candidates else None
    chunks = getattr(meta, "grounding_chunks", None) or []
    try:
        data = json.loads(resp.text or "")
    except ValueError:
        print(f"STRICT {i} NOT_JSON chunks={len(chunks)}")
        return False
    ok = (
        isinstance(data, dict)
        and set(data) == set(SCHEMA["required"])
        and isinstance(data["latest_version"], str)
        and isinstance(data["release_year"], int)
        and data["channel"] in ("stable", "beta", "unknown")
    )
    print(f"STRICT {i} json=True schema_ok={ok} keys={sorted(data)} chunks={len(chunks)}")
    return ok and bool(chunks)


async def accrue_paths():
    from accrue import LLMStep, web_search
    from accrue.steps.base import StepContext

    ctx = StepContext(row={"topic": "Python"}, fields={}, prior_results={})
    out = await web_search("Latest stable release of {topic}?", model=MODEL, max_tokens=800)(ctx)
    srcs = out["sources"]
    print(
        f"WEB_SEARCH context={bool(out['__web_context'])} sources={len(srcs)} "
        f"types={sorted({type(s).__name__ for s in srcs})}"
    )
    step = LLMStep(
        "s",
        fields={
            "latest_version": {"prompt": "Latest stable {topic} version", "type": "String"},
            "release_year": {"prompt": "Year it was released", "type": "Number"},
            "is_lts": {"prompt": "Is it a long-term support release?", "type": "Boolean"},
        },
        model=MODEL,
        grounding=True,
        max_tokens=800,
    )
    res = await step.run(ctx)
    vals = res.values
    print(
        "GROUNDING types="
        + json.dumps({k: type(v).__name__ for k, v in vals.items() if k != "sources"})
        + f" sources={len(vals.get('sources') or [])}"
        + f" source_keys={sorted((vals.get('sources') or [{}])[0])}"
        + f" usage_in={getattr(res.usage, 'prompt_tokens', None)}"
    )


async def main():
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=os.environ["GOOGLE_API_KEY"])
    try:
        await raw_search(client, types)
    except Exception as exc:
        print(f"RAW ERROR {err(exc)}")
        return 1
    try:
        await accrue_paths()
    except Exception as exc:
        print(f"ACCRUE ERROR {err(exc)}")
    results = [await strict(client, types, i) for i in range(1, 4)]
    print(f"STRICT RESULT {sum(results)}/3")
    rc = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "tests/integration/test_web_search_live.py",
            "-k",
            "gemini",
            "-p",
            "no:cacheprovider",
        ],
        capture_output=True,
        text=True,
    )
    print("LIVE_TEST " + (rc.stdout.strip().splitlines() or ["?"])[-1])
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
