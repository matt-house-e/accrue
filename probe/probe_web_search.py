"""Temporary probe: one tiny real call per provider. Prints only shapes, never content or keys."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import sys

from accrue import LLMStep, Pipeline, web_search
from accrue.steps.base import StepContext

logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")

ROW = {"topic": "the Python programming language"}
QUERY = "In one sentence, what is the latest stable release of {topic}? Cite one source."


def shape(d: dict) -> dict:
    return {k: type(v).__name__ for k, v in d.items()}


def short(exc: BaseException) -> str:
    return f"{type(exc).__name__}: {str(exc)[:300]}"


async def probe_web_search(label: str, **kw) -> None:
    try:
        fn = web_search(QUERY, max_tokens=1500, **kw)
        out = await fn(StepContext(row=ROW, fields={}, prior_results={}))
        ok = bool(out["__web_context"])
        print(
            f"[{label}] web_search status={'ok' if ok else 'degraded'} "
            f"sources={len(out['sources'])} fields={shape(out)} "
            f"text_chars={len(out['__web_context'])}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[{label}] web_search ERROR {short(exc)}")


def probe_grounding(label: str, model: str, **kw) -> None:
    try:
        step = LLMStep(
            "g",
            fields={
                "latest_release": "Latest stable release version string",
                "release_year": {"prompt": "Year of that release", "type": "Number"},
            },
            model=model,
            grounding={"max_searches": 1} if model.startswith("claude-") else True,
            max_tokens=1500,
            **kw,
        )
        res = Pipeline([step]).run([ROW])
        row = res.data.iloc[0].to_dict() if hasattr(res, "data") else {}
        errs = getattr(res, "errors", None)
        srcs = row.get("sources")
        print(
            f"[{label}] grounding model={model} strict={step._use_structured_outputs} "
            f"fields={shape(row)} sources={len(srcs) if isinstance(srcs, list) else srcs!r} "
            f"errors={len(errs) if errs else 0}"
        )
        if errs:
            for e in errs[:2]:
                print(f"[{label}]   error: {str(e)[:300]}")
    except Exception as exc:  # noqa: BLE001
        print(f"[{label}] grounding ERROR {short(exc)}")


def probe_anthropic_strict_with_search() -> None:
    import anthropic

    client = anthropic.Anthropic()
    schema = {
        "type": "object",
        "properties": {"latest_release": {"type": "string"}},
        "required": ["latest_release"],
        "additionalProperties": False,
    }
    try:
        r = client.messages.create(
            model="claude-haiku-5-5",
            max_tokens=1500,
            messages=[{"role": "user", "content": QUERY.format(**ROW)}],
            tools=[{"type": "web_search_20250305", "name": "web_search", "max_uses": 1}],
            output_config={"format": {"type": "json_schema", "schema": schema}},
        )
        types = [b.type for b in r.content]
        text = "".join(b.text for b in r.content if b.type == "text")
        cites = sum(len(getattr(b, "citations", None) or []) for b in r.content if b.type == "text")
        try:
            parsed = json.loads(text)
            valid = isinstance(parsed, dict) and set(parsed) == {"latest_release"}
        except Exception:  # noqa: BLE001
            valid = False
        print(
            f"[anthropic-raw] strict+search status=200 stop={r.stop_reason} blocks={types} "
            f"valid_json={valid} citations={cites}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[anthropic-raw] strict+search ERROR {short(exc)}")


def main() -> None:
    which = sys.argv[1:] or ["anthropic", "google", "openai"]
    print(
        "keys present:",
        {
            k: bool(os.environ.get(k))
            for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY")
        },
    )
    if "anthropic" in which:
        asyncio.run(probe_web_search("anthropic", model="claude-haiku-5-5", max_searches=1))
        probe_anthropic_strict_with_search()
        probe_grounding("anthropic", "claude-haiku-5-5")
    if "google" in which:
        asyncio.run(probe_web_search("google", model="gemini-3.1-flash-lite"))
        asyncio.run(probe_web_search("google", model="gemini-2.5-flash-lite"))
        probe_grounding("google", "gemini-3.1-flash-lite")
        probe_grounding("google", "gemini-2.5-flash-lite")
    if "openai" in which:
        asyncio.run(probe_web_search("openai-default"))
        asyncio.run(probe_web_search("openai", model="gpt-6-luna"))
        probe_grounding("openai", "gpt-4.1-mini")


if __name__ == "__main__":
    main()
