"""Temporary probe: one tiny real call per provider. Prints only shapes, never content or keys."""

from __future__ import annotations

import asyncio
import json
import logging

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
        row = dict(res.data[0]) if res.data else {}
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


async def probe_openai_raw() -> None:
    from accrue.providers import OpenAIClient

    c = OpenAIClient()
    inner = c._get_client()
    orig = inner.responses.create
    seen = {}

    async def spy(**kw):
        r = await orig(**kw)
        seen["types"] = [getattr(i, "type", None) for i in r.output]
        seen["annotations"] = sum(
            len(getattr(p, "annotations", None) or [])
            for i in r.output
            for p in (getattr(i, "content", None) or [])
        )
        seen["action_sources"] = sum(
            len(getattr(getattr(i, "action", None), "sources", None) or [])
            for i in r.output
            if getattr(i, "type", None) == "web_search_call"
        )
        return r

    inner.responses.create = spy
    schema = {
        "type": "object",
        "properties": {"latest_release": {"type": "string"}},
        "required": ["latest_release"],
        "additionalProperties": False,
    }
    try:
        r = await c.complete(
            messages=[{"role": "user", "content": QUERY.format(**ROW)}],
            model="gpt-4.1-mini",
            temperature=1.0,
            max_tokens=600,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "r", "schema": schema, "strict": True},
            },
            tools=[{"type": "web_search"}],
        )
        try:
            valid = set(json.loads(r.content)) == {"latest_release"}
        except Exception:  # noqa: BLE001
            valid = False
        print(
            f"[openai-raw] strict+search ok valid_json={valid} "
            f"citations={len(r.citations)} diag={seen}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[openai-raw] strict+search ERROR {short(exc)} diag={seen}")


def main() -> None:
    asyncio.run(probe_openai_raw())


if __name__ == "__main__":
    main()
