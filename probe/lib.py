# ruff: noqa
"""Throwaway probe: capture accrue's wire bodies, replay them with one change at a time."""

import asyncio, copy, json, os, sys
import httpx2 as httpx
from google import genai  # noqa: F401
from accrue import LLMStep, web_search
from accrue.steps.base import StepContext
from accrue.steps.providers.google import GoogleClient

KEY = os.environ.get("GOOGLE_API_KEY", "fake")
LIMIT = int(os.environ.get("CALL_LIMIT", "0"))
calls = 0
QS = {
    "pypi": (
        {"package": "google-genai"},
        {"version": "The latest stable version of this package on PyPI"},
        "What is the latest stable version of the {package} package on PyPI?",
    ),
    "ftse": (
        {"index": "FTSE 100"},
        {
            "close": {
                "prompt": "The index's closing level on its most recent trading day",
                "type": "Number",
            },
            "date": "Date of that close",
        },
        "What was the {index} closing level on its most recent trading day?",
    ),
    "weather": (
        {"city": "Leeds"},
        {"weather": "Today's weather in this city", "date": "Today's date"},
        "What is the weather in {city} today?",
    ),
    "pypi2": (
        {"package": "anthropic"},
        {"version": "The latest stable version of this package on PyPI"},
        "What is the latest stable version of the {package} package on PyPI?",
    ),
}


async def capture(kind, q, model="gemini-3.1-flash-lite", **kw):
    row, fields, query = QS[q]
    got = []

    def handler(req):
        got.append(json.loads(req.content))
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})

    client = GoogleClient(
        api_key="fake", http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler))
    )
    ctx = StepContext(row=row, fields={}, prior_results={})
    try:
        if kind == "step":
            step = LLMStep(
                "s",
                fields=fields,
                model=model,
                client=client,
                grounding=True,
                max_tokens=600,
                max_retries=0,
                **kw,
            )
            await step.run(ctx)
        else:
            await web_search(query, model=model, client=client, max_tokens=600)(ctx)
    except Exception:
        if not got:
            raise
    return got[0]


def summarise(d):
    c = (d.get("candidates") or [{}])[0]
    gm = c.get("groundingMetadata") or {}
    parts = (c.get("content") or {}).get("parts") or []
    txt = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    return {
        "finish": c.get("finishReason"),
        "gm_keys": sorted(gm) if "groundingMetadata" in c else None,
        "q": gm.get("webSearchQueries"),
        "chunks": len(gm.get("groundingChunks") or []),
        "supports": len(gm.get("groundingSupports") or []),
        "parts": [sorted(k for k in p if k != "thoughtSignature") for p in parts],
        "tools": [p[k] for p in parts for k in ("toolCall",) if k in p],
        "cand_keys": sorted(c),
        "usage": {
            k: v for k, v in (d.get("usageMetadata") or {}).items() if not k.endswith("Details")
        },
        "txt": txt[:160],
    }


async def post(model, body):
    global calls
    if calls >= LIMIT:
        sys.exit("CALL LIMIT")
    calls += 1
    async with httpx.AsyncClient(timeout=90) as c:
        r = await c.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": KEY},
            json=body,
        )
    if r.status_code != 200:
        return {"http": r.status_code, "err": r.text[:300].replace(KEY, "***")}
    return summarise(r.json())


async def through_accrue(q, model, **kw):
    """A real LLMStep call: what came back on the wire against what accrue returned."""
    global calls
    if calls >= LIMIT:
        sys.exit("CALL LIMIT")
    calls += 1
    wire = []

    async def hook(resp):
        await resp.aread()
        wire.append(summarise(resp.json()))

    row, fields, _ = QS[q]
    client = GoogleClient(
        api_key=KEY, http_client=httpx.AsyncClient(timeout=90, event_hooks={"response": [hook]})
    )
    step = LLMStep(
        "s",
        fields=fields,
        model=model,
        client=client,
        grounding=True,
        max_tokens=600,
        max_retries=0,
        **kw,
    )
    try:
        res = await step.run(StepContext(row=row, fields={}, prior_results={}))
        out = {"values": res.values}
    except Exception as e:
        out = {"exc": str(e)[:200].replace(KEY, "***")}
    return wire[-1] if wire else None, out


def mut(b, f):
    b = copy.deepcopy(b)
    f(b)
    return b


async def run(jobs, reps):
    sem = asyncio.Semaphore(4)

    async def one(name, model, q, body, i):
        async with sem:
            try:
                r = await post(model, body)
            except httpx.HTTPError as e:
                r = {"err": type(e).__name__}
        print(json.dumps({"v": name, "m": model, "Q": q, "i": i, **r}), flush=True)

    await asyncio.gather(*(one(n, m, q, b, i) for n, m, q, b in jobs for i in range(reps)))
    print("CALLS", calls)
