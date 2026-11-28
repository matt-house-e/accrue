# ruff: noqa
import asyncio, json, logging, os
import httpx2
from accrue import EnrichmentConfig, LLMStep, Pipeline
from accrue.steps.base import StepContext
from accrue.steps.providers.anthropic import AnthropicClient
from accrue.steps.providers.google import GoogleClient
from accrue.steps.providers.openai import OpenAIClient

Q = {
    "pypi": (
        {"package": "anthropic"},
        {"version": "The latest stable version of this package on PyPI"},
    ),
    "capital": ({"country": "France"}, {"capital": "Capital city of this country"}),
    "sum": ({"a": 17, "b": 25}, {"total": {"prompt": "a plus b", "type": "Number"}}),
    "ftse": (
        {"index": "FTSE 100"},
        {
            "close": {
                "prompt": "The index's closing level on its most recent trading day",
                "type": "Number",
            }
        },
    ),
}
cfg = EnrichmentConfig(max_retries=0)
n = {}


def make(provider):
    wire = []

    async def hook(resp):
        await resp.aread()
        n[provider] = n.get(provider, 0) + 1
        d = resp.json()
        if provider == "google":
            c = (d.get("candidates") or [{}])[0]
            wire.append(
                {
                    "parts": [
                        sorted(set(p) - {"thoughtSignature"})
                        for p in (c.get("content") or {}).get("parts") or []
                    ],
                    "gm": "groundingMetadata" in c,
                    "err": d.get("error", {}).get("status"),
                }
            )
        elif provider == "anthropic":
            wire.append(
                {
                    "blocks": [b.get("type") for b in d.get("content", [])],
                    "use": (d.get("usage") or {}).get("server_tool_use"),
                    "stop": d.get("stop_reason"),
                    "err": d.get("error", {}) and d["error"].get("type"),
                }
            )
        else:
            wire.append(
                {
                    "items": [(i.get("type"), i.get("status")) for i in d.get("output", [])],
                    "err": (d.get("error") or {}).get("code"),
                }
            )

    hc = httpx2.AsyncClient(timeout=120, event_hooks={"response": [hook]})
    if provider == "google":
        return GoogleClient(api_key=os.environ["GOOGLE_API_KEY"], http_client=hc), wire
    if provider == "anthropic":
        return AnthropicClient(
            api_key=os.environ["ANTHROPIC_API_KEY"], http_client=hc, max_pause_continuations=0
        ), wire
    return OpenAIClient(api_key=os.environ["OPENAI_API_KEY"], http_client=hc), wire


async def one(provider, model, q):
    client, wire = make(provider)
    row, fields = Q[q]
    g = {"max_searches": 1} if provider == "anthropic" else True
    step = LLMStep(
        "s", fields=fields, model=model, client=client, grounding=g, max_tokens=1500, max_retries=0
    )
    try:
        r = await step.run(StepContext(row=row, fields={}, prior_results={}, config=cfg))
        print(
            json.dumps(
                {
                    "p": provider,
                    "m": model,
                    "q": q,
                    "searched": r.metadata["searched"],
                    "vals": {k: v for k, v in r.values.items() if k != "sources"},
                    "sources": len(r.values.get("sources") or []),
                    "wire": wire,
                }
            )
        )
    except Exception as e:
        print(
            json.dumps(
                {
                    "p": provider,
                    "m": model,
                    "q": q,
                    "exc": type(e).__name__,
                    "msg": str(e)[:150] if provider == "google" else "",
                    "wire": wire,
                }
            )
        )


async def main():
    for m in ("gemini-3.1-flash-lite", "gemini-3.5-flash-lite"):
        for q in ("pypi", "ftse", "capital"):
            await one("google", m, q)
    for p, m in (("anthropic", "claude-haiku-5-5"), ("openai", "gpt-6-luna")):
        for q in ("pypi", "capital", "sum"):
            await one(p, m, q)
    print("CALLS", n)


asyncio.run(main())
logging.basicConfig()
client, wire = make("google")
rows = [
    {"question": q}
    for q in (
        "Capital of France",
        "Latest stable version of the anthropic package on PyPI",
        "Opposite of hot",
    )
]
Pipeline(
    [
        LLMStep(
            "research",
            fields={"answer": "Answer the question"},
            model="gemini-3.5-flash-lite",
            client=client,
            grounding=True,
            max_tokens=300,
            max_retries=0,
        )
    ]
).run(rows, config=EnrichmentConfig(max_retries=0, enable_caching=False, enable_progress_bar=False))
print("PIPELINE", json.dumps(wire), "CALLS", n)
