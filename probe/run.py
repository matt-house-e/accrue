# ruff: noqa
# One call: gemini-3.8-flash, current default prompt, real SDK endpoint.
import asyncio, os, httpx2, google.genai
from accrue import EnrichmentConfig, LLMStep
from accrue.steps.base import StepContext
from accrue.steps.providers.google import GoogleClient

seen = []


async def hook(r):
    await r.aread()
    c = (r.json().get("candidates") or [{}])[0]
    seen.append(
        (
            r.status_code,
            r.request.url.path,
            [sorted(p) for p in (c.get("content") or {}).get("parts") or []],
            "groundingMetadata" in c,
        )
    )


client = GoogleClient(
    api_key=os.environ["GOOGLE_API_KEY"],
    http_client=httpx2.AsyncClient(timeout=90, event_hooks={"response": [hook]}),
)
step = LLMStep(
    "s",
    fields={"version": "The latest stable version of this package on PyPI"},
    model="gemini-3.8-flash",
    client=client,
    grounding=True,
    max_tokens=1500,
    max_retries=0,
)
try:
    r = asyncio.run(
        step.run(
            StepContext(
                row={"package": "anthropic"},
                fields={},
                prior_results={},
                config=EnrichmentConfig(max_retries=0),
            )
        )
    )
    print("RESULT", r.metadata["searched"], r.values)
except Exception as e:
    print("RESULT", type(e).__name__, str(e)[:200])
print("SDK", google.genai.__version__, "WIRE", seen)
