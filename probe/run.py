# ruff: noqa
import asyncio, json
from lib import *

M = "gemini-3.1-flash-lite"
M2 = "gemini-3.5-flash-lite"


async def main():
    jobs = []
    for q in ("pypi", "ftse"):
        A = await capture("search", q)
        B = await capture("step", q)
        print("WIRE search", q, json.dumps(A))
        print("WIRE step", q, json.dumps(B))
        gc = lambda b: b["generationConfig"]
        jobs += [
            ("A websearch", M, q, A),
            ("B step(json)", M, q, B),
            (
                "C step+serverSideInvocations",
                M,
                q,
                mut(B, lambda b: b.update(toolConfig={"includeServerSideToolInvocations": True})),
            ),
            ("D step-mime", M, q, mut(B, lambda b: gc(b).pop("responseMimeType"))),
            (
                "E websearch+mime",
                M,
                q,
                mut(A, lambda b: gc(b).update(responseMimeType="application/json")),
            ),
            ("F step-system", M, q, mut(B, lambda b: b.pop("systemInstruction"))),
            (
                "G websearch+stepsystem",
                M,
                q,
                mut(A, lambda b: b.update(systemInstruction=B["systemInstruction"])),
            ),
            (
                "H step thinking=low",
                M,
                q,
                mut(B, lambda b: gc(b).update(thinkingConfig={"thinkingLevel": "low"})),
            ),
            (
                "I step, 'general knowledge' -> 'web search'",
                M,
                q,
                mut(
                    B,
                    lambda b: b["systemInstruction"]["parts"][0].update(
                        text=b["systemInstruction"]["parts"][0]["text"].replace(
                            "and your general knowledge",
                            "and web search results. Search the web first; do not answer from memory",
                        )
                    ),
                ),
            ),
            ("A websearch", M2, q, A),
            ("B step(json)", M2, q, B),
        ]
    await run(jobs, 2)
    if calls < LIMIT:
        for q in ("pypi", "ftse"):
            print("THROUGH", q, json.dumps(await through_accrue(q, M)))


asyncio.run(main())
