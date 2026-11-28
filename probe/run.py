# ruff: noqa
import asyncio, json
from lib import *
import lib

M = "gemini-3.1-flash-lite"
M2 = "gemini-3.5-flash-lite"
QS["capital"] = (
    {"country": "France"},
    {"capital": "Capital city of this country"},
    "What is the capital of {country}?",
)
QS["sum"] = (
    {"a": 17, "b": 25},
    {"total": {"prompt": "a plus b", "type": "Number"}},
    "What is {a} plus {b}?",
)
F = {"includeServerSideToolInvocations": True}
flag = lambda b: b.update(toolConfig=F)
base = lib.summarise


def summ(d):
    s = base(d)
    parts = ((d.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    for k in ("toolCall", "toolResponse"):
        s[k] = [json.dumps(p[k])[:700] for p in parts if k in p]
    s["sigs"] = [("thoughtSignature" in p) for p in parts]
    return s


lib.summarise = summ


async def main():
    jobs = []
    schema = lambda b: b["generationConfig"].update(
        responseJsonSchema={
            "type": "object",
            "properties": {"version": {"type": "string"}},
            "required": ["version"],
            "additionalProperties": False,
        }
    )
    for q in ("pypi2", "weather", "capital", "sum"):
        A, B = await capture("search", q), await capture("step", q)
        for m in (M, M2):
            jobs += [("B+flag", m, q, mut(B, flag))] * (2 if q in ("capital", "sum") else 1)
        jobs += [("A websearch+flag", M, q, mut(A, flag))]
        if q == "pypi2":
            jobs += [("NOTOOL step", m, q, mut(B, lambda b: b.pop("tools"))) for m in (M, M2)]
            jobs += [("NOTOOL websearch", M, q, mut(A, lambda b: b.pop("tools")))]
            for m in (M, M2):
                jobs += [
                    ("strict", m, q, mut(B, schema)),
                    ("strict+flag", m, q, mut(B, lambda b: (schema(b), flag(b)))),
                ]
            for m in (
                "gemini-2.5-flash",
                "gemini-2.5-flash-lite",
                "gemini-3.8-flash",
                "gemini-3-flash-preview",
                "gemini-4-neon",
            ):
                jobs += [("B step", m, q, B), ("B+flag", m, q, mut(B, flag))]
            jobs += [("A+flag", m, q, mut(A, flag)) for m in (M2, "gemini-3.8-flash")]
    print("JOBS", len(jobs))
    await run(jobs, 1)


asyncio.run(main())
