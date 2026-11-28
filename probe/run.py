# ruff: noqa
import asyncio, json, random
from lib import *
import lib

M = "gemini-3.1-flash-lite"
QS["prose"] = (
    {"project": "google-genai Python SDK"},
    {"summary": "Three sentences on the newest release of this project: version, date and changes"},
    "x {project}",
)
flag = lambda b: b.update(toolConfig={"includeServerSideToolInvocations": True})
base = lib.summarise


def summ(d):
    s = base(d)
    return {
        "gm": s["gm_keys"],
        "q": [t["args"] for t in s["tools"]],
        "ok": "3.6.1" in s["txt"],
        "usage": s["usage"],
        "txt": s["txt"],
    }


lib.summarise = summ


async def main():
    P = await capture("step", "prose")
    jobs = []
    for _ in range(10):
        jobs += [("flag", M, "prose", mut(P, flag)), ("noflag", M, "prose", P)]
    await run(jobs, 1)


asyncio.run(main())
