# ruff: noqa
import asyncio, json, pathlib
from lib import *
import lib

M, M2 = "gemini-3.1-flash-lite", "gemini-3.5-flash-lite"
QS["capital"] = ({"country": "France"}, {"capital": "Capital city of this country"}, "x {country}")
OLD = dict(
    zip(
        ("pypi", "ftse"),
        map(json.loads, (pathlib.Path(__file__).parent / "old.jsonl").read_text().splitlines()),
    )
)
FLAG = {"includeServerSideToolInvocations": True}
flag = lambda b: b.update(toolConfig=FLAG)
base = lib.summarise


def summ(d):
    s = base(d)
    return {
        "gm": bool(s["gm_keys"]),
        "chunks": s["chunks"],
        "searched": len(s["tools"]),
        "usage": s["usage"],
        "txt": s["txt"],
    }


lib.summarise = summ


async def main():
    jobs = []
    for ok, label in ((True, "NEW default"), (False, "NEW outside_knowledge=False")):
        for q in ("pypi2", "ftse", "capital"):
            B = await capture("step", q, outside_knowledge=ok)
            assert B.get("toolConfig") == FLAG, B
            print("PROMPT", label, q, json.dumps(B["systemInstruction"])) if q == "pypi2" else None
            noflag = mut(B, lambda b: b.pop("toolConfig"))
            jobs += [(label + " flag", m, q, B) for m in (M, M2)]
            if q != "capital":
                jobs += [(label + " noflag", M, q, noflag)]
            if q == "pypi2":
                jobs += [(label + " NOTOOL", M, q, mut(noflag, lambda b: b.pop("tools")))]
    for q, b in OLD.items():
        assert "Always attempt to determine" in b["systemInstruction"]["parts"][0]["text"]
        jobs += [("OLD default flag", M, q, mut(b, flag))]
    jobs += [("no prompt: web_search plain text", M, "pypi2", await capture("search", "pypi2"))]
    print("JOBS", len(jobs))
    assert len(jobs) <= 21
    await run(jobs, 1)


asyncio.run(main())
