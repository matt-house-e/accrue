# ruff: noqa
import asyncio, base64, json, re
from lib import *
import lib

M, M2, M3 = "gemini-3.1-flash-lite", "gemini-3.5-flash-lite", "gemini-3.8-flash"
QS["prose"] = (
    {"project": "google-genai Python SDK"},
    {"summary": "Three sentences on the newest release of this project: version, date and changes"},
    "Write three sentences on the newest release of the {project}: version, date and changes.",
)
flag = lambda b: b.update(toolConfig={"includeServerSideToolInvocations": True})
base = lib.summarise


def summ(d):
    s = base(d)
    s["tools"] = len(s["tools"])
    parts = ((d.get("candidates") or [{}])[0].get("content") or {}).get("parts") or []
    out = []
    for p in parts:
        if "toolResponse" in p:
            r = p["toolResponse"].get("response") or {}
            out.append(
                {
                    k: (
                        len(json.dumps(v)),
                        sorted(set(re.findall(r"https?://[^/\"\ ]+", json.dumps(v))))[:6],
                    )
                    for k, v in r.items()
                }
            )
    s["tr"] = out
    s["order"] = [list(p)[0] for p in parts]
    s.pop("parts")
    s["txt"] = s["txt"][:110]
    return s


lib.summarise = summ


def pdf():
    objs = [
        "<</Type/Catalog/Pages 2 0 R>>",
        "<</Type/Pages/Kids[3 0 R]/Count 1>>",
        "<</Type/Page/Parent 2 0 R/MediaBox[0 0 300 100]/Contents 4 0 R/Resources<</Font<</F1 5 0 R>>>>>>",
        "<</Length 44>>stream\nBT /F1 12 Tf 20 50 Td (Package: anthropic) Tj ET\nendstream",
        "<</Type/Font/Subtype/Type1/BaseFont/Helvetica>>",
    ]
    out, offs = "%PDF-1.4\n", []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += f"{i} 0 obj\n{o}\nendobj\n"
    x = len(out)
    out += f"xref\n0 6\n0000000000 65535 f \n" + "".join(f"{o:010d} 00000 n \n" for o in offs)
    out += f"trailer<</Size 6/Root 1 0 R>>\nstartxref\n{x}\n%%EOF"
    return base64.b64encode(out.encode()).decode()


async def main():
    A, B, P = (
        await capture("search", "pypi"),
        await capture("step", "pypi"),
        await capture("step", "prose"),
    )
    PA = await capture("search", "prose")
    jobs = [
        ("B+flag", M, "pypi", mut(B, flag)),
        ("A+flag", M, "pypi", mut(A, flag)),
        ("A prose+flag", M, "prose", mut(PA, flag)),
    ]
    jobs += [
        ("B+flag", m, "pypi", mut(B, flag))
        for m in (
            "gemini-3.1-pro-preview",
            "gemini-3.6-flash",
            "gemini-4-carbon",
            "gemini-4-argon",
            "gemini-4-hydrogen",
        )
    ]
    for m in (M, M2, M3):
        jobs += [("prose step+flag", m, "prose", mut(P, flag))] * 2
    jobs += [("prose step, no flag", M, "prose", P)]

    def retry(b):
        flag(b)
        b["contents"] += [
            {"role": "model", "parts": [{"text": '{"versoin": '}]},
            {
                "role": "user",
                "parts": [
                    {
                        "text": "Your response was invalid. Please return valid JSON matching the required schema."
                    }
                ],
            },
        ]

    jobs += [("parse-retry turn+flag", m, "pypi", mut(B, retry)) for m in (M, M3)]

    def withpdf(b):
        flag(b)
        b["contents"][0]["parts"].insert(
            0, {"inlineData": {"mimeType": "application/pdf", "data": pdf()}}
        )

    jobs += [("pdf+flag", M, "pypi", mut(B, withpdf))]
    print("JOBS", len(jobs))
    await run(jobs, 1)


asyncio.run(main())
