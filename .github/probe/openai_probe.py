"""Temporary probe: two OpenAI behaviours. Prints status codes and error text only."""

import io
import json
import time

import openai
from openai import OpenAI

client = OpenAI()
MSG = [{"role": "user", "content": "Say ok."}]


def err(exc):
    status = getattr(exc, "status_code", None)
    body = getattr(exc, "body", None)
    message = body.get("message") if isinstance(body, dict) else str(exc)
    return f"ERROR status={status} type={type(exc).__name__} message={message!r}"


print("openai SDK", openai.__version__)

# Which chat models exist (ids only).
try:
    ids = sorted(m.id for m in client.models.list() if "chat" in m.id)
    print("chat model ids:", ids)
except Exception as exc:
    print("models.list", err(exc))

# (b) does the -chat model accept a non-default temperature?
for model in ["chat-latest", "gpt-5.3-chat-latest", "gpt-5.1-chat-latest"]:
    try:
        r = client.chat.completions.create(
            model=model, messages=MSG, temperature=0.2, max_completion_tokens=16
        )
        print(
            f"(b) chat.completions {model} temperature=0.2: OK",
            f"finish={r.choices[0].finish_reason}",
        )
    except Exception as exc:
        print(f"(b) chat.completions {model} temperature=0.2:", err(exc))
    try:
        r = client.responses.create(
            model=model, input="Say ok.", temperature=0.2, max_output_tokens=16
        )
        print(f"(b) responses {model} temperature=0.2: OK status={r.status}")
    except Exception as exc:
        print(f"(b) responses {model} temperature=0.2:", err(exc))

# (a) batch with a reasoning model, max_completion_tokens, no temperature.
for model in ["gpt-5-mini", "gpt-6-luna"]:
    line = {
        "custom_id": "probe-1",
        "method": "POST",
        "url": "/v1/chat/completions",
        "body": {"model": model, "messages": MSG, "max_completion_tokens": 16},
    }
    try:
        f = client.files.create(
            file=("probe.jsonl", io.BytesIO((json.dumps(line) + "\n").encode())),
            purpose="batch",
        )
        b = client.batches.create(
            input_file_id=f.id, endpoint="/v1/chat/completions", completion_window="24h"
        )
        print(f"(a) batch {model}: submitted, status={b.status}")
        for _ in range(12):
            time.sleep(10)
            b = client.batches.retrieve(b.id)
            if b.status != "validating":
                break
        print(f"(a) batch {model}: status after validation={b.status} errors={b.errors}")
        if b.status in ("validating", "in_progress", "finalizing"):
            c = client.batches.cancel(b.id)
            print(f"(a) batch {model}: cancel requested, status={c.status}")
        if b.status == "completed":
            print(f"(a) batch {model}: counts={b.request_counts}")
            if b.error_file_id:
                print("(a) error file:", client.files.content(b.error_file_id).text[:500])
    except Exception as exc:
        print(f"(a) batch {model}:", err(exc))
