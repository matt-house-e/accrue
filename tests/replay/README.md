# Replay tests

These tests run accrue pipelines against recorded provider conversations. The real
provider SDK builds each request; a player answers it from a cassette instead of the
network. No keys and no spend.

A test fails when the request accrue sends changes shape, when accrue makes more or
fewer requests than were recorded, or when the output or token counts it derives from
the recorded response change. It cannot see a provider changing its API: only a new
recording can.

## Run them

```bash
pip install -e ".[all]"
pytest tests/replay
```

They are part of the default `pytest` run. A scenario skips when its provider's SDK is
not installed, or when the installed major version is not the one it was recorded with.
The `replay` CI job sets `ACCRUE_REPLAY_STRICT=1`, which turns both into real runs that
can fail. On PRs that job installs the versions in `constraints.txt`, so an SDK release
cannot turn it red. The weekly run installs the newest SDKs to catch exactly that.

## Read a failure

```
cassette 'anthropic/realtime' does not match this run
request 1: POST https://api.anthropic.com/v1/messages
  differs from interaction [0]:
  + $.temperature: 0.2 (sent, not in cassette)
```

- `+` accrue sends a field the recording does not have.
- `-` the recording has a field accrue no longer sends.
- `~` the value changed, old value first.

If you did not mean to change the request, fix the code. If you did, re-record: that
sends the new request to the real API, which is what proves it is accepted. Do not edit
a cassette by hand.

## What is compared

Method, URL, query, the headers in `PINNED_HEADERS` and the whole JSON body. No body
field is ignored. Key order does not matter, list order does. Strings over 2,000
characters and document data are compared by hash.

Prompt wording is the exception. A difference only in prompt text (`PROSE_PATHS`) passes
and is listed as "prompt wording drift" at the end of the run. To make wording strict
too, set `PROSE_MATCHING = "strict"` in `_cassette.py`.

## Cassettes

`cassettes/<provider>/<scenario>.json`, one per scenario, at most 50 KB each and 1 MB in
total. This is a public repo: prompts and rows are invented, and nothing that identifies
an account is stored. `test_cassette_hygiene.py` checks every file.

A 429 or 5xx cannot be provoked on demand, so those responses may be hand-written. They
carry `"synthetic": true` and are counted in the hygiene test. Nothing else is synthetic.
