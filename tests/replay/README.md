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
pip install -e ".[all]" -c tests/replay/constraints.txt
pytest tests/replay
```

They are part of the default `pytest` run. A scenario skips unless its provider's SDK is
installed at the version in `constraints.txt`. The `replay` CI job sets
`ACCRUE_REPLAY_STRICT=1`: nothing skips, and a missing SDK fails. On PRs that job
installs the pinned versions, so a provider SDK release cannot turn a required check red.
The weekly run installs the newest SDKs, so a release that changes a request fails there.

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
characters (6,000 for prompt text) and document data are compared by hash.

Prompt wording is the exception. A difference only in prompt text (`PROSE_PATHS`) passes
and is shown as a line diff under "prompt wording drift" at the end of the run, and as
a warning on the CI run's page. An emptied prompt, or the
same prompt for requests that were different, still fails. Requests whose wording changed
are matched in order, so a scenario with several rows should run with `max_workers=1` and
assert what matters about the text itself. To make wording strict too, set
`PROSE_MATCHING = "strict"` in `_cassette.py`.

A mismatch fails the test even under `xfail`: an expected failure may be about what
accrue makes of a response, never about the request.

## Cassettes

`cassettes/<provider>/<scenario>.json`, one per scenario, at most 50 KB each and 1 MB in
total. This is a public repo: prompts and rows are invented, and nothing that identifies
an account is stored. `test_cassette_hygiene.py` checks every file.

Each file's `meta` says when, with which SDK and API version, and from which accrue
commit it was recorded, and how many tokens that took. The commit is on the recording
branch, so it is not on `main` after a squash merge.

A 429 or 5xx cannot be provoked on demand, so those responses may be hand-written. They
carry `"synthetic": true` and are counted in the hygiene test. Nothing else is synthetic.

## Record

A scenario is a test in `test_<provider>_replay.py` that opens its cassette and runs a
pipeline inside the block:

```python
def test_realtime(cassette):
    with cassette("anthropic/realtime") as tape:
        result = run_step(...)
    assert "temperature" not in tape.requests[0].raw
```

Give the test the scenario's name, so `-k` finds it. Assert the keys that matter by
name, and compare usage with the recorded `usage` objects in `tape.responses`. A request
the API accepts but that is still wrong would otherwise be blessed by the next recording.
A new model family that an adapter special-cases, or the docs recommend, needs a scenario.

Recording calls the real API and costs money. Use the cheapest model that shows the
behaviour, a few rows and a low `max_tokens`.

With the workflow, which uses the repository's keys. Push the branch, then:

```bash
gh workflow run replay-record.yml --ref <branch> -f provider=anthropic -f filter=realtime
gh run download <run-id> -n cassettes -D <an empty folder>
```

It commits nothing. Read every file you downloaded, copy them to
`tests/replay/cassettes/` and commit them. Or locally, with a key of your own:

```bash
ACCRUE_REPLAY=record pytest tests/replay -k realtime
git diff tests/replay/cassettes
```

The recorder

- refuses to save unless every response has the expected status (200, or
  `cassette(name, expect_status=400)`), so a rejected request cannot be blessed;
- stores only the pinned headers, replaces provider ids with placeholders, and refuses to
  save a file that holds a key or fails the hygiene scan;
- sends only the chosen provider's key, only to that provider's own host, and follows no redirect;
- reserves each request's worst case under a token ceiling (300,000, or lower with
  `ACCRUE_REPLAY_TOKEN_CEILING`), and refuses tools and unlimited output;
- does not run when `CI` is set, except in the workflow.

A prompt cache lives for at least five minutes. Wait that long before re-recording a
caching scenario, or its first row reads the cache instead of writing it.
