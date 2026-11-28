"""The player itself, on hand-written cassettes. No keys, no recordings."""

from __future__ import annotations

import asyncio
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from accrue import EnrichmentConfig, LLMStep, Pipeline

from . import _cassette, conftest
from ._cassette import (
    Cassette,
    CassetteMismatch,
    Interaction,
    Player,
    Request,
    Response,
    decode_text,
    diff_json,
    encode_text,
    http_modules,
    normalise_body,
    normalise_request,
    wording_diff,
)
from .conftest import pinned_version, replaying, skip_reason, strict

URL = "https://api.anthropic.com/v1/messages"
JSON_TYPE = {"content-type": "application/json"}

BODY = {
    "model": "some-model",
    "max_tokens": 300,
    "system": [{"type": "text", "text": "# Role\nBe brief."}],
    "messages": [{"role": "user", "content": "hello"}],
}


def interaction(body=BODY, reply="one", url=URL, method="POST"):
    headers = {"anthropic-version": "2023-06-01", **(JSON_TYPE if body is not None else {})}
    return Interaction(
        Request(method, url, [], headers, normalise_body(copy.deepcopy(body))),
        Response(200, dict(JSON_TYPE), {"reply": reply}),
    )


def tape(*interactions, name="anthropic/demo"):
    return Cassette(name, {"schema": 1, "scenario": name}, list(interactions))


@pytest.fixture(params=http_modules(), ids=lambda m: m.__name__)
def http(request):
    return request.param


def send(player, http, body=BODY, url=URL, method="POST", headers=None):
    """Send one request straight to the player; return its JSON."""
    request = http.Request(
        method,
        url,
        headers={"anthropic-version": "2023-06-01", "x-api-key": "secret", **(headers or {})},
        **({"json": body} if body is not None else {}),
    )
    return player.answer(request, request.read(), http).json()["reply"]


def edited(**changes):
    return {**copy.deepcopy(BODY), **changes}


class TestMatching:
    def test_same_request_gets_the_recorded_response(self, http):
        player = Player(tape(interaction()))
        assert send(player, http) == "one"
        player.finish()
        assert player.requests[0].raw == BODY
        assert player.responses == [{"reply": "one"}]

    def test_key_order_and_unpinned_headers_are_ignored(self, http):
        player = Player(tape(interaction()))
        body = dict(reversed(list(BODY.items())))
        assert send(player, http, body, headers={"user-agent": "x"}) == "one"

    @pytest.mark.parametrize(
        ("body", "line"),
        [
            (edited(temperature=0.2), "+ $.temperature: 0.2 (sent, not in cassette)"),
            (edited(max_tokens=400), "~ $.max_tokens: 300 (cassette) -> 400 (sent)"),
            (edited(max_tokens=300.0), "~ $.max_tokens: 300 (cassette) -> 300.0 (sent)"),
            ({k: v for k, v in BODY.items() if k != "system"}, "- $.system: "),
            (
                edited(messages=[*BODY["messages"], {"role": "user", "content": "more"}]),
                "+ $.messages[1]: ",
            ),
            (
                edited(messages=[{"role": "user", "content": [{"type": "text", "text": "hello"}]}]),
                "~ $.messages[0].content: ",
            ),
            (
                edited(messages=[{"role": "system", "content": "hello"}]),
                '~ $.messages[0].role: "user" (cassette) -> "system" (sent)',
            ),
        ],
    )
    def test_a_changed_shape_fails_and_names_the_field(self, http, body, line):
        player = Player(tape(interaction()))
        with pytest.raises(CassetteMismatch):
            send(player, http, body)
        with pytest.raises(CassetteMismatch) as failure:
            player.finish()
        for part in (line, "'anthropic/demo'", "interaction [0]", f"POST {URL}", "re-record"):
            assert part in str(failure.value)

    def test_a_changed_pinned_header_fails(self, http):
        player = Player(tape(interaction()))
        with pytest.raises(CassetteMismatch, match="header.anthropic-version"):
            send(player, http, headers={"anthropic-version": "2030-01-01"})

    def test_a_changed_query_fails(self, http):
        player = Player(tape(interaction()))
        with pytest.raises(CassetteMismatch, match="query"):
            send(player, http, url=URL + "?beta=true")

    def test_a_key_in_the_query_is_dropped(self, http):
        player = Player(tape(interaction()))
        assert send(player, http, url=URL + "?key=secret") == "one"
        assert player.requests[0].query == []

    def test_a_changed_path_fails(self, http):
        player = Player(tape(interaction()))
        with pytest.raises(CassetteMismatch, match="~ url"):
            send(player, http, url=URL + "/batches")

    def test_a_body_that_is_not_json_fails(self, http):
        player = Player(tape(interaction()))
        request = http.Request("POST", URL, content=b"x", headers={"content-type": "text/csv"})
        with pytest.raises(CassetteMismatch, match="text/csv"):
            player.answer(request, request.read(), http)
        assert "text/csv" in player.problems()[0]

    def test_a_body_that_cannot_be_read_fails(self, http, monkeypatch):
        player = Player(tape())
        player.install(monkeypatch)

        async def post():
            await http.AsyncClient().post(URL, content=iter([b"x"]))

        with pytest.raises(CassetteMismatch, match="cannot read the request body"):
            asyncio.run(post())
        assert player.problems()


class TestProse:
    WORDING = edited(system=[{"type": "text", "text": "Other words."}])

    def test_wording_passes_and_is_reported(self, http):
        player = Player(tape(interaction()))
        assert send(player, http, self.WORDING) == "one"
        player.finish()
        assert len(player.prose_drift) == 1
        assert player.prose_drift[0].split("\n") == [
            "anthropic/demo [0] $.system[0].text",
            "  - # Role",
            "  - Be brief.",
            "  + Other words.",
        ]

    def test_white_space_drift_is_visible(self):
        assert wording_diff("a b", "a  b") == ["only white space differs:", "- 'a b'", "+ 'a  b'"]

    def test_drift_shows_only_the_lines_that_changed(self, http):
        prompt = "\n".join(f"Rule {n} of a long prompt, the same in both." for n in range(60))
        bodies = [
            edited(system=[{"type": "text", "text": text}])
            for text in (prompt, prompt.replace("Rule 40 of", "Rule forty of"))
        ]
        player = Player(tape(interaction(bodies[0])))
        send(player, http, bodies[1])
        assert player.prose_drift[0].split("\n")[1:] == [
            "  - Rule 40 of a long prompt, the same in both.",
            "  + Rule forty of a long prompt, the same in both.",
        ]

    def test_one_constant_makes_wording_strict(self, http, monkeypatch):
        monkeypatch.setattr(_cassette, "PROSE_MATCHING", "strict")
        player = Player(tape(interaction()))
        with pytest.raises(CassetteMismatch, match=r"~ \$\.system\[0\]\.text"):
            send(player, http, self.WORDING)

    def test_long_wording_still_counts_as_prose(self, http):
        player = Player(tape(interaction()))
        long = edited(system=[{"type": "text", "text": "x" * 7000}])
        assert send(player, http, long) == "one"
        assert (
            "content differs (too long to store): 16 bytes in the cassette, 7000 sent"
            in (player.prose_drift[0])
        )

    def test_a_shape_change_beside_wording_shows_only_the_shape(self, http):
        player = Player(tape(interaction()))
        with pytest.raises(CassetteMismatch) as failure:
            send(player, http, {**self.WORDING, "temperature": 0.2})
        assert "+ $.temperature" in str(failure.value)
        assert "$.system" not in str(failure.value)

    @pytest.mark.parametrize("text", ["", "  "])
    def test_an_emptied_prompt_is_not_wording(self, http, text):
        player = Player(tape(interaction()))
        with pytest.raises(CassetteMismatch, match=r"\$\.messages\[0\]\.content"):
            send(player, http, edited(messages=[{"role": "user", "content": text}]))

    def test_the_same_prompt_for_different_rows_is_not_wording(self, http):
        rows = [edited(messages=[{"role": "user", "content": f"row {n}"}]) for n in range(2)]
        player = Player(tape(*map(interaction, rows)))
        for _ in rows:
            send(player, http, rows[0])
        with pytest.raises(CassetteMismatch, match=r"\[0\] and \[1\] differ, but the same body"):
            player.finish()

    def test_the_least_drift_wins(self, http):
        rows = [edited(messages=[{"role": "user", "content": f"row {n}"}]) for n in range(2)]
        player = Player(tape(interaction(rows[0]), interaction(rows[1], reply="two")))
        reworded = {**rows[1], "system": self.WORDING["system"]}
        assert send(player, http, reworded) == "two"

    def test_schema_descriptions_are_not_prose(self):
        old = {"output_config": {"format": {"schema": {"description": "a"}}}}
        new = {"output_config": {"format": {"schema": {"description": "b"}}}}
        assert [d.prose for d in diff_json(old, new)] == [False]


class TestOrder:
    def test_identical_requests_replay_in_order(self, http):
        poll = {"body": None, "method": "GET", "url": URL + "/batches/1"}
        player = Player(tape(*(interaction(reply=r, **poll) for r in ("wait", "wait2", "done"))))
        assert [send(player, http, **poll) for _ in range(3)] == ["wait", "wait2", "done"]
        player.finish()

    def test_an_exact_match_wins_over_an_earlier_wording_match(self, http):
        other = edited(messages=[{"role": "user", "content": "row 2"}])
        player = Player(tape(interaction(), interaction(other, reply="two")))
        assert [send(player, http, other), send(player, http)] == ["two", "one"]
        assert player.prose_drift == []

    def test_wording_matches_are_used_in_order(self, http):
        player = Player(tape(interaction(reply="one"), interaction(reply="two")))
        new = edited(messages=[{"role": "user", "content": "reworded"}])
        assert [send(player, http, new) for _ in range(2)] == ["one", "two"]

    def test_an_extra_request_fails(self, http):
        player = Player(tape(interaction()))
        send(player, http)
        with pytest.raises(CassetteMismatch, match="all 1 recorded requests are already used"):
            send(player, http)

    def test_a_request_never_made_fails(self, http):
        player = Player(tape(interaction(), interaction(reply="two")))
        send(player, http)
        with pytest.raises(CassetteMismatch, match="has 2 requests, replay used 1"):
            player.finish()

    def test_the_closest_interaction_is_the_one_shown(self, http):
        poll = interaction(None, method="GET", url=URL + "/batches/1")
        player = Player(tape(poll, interaction()))
        with pytest.raises(CassetteMismatch, match=r"differs from interaction \[1\]"):
            send(player, http, edited(temperature=0.2))


class TestFormat:
    def test_round_trip(self, tmp_path):
        saved = tape(
            interaction(edited(system=[{"type": "text", "text": "x" * 7000}])), interaction()
        )
        saved.interactions[0].synthetic = True
        path = tmp_path / "anthropic" / "demo.json"
        saved.save(path)
        loaded = Cassette.load(path)
        assert loaded.name == "anthropic/demo"
        assert [i.request.json for i in loaded.interactions] == [
            i.request.json for i in saved.interactions
        ]
        assert [i.synthetic for i in loaded.interactions] == [True, False]
        assert b"\r" not in path.read_bytes()

    def test_multi_line_strings_are_stored_as_lines(self):
        assert encode_text({"a": "x\ny"}) == {"a": {"$text": ["x", "y"]}}
        assert decode_text({"a": {"$text": ["x", "y"]}}) == {"a": "x\ny"}

    @pytest.mark.parametrize(
        "block",
        [
            {"type": "base64", "media_type": "application/pdf", "data": "AAAA"},
            {"mimeType": "application/pdf", "data": "AAAA"},
        ],
    )
    def test_document_data_is_hashed_whatever_its_length(self, block):
        stored = normalise_body(block)
        assert stored["data"]["bytes"] == 4
        assert {**stored, "data": "AAAA"} == block
        changed = diff_json(stored, normalise_body({**block, "data": "AAAB"}))
        assert [(d.path, d.prose) for d in changed] == [("$.data.$blob", False)]

    def test_a_missing_cassette_fails(self, tmp_path):
        with pytest.raises(CassetteMismatch, match="not a recording"):
            Cassette.load(tmp_path / "anthropic" / "nope.json")

    def test_an_unknown_schema_fails(self, tmp_path):
        path = tmp_path / "x" / "y.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"meta": {"schema": 99}, "interactions": []}))
        with pytest.raises(CassetteMismatch, match="schema 99"):
            Cassette.load(path)


REPLY = {
    "id": "msg_REPLAY0001",
    "type": "message",
    "role": "assistant",
    "model": "claude-sonnet-5",
    "content": [{"type": "text", "text": '{"sector": "energy"}'}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 10, "output_tokens": 5},
}


class TestThroughThePipeline:
    """The real SDK on top: the case where raising alone would be swallowed."""

    @pytest.fixture
    def run(self):
        if not strict():
            pytest.importorskip("anthropic")
        from accrue.providers import AnthropicClient

        def go():
            step = LLMStep(
                "facts",
                fields={"sector": {"prompt": "Which sector?"}},
                client=AnthropicClient(),
                model="claude-sonnet-5",
                max_tokens=300,
                provider_kwargs={"extra_headers": {"anthropic-version": "2023-06-01"}},
            )
            config = EnrichmentConfig(
                max_workers=1,
                enable_caching=False,
                enable_progress_bar=False,
                retry_base_delay=0.001,
            )
            return Pipeline([step]).run([{"company": "Northwind Example Ltd"}], config=config)

        return go

    @pytest.fixture
    def recorded(self, run, monkeypatch):
        """A cassette written from what accrue sends now, with an invented reply."""
        sent = []
        reply = Response(200, dict(JSON_TYPE), REPLY)

        class Spy(Player):
            def _match(self, http_request, content):
                sent.append(normalise_request(http_request, content))
                return reply

        with monkeypatch.context() as patch:
            patch.setenv("ANTHROPIC_API_KEY", "replay-fake-key")
            Spy(tape()).install(patch)
            run()
        return tape(*(Interaction(r, reply) for r in sent))

    def test_replays(self, run, recorded, monkeypatch):
        with replaying(recorded, monkeypatch) as player:
            result = run()
        assert not result.errors
        assert list(result.data)[0]["sector"] == "energy"
        assert len(player.requests) == 1

    def test_a_mismatch_fails_although_the_pipeline_swallows_it(self, run, recorded, monkeypatch):
        with pytest.raises(CassetteMismatch, match=r"\$\.max_tokens: 200 .* -> 300"):
            with replaying(recorded, monkeypatch):
                recorded.interactions[0].request.json["max_tokens"] = 200
                assert run().errors  # recorded as a failed row, not raised

    def test_a_mismatch_outranks_the_assertion_it_caused(self, run, recorded, monkeypatch):
        with pytest.raises(CassetteMismatch) as failure:
            with replaying(recorded, monkeypatch):
                recorded.interactions[0].request.json["max_tokens"] = 200
                assert not run().errors
        assert isinstance(failure.value.__cause__, AssertionError)

    def test_a_plain_failure_in_the_block_is_kept(self, run, recorded, monkeypatch):
        with pytest.raises(ZeroDivisionError):
            with replaying(recorded, monkeypatch):
                run()
                1 / 0

    def test_the_shell_cannot_change_the_request(self, run, recorded, monkeypatch):
        monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://elsewhere.invalid")
        with replaying(recorded, monkeypatch):
            assert not run().errors

    def test_the_network_stays_dead_outside_the_block(self, recorded, run, monkeypatch, http):
        with replaying(recorded, monkeypatch):
            run()
        with pytest.raises(RuntimeError, match="real network call"):
            http.Client().get("https://example.com")
        with pytest.raises(RuntimeError, match="real network call"):
            asyncio.run(http.AsyncClient().get("https://example.com"))


class TestFixture:
    def test_a_missing_cassette_fails(self, cassette, monkeypatch):
        monkeypatch.setattr(conftest, "installed_version", pinned_version)
        with pytest.raises(CassetteMismatch, match="no cassette 'openai/not_recorded'"):
            cassette("openai/not_recorded")

    def test_a_missing_sdk_skips_unless_strict(self, cassette, monkeypatch):
        monkeypatch.setattr(conftest, "installed_version", lambda provider: None)
        monkeypatch.delenv("ACCRUE_REPLAY_STRICT", raising=False)
        with pytest.raises(pytest.skip.Exception):
            cassette("openai/anything")
        monkeypatch.setenv("ACCRUE_REPLAY_STRICT", "1")
        with pytest.raises(pytest.fail.Exception, match="not installed"):
            cassette("openai/anything")

    def test_only_the_pinned_sdk_version_replays(self, monkeypatch):
        pinned = pinned_version("anthropic")
        monkeypatch.setattr(conftest, "installed_version", lambda provider: "0.0.1")
        expected = f"anthropic 0.0.1 is installed, constraints.txt has {pinned}"
        assert skip_reason("anthropic") == expected
        monkeypatch.setattr(conftest, "installed_version", lambda provider: pinned)
        assert skip_reason("anthropic") is None

    @pytest.mark.parametrize("provider", sorted(conftest.SDKS))
    def test_every_sdk_is_pinned(self, provider):
        assert pinned_version(provider)

    @pytest.mark.parametrize("leave", [pytest.skip, pytest.fail, pytest.xfail])
    def test_leaving_early_does_not_hide_a_mismatch(self, leave, monkeypatch):
        with pytest.raises(CassetteMismatch, match="never requested"):
            with replaying(tape(interaction()), monkeypatch):
                leave("early")


MISMATCH_TEST = """
import pytest
from tests.replay._cassette import CassetteMismatch
from tests.replay._recorder import RecordRefused
{marker}
def test_it():
    raise {error}
"""


@pytest.mark.parametrize(
    ("marker", "error", "failed"),
    [
        ("@pytest.mark.xfail(strict=True)", "CassetteMismatch('x')", True),
        ("@pytest.mark.xfail(strict=True)", "RecordRefused('x')", True),
        ("@pytest.mark.xfail(strict=True)", "AssertionError('x')", False),
        ("", "CassetteMismatch('x')", True),
    ],
)
def test_a_mismatch_fails_under_xfail(tmp_path, marker, error, failed):
    """Run pytest for real: the report hook is what decides the outcome."""
    (tmp_path / "test_x.py").write_text(MISMATCH_TEST.format(marker=marker, error=error))
    (tmp_path / "conftest.py").write_text(
        "from tests.replay.conftest import pytest_runtest_makereport  # noqa: F401"
    )
    (tmp_path / "pytest.ini").write_text("[pytest]")
    env = {**os.environ, "PYTHONPATH": str(Path(__file__).parents[2])}
    command = [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(tmp_path)]
    run = subprocess.run(command, cwd=tmp_path, env=env, capture_output=True, text=True)
    assert run.returncode == (1 if failed else 0), run.stdout
    assert ("1 failed" if failed else "1 xfailed") in run.stdout
