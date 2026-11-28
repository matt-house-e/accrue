"""The recorder, against an invented API. Nothing here can reach the network."""

from __future__ import annotations

import base64
import json

import pytest

from . import conftest
from ._cassette import Cassette, Interaction, Request, Response, http_modules
from ._recorder import (
    Recorder,
    RecordRefused,
    TokenBudget,
    tokens_used,
    worst_case_tokens,
)
from ._redact import Redactor, contains_key, scan

URL = "https://api.anthropic.com/v1/messages"
KEY = "fake-key-of-some-length-0123456789"
BODY = {"model": "some-model", "max_tokens": 50, "messages": [{"role": "user", "content": "hi"}]}
REPLY = {
    "id": "msg_01ABCDEFGHJKLMNPQRST",
    "content": [
        {"type": "thinking", "thinking": "", "signature": "EqQBCkYIBRgCKkAabcdef"},
        {"type": "text", "text": "hello"},
    ],
    "usage": {"input_tokens": 7, "output_tokens": 3, "cache_read_input_tokens": 90},
}


@pytest.fixture(params=http_modules(), ids=lambda m: m.__name__)
def http(request):
    return request.param


@pytest.fixture
def record(http, tmp_path, monkeypatch):
    """Record one conversation with a fake API; returns a function to send with."""

    class Session:
        path = tmp_path / "anthropic" / "demo.json"
        budget = TokenBudget()
        status = 200
        reply = REPLY
        error = None
        called = 0
        sent_kwargs = None

        def start(self, **kwargs):
            def fake_send(_client, request, **_kw):
                self.called += 1
                self.sent_kwargs = _kw
                if self.error:
                    raise self.error
                headers = {
                    "content-type": "application/json",
                    "request-id": "req_011CABCDEFGHJKLMNPQRST",
                    "anthropic-organization-id": "0b2f8a1e-1c2d-4e3f-8a9b-0123456789ab",
                }
                content = json.dumps(self.reply).encode()
                response = http.Response(self.status, headers=headers, content=content)
                response.request = request
                return response

            kwargs.setdefault("keys", [KEY])
            kwargs.setdefault("budget", self.budget)
            originals = {(http.Client, False): fake_send}
            self.recorder = Recorder("anthropic/demo", self.path, originals, **kwargs)
            self.recorder.install(monkeypatch)
            return self

        def post(self, body=BODY, url=URL):
            headers = {"x-api-key": KEY, "anthropic-version": "2023-06-01"}
            return http.Client().post(url, json=body, headers=headers)

        def post_quietly(self, body=BODY, url=URL):
            """Swallow the refusal, as an SDK does; ``finish`` must still raise."""
            with pytest.raises(RecordRefused):
                self.post(body, url)

    return Session()


class TestSaving:
    def test_saves_a_clean_cassette(self, record):
        record.start(meta={"sdk": {"anthropic": "2.0.0"}}).post()
        assert not record.path.exists()
        record.recorder.finish()

        text = record.path.read_text(encoding="utf-8")
        assert scan(text) == []
        assert KEY not in text
        saved = Cassette.load(record.path)
        assert saved.meta["model"] == "some-model"
        assert saved.meta["tokens"] == 100
        assert saved.meta["api_version"] == "2023-06-01"
        assert saved.meta["sdk"] == {"anthropic": "2.0.0"}
        (only,) = saved.interactions
        assert only.request.json == BODY
        assert only.request.headers == {
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        }
        assert only.response.headers == {"content-type": "application/json"}
        assert only.response.json["id"] == "msg_REPLAY0001"
        assert only.response.json["content"][0]["signature"] == "REPLAY_OPAQUE"
        assert record.recorder.responses == [only.response.json]

    def test_ids_stay_consistent_between_response_and_request(self, record):
        record.start().post()
        record.post({**BODY, "previous": REPLY["id"]})
        record.recorder.finish()
        saved = Cassette.load(record.path)
        assert saved.interactions[1].request.json["previous"] == "msg_REPLAY0001"

    @pytest.mark.parametrize("status", [400, 429, 529])
    def test_refuses_an_unexpected_status(self, record, status):
        record.status = status
        message = "`temperature` is deprecated for this model."
        record.reply = {"error": {"type": "some_error", "message": message}}
        record.start().post_quietly()
        with pytest.raises(RecordRefused, match=f"HTTP {status}, expected 200: some_error") as e:
            record.recorder.finish()
        assert (message in str(e.value)) == (status == 400)
        assert not record.path.exists()

    def test_saves_an_error_the_scenario_expects(self, record):
        record.status = 400
        record.start(expect_status=400).post()
        record.recorder.finish()
        assert Cassette.load(record.path).interactions[0].response.status == 400

    def test_refuses_success_when_an_error_is_expected(self, record):
        record.start(expect_status=400).post_quietly()
        with pytest.raises(RecordRefused, match="HTTP 200, expected 400"):
            record.recorder.finish()

    def test_refuses_an_empty_recording(self, record):
        record.start()
        with pytest.raises(RecordRefused, match="no request was made"):
            record.recorder.finish()

    def test_refuses_a_failed_request_and_everything_after_it(self, record):
        record.error = OSError("boom")
        record.start().post_quietly()
        record.post_quietly()
        assert record.called == 1
        with pytest.raises(RecordRefused, match="the request failed: OSError"):
            record.recorder.finish()

    @pytest.mark.parametrize(
        "encode",
        [str] + [lambda k, n=n: base64.b64encode(b"x" * n + k.encode()).decode() for n in range(4)],
    )
    def test_refuses_to_write_a_key(self, record, encode):
        record.start().post({**BODY, "metadata": f"x{encode(KEY)}x"})
        with pytest.raises(RecordRefused, match="contains an API key"):
            record.recorder.finish()
        assert not record.path.exists()

    def test_refuses_anything_the_hygiene_scan_finds(self, record):
        record.start().post({**BODY, "metadata": "someone@example.com"})
        with pytest.raises(RecordRefused, match="email address"):
            record.recorder.finish()
        assert not record.path.exists()

    def test_errors_do_not_print_account_details(self, record):
        record.status = 400
        record.reply = {"error": {"message": "org 0b2f8a1e-1c2d-4e3f-8a9b-0123456789ab is limited"}}
        record.start().post_quietly()
        with pytest.raises(RecordRefused) as failure:
            record.recorder.finish()
        assert "0b2f8a1e" not in str(failure.value)
        assert "HTTP 400, expected 200: (details withheld" in str(failure.value)

    def test_never_follows_a_redirect(self, record):
        record.start().post()
        assert record.sent_kwargs["follow_redirects"] is False

    def test_a_cancelled_request_is_recorded_as_a_problem(self, record):
        record.error = KeyboardInterrupt()
        record.start()
        with pytest.raises(KeyboardInterrupt):
            record.post()
        assert record.recorder.problems() == ["the request failed: KeyboardInterrupt"]
        assert record.budget.spent > 50  # it may have been billed

    def test_a_usage_it_cannot_read_is_a_problem(self, record):
        record.reply = {"usage": {"total_tokens": ["?"]}}
        record.start().post_quietly()
        assert record.recorder.problems() == ["cannot store the response: TypeError"]

    def test_text_accrue_sent_is_not_taken_for_an_id(self, record):
        record.start().post({**BODY, "metadata": "user_segment_tier_2024"})
        with pytest.raises(RecordRefused, match="provider id"):
            record.recorder.finish()

    def test_gemini_model_comes_from_the_url(self, record):
        record.start()
        record.recorder._interactions.append(
            Interaction(
                Request("POST", "https://x/v1beta/models/gemini-x:generateContent", [], {}, {}, {}),
                Response(200, {}, {}),
            )
        )
        assert record.recorder.build().meta["model"] == "gemini-x"


class TestLimits:
    def test_stops_at_the_token_ceiling(self, record):
        record.budget = TokenBudget(320)
        record.start().post()
        record.post()
        record.post_quietly()
        record.post_quietly()
        assert record.called == 2
        with pytest.raises(RecordRefused, match="token ceiling: 200 used, .* could use"):
            record.recorder.finish()

    def test_the_ceiling_counts_the_request_about_to_be_sent(self, record):
        record.budget = TokenBudget(60)
        record.start().post_quietly()
        assert record.called == 0

    def test_requests_in_flight_together_cannot_pass_the_ceiling(self):
        budget = TokenBudget(100)
        budget.reserve(60)
        with pytest.raises(RecordRefused):
            budget.reserve(60)
        budget.settle(60, 10)
        budget.reserve(60)

    @pytest.mark.parametrize(
        ("extra", "reason"),
        [
            ({"tools": [{"type": "web_search"}]}, "uses tools"),
            ({"n": 2}, "more than one answer"),
            ({"generationConfig": {"candidateCount": 2}}, "more than one answer"),
        ],
    )
    def test_refuses_a_request_whose_cost_has_no_bound(self, record, extra, reason):
        record.start().post_quietly({**BODY, **extra})
        assert record.called == 0
        assert reason in record.recorder.problems()[0]

    def test_refuses_a_request_without_an_output_limit(self, record):
        record.start().post_quietly({"model": "some-model"})
        assert record.called == 0
        assert "no output token limit" in record.recorder.problems()[0]

    @pytest.mark.parametrize(
        "url",
        [
            "https://elsewhere.invalid/v1",
            "http://api.anthropic.com/v1/messages",
            "https://api.openai.com/v1/responses",
        ],
    )
    def test_sends_keys_only_to_the_provider(self, record, url):
        record.start().post_quietly(url=url)
        assert record.called == 0

    def test_a_response_without_usage_keeps_its_estimate(self, record):
        record.reply = {"ok": True}
        record.start().post()
        assert record.budget.spent > 50

    def test_an_error_response_still_counts(self, record):
        record.status = 400
        record.start().post_quietly()
        assert record.budget.spent == 100

    @pytest.mark.parametrize(
        ("body", "tokens"),
        [
            ({"usage": {"input_tokens": 1, "output_tokens": 2}}, 3),
            ({"usage": {"input_tokens": 1, "output_tokens": 2, "total_tokens": 9}}, 9),
            ({"usageMetadata": {"totalTokenCount": 7}}, 7),
            ({"usage": None}, 0),
            ([], 0),
        ],
    )
    def test_tokens_used(self, body, tokens):
        assert tokens_used(body) == tokens

    @pytest.mark.parametrize(
        "body",
        [
            {"max_tokens": 10},
            {"max_output_tokens": 10},
            {"max_completion_tokens": 10},
            {"generationConfig": {"maxOutputTokens": 10}},
        ],
    )
    def test_worst_case(self, body):
        assert worst_case_tokens(body, 100) == 110
        assert worst_case_tokens(None, 0) == 0


class TestRedactor:
    def test_the_same_id_gets_the_same_placeholder(self):
        r = Redactor()
        one, two = "msgbatch_01ABCDEFGHJKLMNPQRST", "msgbatch_02ABCDEFGHJKLMNPQRST"
        assert r.json([one, two, f"/batches/{one}/results"]) == [
            "msgbatch_REPLAY0001",
            "msgbatch_REPLAY0002",
            "/batches/msgbatch_REPLAY0001/results",
        ]

    @pytest.mark.parametrize("text", ["message_batches_beta_flag", "file-name", "req_REPLAY0001"])
    def test_ordinary_text_is_kept(self, text):
        assert Redactor().text(text) == text

    def test_redacted_text_passes_the_scan(self):
        for prefix in ("msg_", "msgbatch_", "req_", "resp_", "file-", "batch_", "chatcmpl-"):
            for body in ("01ABCDEFGHJKLMNPQRST", "abc-def_012345678901", "0" * 32):
                real = prefix + body
                assert scan(f'"{real}"') != []
                assert scan(f'"{Redactor().text(real)}"') == []

    def test_contains_key(self):
        assert contains_key("a" + KEY, [KEY])
        assert contains_key(base64.urlsafe_b64encode(KEY.encode()).decode(), [KEY])
        assert not contains_key("a", [KEY, ""])

    def test_requests_lose_only_ids_a_response_returned(self):
        r = Redactor()
        real = "msgbatch_01ABCDEFGHJKLMNPQRST"
        assert r.sent([real]) == [real]
        r.json(real)
        assert r.sent({"a": f"/{real}"}) == {"a": "/msgbatch_REPLAY0001"}

    @pytest.mark.parametrize(
        "block",
        [
            {"type": "redacted_thinking", "data": "abc"},
            {"thoughtSignature": "abc"},
            {"thought_signature": "abc"},
        ],
    )
    def test_account_bound_values(self, block):
        assert scan(json.dumps(block)) == ["account-bound value"]
        assert scan(json.dumps(Redactor().json(block))) == []


class TestPublicLogs:
    def test_ids_are_replaced(self):
        text = conftest.publishable("request_id: req_011CABCDEFGHJKLMNPQRST", [])
        assert text == "request_id: req_REPLAY0001"

    @pytest.mark.parametrize(
        "text",
        [
            "organisation 0b2f8a1e-1c2d-4e3f-8a9b-0123456789ab",
            "Incorrect API key provided: sk-" + "proj-****...abcd",
            '"consumer": "projects/123456789012"',
            f"key {KEY}",
        ],
    )
    def test_anything_else_private_withholds_the_whole_text(self, text):
        assert "withheld" in conftest.publishable(text, [KEY])


class TestModes:
    @pytest.fixture(autouse=True)
    def _pinned_sdk(self, monkeypatch):
        monkeypatch.setattr(conftest, "installed_version", conftest.pinned_version)

    def test_recording_needs_the_pinned_sdk(self, monkeypatch):
        monkeypatch.setattr(conftest, "installed_version", lambda provider: "0.0.1")
        refusal = conftest.record_refusal({"ANTHROPIC_API_KEY": KEY}, "anthropic")
        assert "0.0.1 is installed" in refusal

    def test_the_ceiling_can_be_lowered_but_not_raised(self):
        assert conftest._token_ceiling({}) == 300_000
        assert conftest._token_ceiling({"ACCRUE_REPLAY_TOKEN_CEILING": "10"}) == 10
        assert conftest._token_ceiling({"ACCRUE_REPLAY_TOKEN_CEILING": "9000000"}) == 300_000
        with pytest.raises(pytest.UsageError):
            conftest._token_ceiling({"ACCRUE_REPLAY_TOKEN_CEILING": "lots"})

    def test_recording_is_refused_in_ci(self):
        assert conftest.record_refusal({"CI": "true", "ANTHROPIC_API_KEY": KEY}, "anthropic")
        override = {"CI": "true", "ACCRUE_REPLAY_RECORD_IN_CI": "1", "ANTHROPIC_API_KEY": KEY}
        assert conftest.record_refusal(override, "anthropic") is None

    def test_recording_needs_that_providers_key(self):
        assert conftest.record_refusal({"OPENAI_API_KEY": KEY}, "anthropic")
        assert conftest.record_refusal({"OPENAI_API_KEY": KEY}, "openai") is None

    def test_an_unknown_mode_is_an_error(self):
        assert conftest.replay_mode({}) == "replay"
        assert conftest.replay_mode({"ACCRUE_REPLAY": "replay"}) == "replay"
        assert conftest.replay_mode({"ACCRUE_REPLAY": "record"}) == "record"
        with pytest.raises(pytest.UsageError):
            conftest.replay_mode({"ACCRUE_REPLAY": "recrod"})

    def test_replay_holds_no_key_and_no_real_send(self):
        if conftest.MODE != "record":
            assert conftest.REAL_KEYS == {}
            assert conftest.REAL_SENDS == {}
