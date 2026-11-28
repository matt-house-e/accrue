"""Every committed cassette is safe to publish and small enough to review."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from ._cassette import CASSETTE_DIR, PINNED_HEADERS, RESPONSE_HEADERS, SCHEMA_VERSION
from ._redact import scan

FIXTURE_DIR = Path(__file__).parent / "fixtures"

MAX_CASSETTE_BYTES = 50_000
MAX_TOTAL_BYTES = 1_000_000

#: Hand-written interactions, by cassette. Only transient errors that cannot be
#: provoked on demand (429, 5xx) belong here.
SYNTHETIC: dict[str, int] = {}


def _all() -> list[Path]:
    return sorted(CASSETTE_DIR.rglob("*.json"))


def _name(path: Path) -> str:
    return path.relative_to(CASSETTE_DIR).with_suffix("").as_posix()


@pytest.mark.parametrize("path", _all(), ids=_name)
class TestEachCassette:
    def test_holds_nothing_private(self, path):
        assert scan(path.read_text(encoding="utf-8")) == []

    def test_is_small(self, path):
        assert len(path.read_bytes()) <= MAX_CASSETTE_BYTES

    def test_stores_only_listed_headers(self, path):
        for item in json.loads(path.read_text(encoding="utf-8"))["interactions"]:
            assert set(item["request"]["headers"]) <= set(PINNED_HEADERS)
            assert set(item["response"]["headers"]) <= set(RESPONSE_HEADERS)

    def test_meta_and_synthetic_count(self, path):
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["meta"]["schema"] == SCHEMA_VERSION
        assert data["meta"]["scenario"] == _name(path)
        synthetic = sum(bool(i.get("synthetic")) for i in data["interactions"])
        assert synthetic == SYNTHETIC.get(_name(path), 0)

    def test_is_used_by_a_test(self, path):
        sources = Path(__file__).parent.glob("test_*_replay.py")
        assert any(f'"{_name(path)}"' in s.read_text(encoding="utf-8") for s in sources)


def test_cassettes_are_the_only_files_in_their_directory():
    """Nothing escapes the checks above by having another extension."""
    others = [p for p in CASSETTE_DIR.rglob("*") if p.is_file() and p.suffix != ".json"]
    assert others == []


@pytest.mark.parametrize(
    "path", sorted(p for p in FIXTURE_DIR.rglob("*") if p.is_file()), ids=lambda p: p.name
)
def test_fixtures_hold_nothing_private(path):
    assert scan(path.read_text(encoding="utf-8", errors="replace")) == []


def test_total_size():
    assert sum(len(p.read_bytes()) for p in _all()) <= MAX_TOTAL_BYTES


ESCAPE = chr(92) + "u"  # the start of a JSON escape


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("sk-" + "ant-api03-abcdefgh1234", "API key"),
        ("AI" + "zaSyA1234567890abcdefghij", "API key"),
        ('"x-api-key": "a"', "auth header"),
        ("Authorization: x", "auth header"),
        ("org-" + "abcdefgh12345678", "organisation id"),
        ("0b2f8a1e-1c2d-4e3f-8a9b-0123456789ab", "UUID"),
        ("someone@example.com", "email address"),
        ("msg_01ABCDEFGHJKLMNPQRST", "provider id"),
        ("req_011CABCDEFGHJKLMNPQRST", "provider id"),
        ("chatcmpl-Abc123Abc123Abc123", "provider id"),
        ("proj_Abc123Abc123Abc123", "provider id"),
        ("msg_REPLAY0001-01ABCDEFGHJKLMNPQRST", "provider id"),
        ('{"responseId": "AbC123"}', "account-bound value"),
        ('{"signature": "EqQBCkYIBRgC"}', "account-bound value"),
        ("https://internal.invalid/x", "unexpected host"),
        ("https://example.com.internal.invalid/x", "unexpected host"),
        ('{"a": "s' + ESCAPE + '006b-ant-api03-abcdefgh"}', "API key"),
        ('{"a": "someone' + ESCAPE + '0040example.com"}', "email address"),
    ],
)
def test_scan_catches(text, label):
    assert label in scan(text)


@pytest.mark.parametrize(
    "text",
    [
        "org-REPLAY0001",
        "risk-adjusted and task-specific",
        "prior authorization",
        "an org_structure chart",
        '{"url": "https://api.openai.com/v1/files/file-REPLAY0001"}',
        "msg_REPLAY0001",
        "https://www.example.com/a",
        "message_batches",
        "json_schema",
    ],
)
def test_scan_allows(text):
    assert scan(text) == []
