"""The ``cassette`` fixture. See ``tests/replay/README.md``."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import os
import subprocess
import sys
from collections.abc import Callable, Iterator, Mapping
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from ._cassette import (
    Cassette,
    CassetteMismatch,
    Player,
    cassette_path,
    http_modules,
)
from ._recorder import DEFAULT_TOKEN_CEILING, Recorder, RecordRefused, TokenBudget
from ._redact import Redactor, contains_key, scan

#: ``provider`` (the cassette's directory) to its SDK's module and distribution.
SDKS = {
    "anthropic": ("anthropic", "anthropic"),
    "openai": ("openai", "openai"),
    "google": ("google.genai", "google-genai"),
}

KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY")

CONSTRAINTS = Path(__file__).parent / "constraints.txt"

_prose_drift: list[str] = []
_recorded: list[str] = []


def replay_mode(env: Mapping[str, str]) -> str:
    """``"replay"`` (the default) or ``"record"``."""
    mode = env.get("ACCRUE_REPLAY") or "replay"
    if mode not in ("replay", "record"):
        raise pytest.UsageError(f"ACCRUE_REPLAY must be 'replay' or 'record', not {mode!r}")
    return mode


def record_refusal(env: Mapping[str, str], provider: str) -> str | None:
    """Why *provider* cannot be recorded here, or ``None`` if it can."""
    if env.get("CI") and env.get("ACCRUE_REPLAY_RECORD_IN_CI") != "1":
        return "recording is refused in CI, outside the replay-record workflow"
    key = f"{provider.upper()}_API_KEY"
    if not env.get(key):
        return f"recording needs {key}"
    # Another version's recording would be skipped by every other replay.
    return skip_reason(provider)


#: Read once, before the fixtures that scrub keys and kill the network. Both
#: stay empty in replay mode, so a replay cannot reach the network or a key.
MODE = replay_mode(os.environ)
REAL_KEYS: dict[str, str] = {}
REAL_SENDS: dict[tuple[type, bool], Any] = {}
if MODE == "record":
    REAL_KEYS = {name: os.environ[name] for name in KEY_VARS if os.environ.get(name)}
    for _module in http_modules():
        REAL_SENDS[(_module.AsyncClient, True)] = _module.AsyncClient.send
        REAL_SENDS[(_module.Client, False)] = _module.Client.send


def _token_ceiling(env: Mapping[str, str]) -> int:
    value = env.get("ACCRUE_REPLAY_TOKEN_CEILING") or str(DEFAULT_TOKEN_CEILING)
    if not value.isdecimal():
        raise pytest.UsageError("ACCRUE_REPLAY_TOKEN_CEILING must be a whole number")
    return min(int(value), DEFAULT_TOKEN_CEILING)


BUDGET = TokenBudget(_token_ceiling(os.environ) if MODE == "record" else 0)


def strict() -> bool:
    """Whether a scenario that cannot run is a failure (set in the CI job)."""
    return os.environ.get("ACCRUE_REPLAY_STRICT") == "1"


def installed_version(provider: str) -> str | None:
    """Version of *provider*'s SDK, or ``None`` when it is not installed."""
    module, distribution = SDKS[provider]
    try:
        if importlib.util.find_spec(module) is None:
            return None
    except ModuleNotFoundError:  # the parent package ("google") is absent
        return None
    return importlib.metadata.version(distribution)


def pinned_version(provider: str) -> str:
    """Version of *provider*'s SDK in ``constraints.txt``."""
    prefix = SDKS[provider][1] + "=="
    lines = CONSTRAINTS.read_text(encoding="utf-8").splitlines()
    return next(line[len(prefix) :].strip() for line in lines if line.startswith(prefix))


def skip_reason(provider: str) -> str | None:
    """Why a scenario cannot run in this environment, or ``None`` if it can.

    The unit-test jobs install whatever SDK is newest. A release must not turn
    them red, so only the pinned version replays outside strict mode.
    """
    version = installed_version(provider)
    if version is None:
        return f"the {provider} SDK is not installed"
    if version != pinned_version(provider):
        return f"{provider} {version} is installed, constraints.txt has {pinned_version(provider)}"
    return None


def isolate_provider_env(patch: pytest.MonkeyPatch, keys: dict[str, str]) -> None:
    """Set *keys* and drop every other provider variable.

    Nothing in the developer's shell may change the request: base URLs, auth
    tokens, organisation ids, custom headers.
    """
    for name in list(os.environ):
        if name.startswith(("ANTHROPIC_", "OPENAI_", "GOOGLE_", "GEMINI_")):
            patch.delenv(name)
    for name, value in keys.items():
        patch.setenv(name, value)


_real_anthropic: dict[str, ModuleType] = {}


def _take_anthropic_modules() -> dict[str, ModuleType]:
    names = [n for n in sys.modules if n.split(".")[0] == "anthropic"]
    return {n: sys.modules.pop(n) for n in names}


@pytest.fixture(autouse=True)
def _real_anthropic_sdk():
    """Use the real SDK here, and leave no trace of it for other test modules.

    Some unit tests put a fake ``anthropic`` in ``sys.modules`` only if nothing
    is there yet, and leave it behind. Replay must not see that fake, and they
    must not see the real package. It is swapped in and out to import it once.
    """
    others = _take_anthropic_modules()
    sys.modules.update(_real_anthropic)
    yield
    _real_anthropic.update(_take_anthropic_modules())
    sys.modules.update(others)


@contextlib.contextmanager
def replaying(recorded: Cassette, monkeypatch: pytest.MonkeyPatch) -> Iterator[Player]:
    """Answer every HTTP request from *recorded* inside the ``with`` block.

    Leaving the block checks the whole conversation. A mismatch is raised there
    even when the block itself failed, because it is nearly always the cause.
    """
    player = Player(recorded)
    with monkeypatch.context() as patch:
        isolate_provider_env(patch, dict.fromkeys(KEY_VARS, "replay-fake-key"))
        player.install(patch)
        failure: BaseException | None = None
        try:
            yield player
        except (Exception, pytest.fail.Exception, pytest.skip.Exception) as exc:
            failure = exc
    _prose_drift.extend(player.prose_drift)
    try:
        player.finish()
    except Exception as mismatch:
        raise mismatch from failure
    if failure is not None:
        raise failure


@contextlib.contextmanager
def recording(name: str, expect_status: int, monkeypatch: pytest.MonkeyPatch) -> Iterator[Recorder]:
    """Send every request to the real API, and save the conversation at the end."""
    provider = name.split("/")[0]
    recorder = Recorder(
        name,
        cassette_path(name),
        REAL_SENDS,
        list(REAL_KEYS.values()),
        BUDGET,
        expect_status=expect_status,
        meta={
            "sdk": {provider: installed_version(provider)},
            "accrue_commit": _commit(),
        },
    )
    failure: BaseException | None = None
    key = f"{provider.upper()}_API_KEY"
    with monkeypatch.context() as patch:
        isolate_provider_env(patch, {key: REAL_KEYS[key]})
        recorder.install(patch)
        try:
            yield recorder
        except (Exception, pytest.fail.Exception, pytest.skip.Exception) as exc:
            failure = exc
    if failure is not None and not recorder.problems():
        raise failure
    try:
        recorder.finish()
    except RecordRefused as refused:
        # Not chained: the original error can quote the provider unredacted.
        raise refused from None
    _recorded.append(f"{name}: {recorder.tokens} tokens")


def _commit() -> str:
    command = ["git", "-C", str(CONSTRAINTS.parent), "rev-parse", "--short=12", "HEAD"]
    return subprocess.run(command, capture_output=True, text=True).stdout.strip()


@pytest.fixture
def cassette(
    _block_network, _scrub_provider_env_vars, monkeypatch
) -> Iterator[Callable[..., contextlib.AbstractContextManager[Any]]]:
    """Open a cassette: ``with cassette("anthropic/realtime") as tape: ...``.

    Replaying, the network kill stays in place; the player replaces it inside
    the block and never holds a reference to the real ``send``. Recording,
    every response must have the status ``expect_status`` (200 unless given).
    """

    opened: list[str] = []
    entered: list[str] = []

    @contextlib.contextmanager
    def enter(name: str, inner: contextlib.AbstractContextManager[Any]) -> Iterator[Any]:
        entered.append(name)
        with inner as tape:
            yield tape

    def open_cassette(
        name: str, expect_status: int = 200
    ) -> contextlib.AbstractContextManager[Any]:
        provider = name.split("/")[0]
        if MODE == "record":
            refusal = record_refusal({**os.environ, **REAL_KEYS}, provider)
            if refusal is not None:
                pytest.fail(refusal, pytrace=False)
            opened.append(name)
            return enter(name, recording(name, expect_status, monkeypatch))
        path = cassette_path(name)
        reason = skip_reason(provider)
        if reason is not None and not strict():
            pytest.skip(reason)
        if installed_version(provider) is None:
            pytest.fail(f"ACCRUE_REPLAY_STRICT is set and {reason}", pytrace=False)
        recorded = Cassette.load(path, name)
        opened.append(name)
        return enter(name, replaying(recorded, monkeypatch))

    yield open_cassette
    assert entered == opened, "a cassette was opened without `with`, so nothing was checked"


def publishable(text: str, keys: list[str]) -> str:
    """*text* with provider ids replaced, or nothing of it if that is not enough."""
    text = Redactor().text(text)
    if contains_key(text, keys) or scan(text):
        return "failed while recording (details withheld: they identify the account)"
    return text


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    """A mismatch or a refused recording fails the test even under ``xfail``.

    An expected failure is about what accrue makes of the response. Without this
    it would also swallow a changed request. While recording, a failure's text
    is cleaned: it can quote the provider, and the logs of CI are public.
    """
    report = (yield).get_result()
    exc = call.excinfo.value if call.excinfo else None
    while exc is not None and not isinstance(exc, (CassetteMismatch, RecordRefused)):
        exc = exc.__cause__ or exc.__context__
    if exc is not None and report.outcome == "skipped":
        report.outcome = "failed"
        report.longrepr = f"{type(exc).__name__}: {exc}"
        if hasattr(report, "wasxfail"):
            del report.wasxfail
    if MODE == "record" and report.longrepr:
        report.longrepr = publishable(str(report.longrepr), list(REAL_KEYS.values()))


def pytest_terminal_summary(terminalreporter):
    """List wording drift after a replay, and tokens spent after a recording."""
    if MODE == "record":
        terminalreporter.section("replay: recorded")
        for line in _recorded:
            terminalreporter.write_line(line)
        terminalreporter.write_line(f"total: {BUDGET.spent} tokens, ceiling {BUDGET.ceiling}")
    if _prose_drift:
        title = f"replay: prompt wording drift in {len(_prose_drift)} requests (passes)"
        terminalreporter.section(title, yellow=True, bold=True)
        terminalreporter.write_line("- recorded wording, + wording sent now")
        # One wording change usually reaches every scenario: show it once.
        by_change: dict[str, list[str]] = {}
        for drift in _prose_drift:
            where, _, changed = drift.partition("\n")
            names = by_change.setdefault(changed, [])
            if where not in names:
                names.append(where)
        for changed, names in by_change.items():
            for line in [*names, *changed.split("\n")]:
                terminalreporter.write_line(line)
        if os.environ.get("GITHUB_ACTIONS"):
            # Shown on the run's page: nobody reads the log of a green job.
            names = ", ".join(sorted({d.split()[0] for d in _prose_drift}))
            terminalreporter.write_line(
                f"::warning title=Prompt wording drift::{names}: the prompt differs from the "
                "recording. Read the diff in the job log; re-record if it matters."
            )
