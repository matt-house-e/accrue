"""The ``cassette`` fixture. See ``tests/replay/README.md``."""

from __future__ import annotations

import contextlib
import importlib.metadata
import importlib.util
import os
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import ModuleType

import pytest

from ._cassette import Cassette, CassetteMismatch, Player, cassette_path

#: ``provider`` (the cassette's directory) to its SDK's module and distribution.
SDKS = {
    "anthropic": ("anthropic", "anthropic"),
    "openai": ("openai", "openai"),
    "google": ("google.genai", "google-genai"),
}

KEY_VARS = ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GOOGLE_API_KEY")

CONSTRAINTS = Path(__file__).parent / "constraints.txt"

_prose_drift: list[str] = []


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


@pytest.fixture
def cassette(
    _block_network, _scrub_provider_env_vars, monkeypatch
) -> Iterator[Callable[[str], contextlib.AbstractContextManager[Player]]]:
    """Open a cassette: ``with cassette("anthropic/realtime") as tape: ...``.

    The network kill stays in place; the player replaces it inside the block
    and never holds a reference to the real ``send``.
    """

    opened: list[str] = []
    entered: list[str] = []

    @contextlib.contextmanager
    def enter(name: str, recorded: Cassette) -> Iterator[Player]:
        entered.append(name)
        with replaying(recorded, monkeypatch) as player:
            yield player

    def open_cassette(name: str) -> contextlib.AbstractContextManager[Player]:
        provider = name.split("/")[0]
        path = cassette_path(name)
        reason = skip_reason(provider)
        if reason is not None and not strict():
            pytest.skip(reason)
        if installed_version(provider) is None:
            pytest.fail(f"ACCRUE_REPLAY_STRICT is set and {reason}", pytrace=False)
        recorded = Cassette.load(path, name)
        opened.append(name)
        return enter(name, recorded)

    yield open_cassette
    assert entered == opened, "a cassette was opened without `with`, so nothing was checked"


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    """A cassette mismatch fails the test even under ``xfail``.

    An expected failure is about what accrue makes of the response. Without this
    it would also swallow a changed request.
    """
    report = (yield).get_result()
    exc = call.excinfo.value if call.excinfo else None
    while exc is not None and not isinstance(exc, CassetteMismatch):
        exc = exc.__cause__ or exc.__context__
    if exc is not None and report.outcome == "skipped":
        report.outcome = "failed"
        report.longrepr = f"{type(exc).__name__}: {exc}"
        if hasattr(report, "wasxfail"):
            del report.wasxfail


def pytest_terminal_summary(terminalreporter):
    """List prompt wording that no longer matches its cassette."""
    if _prose_drift:
        terminalreporter.section("replay: prompt wording drift (passes)")
        for line in _prose_drift:
            terminalreporter.write_line(line)
