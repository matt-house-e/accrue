"""Shared pytest fixtures for accrue tests.

Auto-isolates the on-disk cache.

``EnrichmentConfig.cache_dir`` defaults to the relative string ``.accrue``.
With ``enable_caching`` now defaulting to True, every test that
constructs a default config writes to ``./.accrue/cache.db`` — and that
file persists across tests, causing cache hits to leak state.

We can't cleanly patch the default itself: ``@dataclass`` binds field
defaults into ``__init__.__defaults__`` at class creation, so a
``monkeypatch.setattr`` on ``__dataclass_fields__["cache_dir"].default``
is a no-op for fresh ``EnrichmentConfig()`` calls. Instead we change
the cwd per test so the relative path resolves to a fresh location.
This is broader scope than ideal, but it's reliable, doesn't touch
library code, and accrue's tests don't currently read fixtures by
relative path (they use absolute paths or ``tmp_path``).

Tests that need a specific cache location can still pass
``cache_dir=str(tmp_path / "x")`` to override.
"""

from __future__ import annotations

import importlib

import pytest


@pytest.fixture(autouse=True)
def _isolate_cache_dir(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)


@pytest.fixture(autouse=True)
def _isolate_xdg_dirs(tmp_path, monkeypatch):
    """Scope XDG-backed defaults (cache_dir, checkpoint_dir) to a per-test tmp dir.

    ``EnrichmentConfig`` defaults ``cache_dir`` to ``$XDG_CACHE_HOME/accrue`` and
    ``checkpoint_dir`` to ``$XDG_STATE_HOME/accrue`` via ``default_factory``.
    Without isolation, every test sharing the developer's real XDG dirs would see
    cache + checkpoint state bleed between runs — causing spurious cache hits and
    ``complete``-mock-call-count == 0 failures.

    Tests that explicitly pass ``cache_dir=`` / ``checkpoint_dir=`` are unaffected.
    The ``TestXdg*`` classes in ``test_config.py`` / ``test_checkpoint.py`` set
    these vars themselves inside the test body, which overrides this fixture's
    values for that test (monkeypatch is stack-scoped).
    """
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg-cache"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "xdg-state"))


@pytest.fixture(autouse=True)
def _scrub_provider_env_vars(monkeypatch):
    """Remove real provider keys and substitute a dummy so non-empty checks pass.

    Unit tests must never read credentials from the developer's shell.
    This fixture scrubs all known provider env vars and injects a clearly
    fake OpenAI key so code paths that assert ``key != ""`` still reach
    the mock layer rather than blowing up at key-validation time.
    """
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_API_KEY", "test-mock-key-not-real")


@pytest.fixture(autouse=True)
def _block_network(monkeypatch):
    """Raise on any real outbound HTTP in unit tests.

    Patches the sync and async ``send`` methods of *every* HTTP client library a
    provider SDK might be using, so accidental real API calls fail loudly with a
    clear message rather than hanging or leaking billing charges.

    ``openai>=3`` switched from ``httpx`` to the ``httpx2`` package, while
    ``anthropic`` and ``google-genai`` still ship ``httpx`` — so an install can
    legitimately have one, the other, or both. Patching only the first one found
    would leave the other's traffic unguarded without any test failing. Neither
    package is a direct accrue dependency, so both imports are optional.

    Integration tests that need real network access must be decorated with
    ``@pytest.mark.integration`` and kept under ``tests/integration/`` (excluded
    from the default pytest run via ``norecursedirs``).
    """
    _msg = (
        "Unit test attempted a real network call — "
        "mock the provider client or use pytest.mark.integration"
    )

    def _raise(self, *args, **kwargs):
        raise RuntimeError(_msg)

    patched = False
    for mod_name in ("httpx", "httpx2"):
        try:
            mod = importlib.import_module(mod_name)
        except ModuleNotFoundError:
            continue
        monkeypatch.setattr(mod.AsyncClient, "send", _raise)
        monkeypatch.setattr(mod.Client, "send", _raise)
        patched = True

    # google-genai sends async requests through aiohttp when it is installed.
    try:
        aiohttp = importlib.import_module("aiohttp")
    except ModuleNotFoundError:
        pass
    else:
        monkeypatch.setattr(aiohttp.ClientSession, "_request", _raise)

    if not patched:  # pragma: no cover — guards against a silently inert fixture
        raise RuntimeError("network block is inert: neither httpx nor httpx2 is installed")


# Tests marked ``scheduled`` run only in the weekly scheduled CI run, where
# test.yml sets ACCRUE_SCHEDULED=1.  They check things that go stale with time
# rather than with a diff (price-table dates), so a PR should not fail on them.
SCHEDULED_ENV = "ACCRUE_SCHEDULED"


def pytest_collection_modifyitems(config, items):
    import os

    if os.environ.get(SCHEDULED_ENV) == "1":
        return
    skip = pytest.mark.skip(reason=f"scheduled-only; set {SCHEDULED_ENV}=1 to run")
    for item in items:
        if "scheduled" in item.keywords:
            item.add_marker(skip)
