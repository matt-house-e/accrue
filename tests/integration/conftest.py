"""Integration tests call the real APIs, so they keep the shell's keys and network.

These fixtures override the autouse ones of the same name in ``tests/conftest.py``,
which scrub provider keys and block outbound HTTP for unit tests.
"""

import pytest


@pytest.fixture(autouse=True)
def _scrub_provider_env_vars():
    """Keep the real provider keys. Some Claude tests are gated on OPENAI_API_KEY."""


@pytest.fixture(autouse=True)
def _block_network():
    """Allow outbound HTTP."""
