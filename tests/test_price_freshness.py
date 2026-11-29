"""The skill's price table: the one home for exact per-model prices.

``plugins/accrue/skills/accrue-data-enrichment/references/providers.md`` carries a "Last verified"
date on every row.  The monthly maintenance sweep re-checks the providers'
pricing and deprecation pages and refreshes those dates; if it stops doing
so, the scheduled-only test below fails so stale prices don't go unnoticed.

The format test runs on every commit, so a PR that breaks the table's shape
fails at once rather than at the next weekly run.
"""

from __future__ import annotations

import datetime as dt
import re
from pathlib import Path

import pytest

TABLE = (
    Path(__file__).resolve().parent.parent
    / "plugins"
    / "accrue"
    / "skills"
    / "accrue-data-enrichment"
    / "references"
    / "providers.md"
)
MAX_AGE_DAYS = 120

pytestmark = pytest.mark.skipif(not TABLE.exists(), reason="not running from a source checkout")


def _price_rows() -> list[tuple[str, str]]:
    """``(model, last_verified)`` for every row of the "Models and prices" table."""
    lines = TABLE.read_text(encoding="utf-8").splitlines()
    header = next(
        (i for i, line in enumerate(lines) if line.startswith("|") and "Last verified" in line),
        None,
    )
    assert header is not None, f"No table with a 'Last verified' column in {TABLE.name}"
    cols = [c.strip() for c in lines[header].strip("|").split("|")]
    date_col = cols.index("Last verified")
    rows = []
    for line in lines[header + 2 :]:
        if not line.startswith("|"):
            break
        cells = [c.strip() for c in line.strip("|").split("|")]
        rows.append((cells[0].strip("`"), cells[date_col]))
    return rows


def test_price_table_dates_are_iso() -> None:
    rows = _price_rows()
    assert rows, "The price table has no rows"
    for model, date in rows:
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", date), f"{model}: bad date {date!r}"
        dt.date.fromisoformat(date)


@pytest.mark.scheduled
def test_price_table_verified_recently() -> None:
    today = dt.date.today()
    stale = [
        f"{model} (last verified {date})"
        for model, date in _price_rows()
        if (today - dt.date.fromisoformat(date)).days > MAX_AGE_DAYS
    ]
    assert not stale, (
        f"Prices not verified in {MAX_AGE_DAYS} days in {TABLE.name}: {', '.join(stale)}. "
        "Has the monthly maintenance sweep stopped running? Check the providers' "
        "pricing and deprecation pages, update the rows, and set today's date."
    )
