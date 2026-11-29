"""What the replay scenarios share: invented rows and one way to run a step."""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from accrue import EnrichmentConfig, EnrichmentHooks, LLMStep, Pipeline
from accrue.schemas.base import CostSummary, UsageInfo

from .conftest import MODE

#: Invented companies. No scenario takes rows from anywhere else.
ROWS = [
    {"company": "Northwind Example Ltd", "about": "Installs solar panels on warehouses."},
    {"company": "Harbour Sample Foods", "about": "Makes frozen fish pies for schools."},
    {"company": "Placeholder Rail Co", "about": "Repairs signalling on branch lines."},
]

#: One of each kind the schema builder treats differently.
FIELDS: dict[str, Any] = {
    "summary": {"prompt": "What the company does, in at most eight words"},
    "sector": {
        "prompt": "The company's sector",
        "enum": ["Energy", "Food", "Transport"],
        "default": "Other",
    },
    "customers": {"prompt": "Number of customers, if stated", "type": "Number", "default": None},
}


@dataclass
class Run:
    """What a pipeline run produced, in the form scenarios assert on."""

    rows: list[dict[str, Any]]
    errors: list[Any]
    cost: CostSummary
    usages: list[UsageInfo | None]


def run_step(step: LLMStep, rows: list[dict[str, Any]] | None = None, **config: Any) -> Run:
    """Run *step* alone, one row at a time, with no accrue caching or checkpoints."""
    # Row hooks run in threads, so they finish in any order: sort by row.
    usages: list[tuple[int, UsageInfo | None]] = []
    settings: dict[str, Any] = {
        "max_workers": 1,
        "enable_caching": False,
        "enable_progress_bar": False,
        # Retries are real either way; only the wait is cut short in a replay.
        "retry_base_delay": 1.0 if MODE == "record" else 0.001,
        **config,
    }
    result = Pipeline([step]).run(
        [dict(row) for row in (rows if rows is not None else ROWS[:1])],
        config=EnrichmentConfig(**settings),
        hooks=EnrichmentHooks(
            on_row_complete=lambda event: usages.append((event.row_index, event.usage))
        ),
    )
    return Run(
        list(result.data),
        result.errors,
        result.cost,
        [usage for _, usage in sorted(usages, key=lambda item: item[0])],
    )


def anthropic_answer(response: dict[str, Any]) -> Any:
    """The JSON the model returned, read from the raw recorded response."""
    return json.loads("".join(b["text"] for b in response["content"] if b["type"] == "text"))


def assert_anthropic_usage(run: Run, responses: list[dict[str, Any]], step: str = "facts") -> None:
    """Every usage figure equals one computed here from the recorded ``usage``.

    Nothing here imports the adapter: ``input_tokens`` excludes cached tokens,
    so a total has to add all four classes (#108).
    """
    total = dict.fromkeys(("input", "output", "write", "read", "all"), 0)
    assert len(run.usages) == len(responses), "one usage record per response"
    for row, (got, response) in enumerate(zip(run.usages, responses)):
        raw = response["usage"]
        want = {
            "input": raw["input_tokens"],
            "output": raw["output_tokens"],
            "write": raw.get("cache_creation_input_tokens") or 0,
            "read": raw.get("cache_read_input_tokens") or 0,
        }
        want["all"] = sum(want.values())
        assert got is not None, f"row {row} has no usage"
        _compare(f"row {row} UsageInfo", got, want, "")
        for key, value in want.items():
            total[key] += value
    _compare(f"StepUsage of step {step!r}", run.cost.steps[step], total, "")
    _compare("CostSummary", run.cost, total, "total_")


def _compare(where: str, got: Any, want: dict[str, int], prefix: str) -> None:
    names = {
        "input": f"{prefix}prompt_tokens",
        "output": f"{prefix}completion_tokens",
        "write": f"{prefix}cache_write_tokens",
        "read": f"{prefix}cache_read_tokens",
        "all": "total_tokens",
    }
    wrong = [
        f"{where}.{name} is {getattr(got, name)}, the recorded usage gives {want[key]}"
        for key, name in names.items()
        if getattr(got, name) != want[key]
    ]
    assert not wrong, "\n" + "\n".join(wrong)
