"""Pins the text of the generated prompt, so a wording change is a decision about the cache.

Regenerate with ``python -m tests.test_prompt_version --update``.
"""

from __future__ import annotations

import sys
from pathlib import Path

from accrue.schemas.field_spec import FieldSpec
from accrue.steps.prompt_builder import PROMPT_VERSION, build_prompt

GENERATED = Path(__file__).parent / "fixtures" / "generated_prompt.txt"
SHARED = Path(__file__).parent / "fixtures" / "shared_prompt.txt"

PLAIN = {"f": FieldSpec(prompt="p")}
EVERY_KEY = {
    "a": FieldSpec(
        prompt="p",
        type="Number",
        format="0.0",
        examples=["1.0"],
        bad_examples=["one"],
        default=0,
    ),
    "b": FieldSpec(prompt="p", enum=["x", "y"], default=None),
}
DEFAULT_ONLY = {"f": FieldSpec(prompt="p", default="none")}


def _generated_text() -> str:
    """The generated instructions in every variant, without the shared sections."""
    cases = {
        "plain": (PLAIN, {}),
        "plain, structured outputs": (PLAIN, {"structured_outputs": True}),
        "default": (DEFAULT_ONLY, {}),
        "every key, structured outputs": (EVERY_KEY, {"structured_outputs": True}),
        "header": (PLAIN, {"system_prompt_header": "Context here."}),
        "outside_knowledge=False": (PLAIN, {"outside_knowledge": False}),
        "list fields": ({}, {"field_names": ["f", "g"]}),
    }
    parts = [f"PROMPT_VERSION = {PROMPT_VERSION}"]
    for name, (specs, kwargs) in cases.items():
        system = build_prompt(specs, {}, **kwargs).system
        parts.append(f"===== {name} =====\n{system.split('<field_specifications>')[0].rstrip()}")
    return "\n\n".join(parts) + "\n"


def _shared_text() -> str:
    """Everything that also reaches a step with a custom ``system_prompt``."""
    prompt = build_prompt(
        EVERY_KEY, {"x": 1}, prior_results={"y": 2}, custom_system_prompt="CUSTOM PROMPT"
    )
    return f"===== system =====\n{prompt.system}\n\n===== user =====\n{prompt.user}\n"


GENERATED_CHANGED = """\
The generated prompt's text is not the pinned text. It is not part of the cache key,
only PROMPT_VERSION is, so choose:

  - The change could alter an answer: bump PROMPT_VERSION in
    accrue/steps/prompt_builder.py. Every step using the generated prompt re-runs once
    after users upgrade, at their cost. Add a CHANGELOG line under "Behaviour changes".
  - It could not (a typo, whitespace): leave PROMPT_VERSION. Cached answers are kept.

Either way, then update the pinned text in the same commit:
  python -m tests.test_prompt_version --update
"""

SHARED_CHANGED = """\
Text that also reaches steps with a custom system_prompt has changed. Their cache key has
no prompt version, so bumping PROMPT_VERSION does not re-run them. If the change could
alter an answer, give those steps something in the key too (see
_compute_step_cache_key in accrue/core/cache.py) and say so in the CHANGELOG. Then:
  python -m tests.test_prompt_version --update
"""


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def test_generated_prompt_text_is_pinned():
    assert _generated_text() == _read(GENERATED), GENERATED_CHANGED


def test_shared_prompt_text_is_pinned():
    assert _shared_text() == _read(SHARED), SHARED_CHANGED


if __name__ == "__main__":
    if sys.argv[1:] != ["--update"]:
        sys.exit("usage: python -m tests.test_prompt_version --update")
    GENERATED.write_text(_generated_text(), encoding="utf-8", newline="\n")
    SHARED.write_text(_shared_text(), encoding="utf-8", newline="\n")
