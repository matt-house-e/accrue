"""Strict schemas for ``default: None`` fields and ``__`` internal fields.

A strict decoder can only emit what the schema allows, so a field meant to come
back empty has to be nullable in the schema, and an internal field has to be a
declared property (the schema sets ``additionalProperties: false``).
"""

from __future__ import annotations

import json
import logging
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from accrue import LLMStep
from accrue.schemas.field_spec import FieldSpec
from accrue.steps.base import StepContext
from accrue.steps.prompt_builder import build_prompt
from accrue.steps.providers.base import LLMResponse
from accrue.steps.schema_builder import (
    allowed_enum,
    build_json_schema,
    build_response_model,
    default_type_mismatch,
    is_nullable,
)


def _schema(specs: dict[str, FieldSpec]) -> dict:
    return build_json_schema(specs)["json_schema"]["schema"]


def _null_allowed(prop: dict) -> bool:
    return {"type": "null"} in prop.get("anyOf", [])


# -- A: default None makes a field nullable ------------------------------------


class TestNullableDefault:
    def test_is_nullable_only_for_explicit_none(self):
        assert is_nullable(FieldSpec(prompt="p", default=None))
        assert not is_nullable(FieldSpec(prompt="p"))
        assert not is_nullable(FieldSpec(prompt="p", default="Unknown"))
        assert not is_nullable(FieldSpec(prompt="p", type="Number", default=0))

    @pytest.mark.parametrize("type_", ["String", "Number", "Boolean", "Date", "List[String]"])
    def test_default_none_allows_null_and_stays_required(self, type_):
        schema = _schema({"f": FieldSpec(prompt="p", type=type_, default=None)})
        assert _null_allowed(schema["properties"]["f"])
        assert schema["required"] == ["f"]
        assert schema["properties"]["f"]["description"] == "p"

    def test_enum_default_none_is_literal_or_null(self):
        schema = _schema({"f": FieldSpec(prompt="p", enum=["A", "B"], default=None)})
        branches = schema["properties"]["f"]["anyOf"]
        assert {"enum": ["A", "B"], "type": "string"} in branches
        assert {"type": "null"} in branches

    def test_no_default_and_non_none_default_unchanged(self):
        schema = _schema(
            {
                "a": FieldSpec(prompt="p", type="Number"),
                "b": FieldSpec(prompt="p", type="Number", default=0),
            }
        )
        assert schema["properties"]["a"]["type"] == "number"
        assert schema["properties"]["b"]["type"] == "number"
        assert not _null_allowed(schema["properties"]["a"])

    def test_model_accepts_null_only_where_nullable(self):
        model = build_response_model(
            {
                "n": FieldSpec(prompt="p", type="Number", default=None),
                "m": FieldSpec(prompt="p", type="Number"),
            }
        )
        assert model.model_validate({"n": None, "m": 1}).model_dump() == {"n": None, "m": 1.0}
        with pytest.raises(ValidationError):
            model.model_validate({"n": 1, "m": None})
        with pytest.raises(ValidationError):
            model.model_validate({"m": 1})  # still required

    def test_step_returns_none_for_null_on_strict_path(self):
        step = LLMStep(
            "s",
            fields={
                "employees": {"prompt": "Employee count", "type": "Number", "default": None},
                "tier": {"prompt": "Tier", "enum": ["Low", "High"], "default": None},
            },
        )
        assert step._use_structured_outputs
        result = step.parse_response(
            LLMResponse(content=json.dumps({"employees": None, "tier": None}))
        )
        assert result.values == {"employees": None, "tier": None}

    def test_anthropic_warns_above_union_limit(self, caplog):
        fields = {f"f{i}": {"prompt": "p", "default": None} for i in range(17)}
        with caplog.at_level(logging.WARNING):
            LLMStep("s", fields=fields, model="claude-haiku-5-5")
        assert "at most 16" in caplog.text

    def test_anthropic_no_warning_at_limit_or_other_provider(self, caplog):
        at_limit = {f"f{i}": {"prompt": "p", "default": None} for i in range(16)}
        over = {f"f{i}": {"prompt": "p", "default": None} for i in range(17)}
        with caplog.at_level(logging.WARNING):
            LLMStep("a", fields=at_limit, model="claude-haiku-5-5")
            LLMStep("b", fields=over)  # OpenAI
            LLMStep("c", fields=over, model="claude-haiku-5-5", structured_outputs=False)
        assert "at most 16" not in caplog.text


# -- B: __ internal fields are in the strict schema ----------------------------


class TestInternalFieldsInSchema:
    SPECS = {
        "__company_context": FieldSpec(prompt="Company background"),
        "company_size": FieldSpec(prompt="Size", enum=["SMB", "Enterprise"]),
    }

    def test_internal_field_is_a_declared_required_property(self):
        schema = _schema(self.SPECS)
        assert schema["additionalProperties"] is False
        assert set(schema["properties"]) == {"__company_context", "company_size"}
        assert set(schema["required"]) == {"__company_context", "company_size"}
        prop = schema["properties"]["__company_context"]
        assert prop["type"] == "string"
        assert prop["description"] == "Company background"

    def test_internal_name_cannot_collide_with_real_field(self):
        specs = {
            "__ctx": FieldSpec(prompt="internal"),
            "internal_ctx": FieldSpec(prompt="visible"),
        }
        model = build_response_model(specs)
        dumped = model.model_validate({"__ctx": "a", "internal_ctx": "b"}).model_dump(by_alias=True)
        assert dumped == {"__ctx": "a", "internal_ctx": "b"}

    def test_parse_response_keeps_internal_value_on_strict_path(self):
        step = LLMStep(
            "research",
            fields={k: v.model_dump(exclude_unset=True) for k, v in self.SPECS.items()},
        )
        assert step._use_structured_outputs
        result = step.parse_response(
            LLMResponse(
                content=json.dumps({"__company_context": "Makes widgets", "company_size": "SMB"})
            )
        )
        assert result.values == {"__company_context": "Makes widgets", "company_size": "SMB"}

    def test_internal_field_is_validated_on_strict_path(self):
        step = LLMStep("s", fields={"__n": {"prompt": "p", "type": "Number"}, "x": "p"})
        with pytest.raises(ValidationError):
            step.parse_response(LLMResponse(content=json.dumps({"__n": "lots", "x": "y"})))

    def test_json_object_path_still_passes_internal_fields_through(self):
        step = LLMStep(
            "s", fields={"__ctx": "p", "x": "p"}, client=AsyncMock(), structured_outputs=False
        )
        result = step.parse_response(LLMResponse(content=json.dumps({"__ctx": "c", "x": "y"})))
        assert result.values == {"__ctx": "c", "x": "y"}

    async def test_chain_reaches_downstream_step(self):
        """The internal value is in StepResult.values, which feeds prior_results."""
        client = AsyncMock()
        client.complete = AsyncMock(
            return_value=LLMResponse(
                content=json.dumps({"__company_context": "Makes widgets", "company_size": "SMB"})
            )
        )
        step = LLMStep(
            "research",
            fields={"__company_context": "Background", "company_size": "Size"},
            client=client,
            structured_outputs=True,
        )
        ctx = StepContext(row={"company": "Acme"}, fields={}, prior_results={})
        result = await step.run(ctx)
        assert result.values["__company_context"] == "Makes widgets"
        sent = client.complete.call_args.kwargs["response_format"]["json_schema"]["schema"]
        assert "__company_context" in sent["properties"]


# -- C: the output rules agree with the schema ---------------------------------


class TestOutputRules:
    def test_strict_no_default_does_not_ask_for_null(self):
        specs = {"n": FieldSpec(prompt="p", type="Number")}
        system = build_prompt(specs, {}, structured_outputs=True).system
        assert "null" not in system
        assert '"Unable to determine"' in system

    def test_json_object_no_default_text_unchanged(self):
        specs = {"n": FieldSpec(prompt="p", type="Number")}
        system = build_prompt(specs, {}).system
        assert (
            '- If you genuinely cannot determine a value, return "Unable to determine" '
            "for String fields, null for other types." in system
        )

    def test_default_none_renders_as_null(self):
        specs = {"n": FieldSpec(prompt="p", type="Number", default=None)}
        system = build_prompt(specs, {}, structured_outputs=True).system
        assert "<default>null</default>" in system
        assert "<default>None</default>" not in system
        assert "A default of null means: return JSON null" in system

    def test_null_rule_only_when_a_default_is_none(self):
        specs = {"s": FieldSpec(prompt="p", default="Unknown")}
        system = build_prompt(specs, {}, structured_outputs=True).system
        assert "<default>Unknown</default>" in system
        assert "JSON null" not in system

    def test_step_passes_structured_outputs_to_prompt(self):
        strict = LLMStep("a", fields={"n": {"prompt": "p", "type": "Number"}})
        loose = LLMStep(
            "b", fields={"n": {"prompt": "p", "type": "Number"}}, structured_outputs=False
        )
        assert "null for other types" not in strict.row_independent_system()
        assert "null for other types" in loose.row_independent_system()


# -- enum fields accept their default ------------------------------------------


class TestEnumDefault:
    def test_non_member_default_appended_last(self):
        spec = FieldSpec(prompt="p", enum=["Low", "Medium", "High"], default="Unknown")
        assert allowed_enum(spec) == ["Low", "Medium", "High", "Unknown"]
        prop = _schema({"f": spec})["properties"]["f"]
        assert prop["enum"] == ["Low", "Medium", "High", "Unknown"]

    def test_member_default_not_duplicated(self):
        spec = FieldSpec(prompt="p", enum=["Low", "High"], default="Low")
        assert _schema({"f": spec})["properties"]["f"]["enum"] == ["Low", "High"]

    def test_case_only_difference_is_appended(self):
        spec = FieldSpec(prompt="p", enum=["Low", "High"], default="low")
        assert allowed_enum(spec) == ["Low", "High", "low"]

    def test_no_default_or_none_default_keeps_enum(self):
        assert allowed_enum(FieldSpec(prompt="p", enum=["A"])) == ["A"]
        prop = _schema({"f": FieldSpec(prompt="p", enum=["A", "B"], default=None)})["properties"][
            "f"
        ]
        assert {"enum": ["A", "B"], "type": "string"} in prop["anyOf"]
        assert {"type": "null"} in prop["anyOf"]

    def test_prompt_lists_the_default(self):
        specs = {"f": FieldSpec(prompt="p", enum=["Low", "High"], default="Unknown")}
        system = build_prompt(specs, {}, structured_outputs=True).system
        assert "<enum>Low, High, Unknown</enum>" in system
        assert "MUST match one of the listed options" in system

    def test_model_accepts_default_and_apply_defaults_keeps_it(self):
        step = LLMStep(
            "s", fields={"risk": {"prompt": "p", "enum": ["Low", "High"], "default": "Unknown"}}
        )
        result = step.parse_response(LLMResponse(content=json.dumps({"risk": "Unknown"})))
        assert result.values == {"risk": "Unknown"}
        with pytest.raises(ValidationError):
            step.parse_response(LLMResponse(content=json.dumps({"risk": "Medium"})))

    def test_manifest_enum_includes_default(self):
        from accrue.core.manifest import _introspect_field

        step = LLMStep(
            "s", fields={"risk": {"prompt": "p", "enum": ["Low", "High"], "default": "Unknown"}}
        )
        assert _introspect_field(step, "risk") == ("enum", ["Low", "High", "Unknown"], "p")


class TestDefaultTypeMismatch:
    @pytest.mark.parametrize(
        ("type_", "default", "bad"),
        [
            ("Number", "N/A", True),
            ("Number", True, True),
            ("Number", 0, False),
            ("Number", 1.5, False),
            ("Boolean", "no", True),
            ("Boolean", False, False),
            ("String", "Unknown", False),
            ("List[String]", "none", True),
            ("List[String]", [], False),
            ("JSON", {}, False),
        ],
    )
    def test_detects_defaults_the_schema_rejects(self, type_, default, bad):
        assert default_type_mismatch(FieldSpec(prompt="p", type=type_, default=default)) is bad

    def test_none_and_unset_never_mismatch(self):
        assert not default_type_mismatch(FieldSpec(prompt="p", type="Number", default=None))
        assert not default_type_mismatch(FieldSpec(prompt="p", type="Number"))

    def test_warns_on_strict_path_only(self, caplog):
        fields = {"n": {"prompt": "p", "type": "Number", "default": "N/A"}}
        with caplog.at_level(logging.WARNING):
            LLMStep("loose", fields=fields, structured_outputs=False)
        assert "does not fit" not in caplog.text
        with caplog.at_level(logging.WARNING):
            LLMStep("strict", fields=fields)
        assert "'strict'" in caplog.text and "does not fit" in caplog.text
