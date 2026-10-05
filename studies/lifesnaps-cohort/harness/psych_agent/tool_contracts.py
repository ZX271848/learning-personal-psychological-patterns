"""Shared tool argument contracts for native definitions and local dispatch.

These validate tool structure, not psychological meaning, authorized case IDs,
Python code, or the feature worker's dynamic numeric result contract.
"""
import re

from .client import _schema_issue
from .response_text import prepare_response_schema, is_prose_path


TOOL_ARGUMENT_VERSION = "role-tool-arguments-v1"


def _object(properties, required=()):
    return {"type": "object", "properties": properties, "required": list(required),
            "additionalProperties": False}


def _strings(maximum=None, minimum=0):
    schema = {"type": "array", "items": {"type": "string"}, "minItems": minimum}
    if maximum is not None:
        schema["maxItems"] = maximum
    return schema


def _text(maximum=None, minimum=0):
    schema = {"type": "string", "minLength": minimum}
    if maximum is not None:
        schema["maxLength"] = maximum
    return schema


def _enum(*values):
    return {"type": "string", "enum": list(values)}


CASE_IDS = {"anyOf": [_strings(), {"type": "null"}]}
FEATURE_IDS = _strings(8)
INSPECT = _object({"feature_ids": FEATURE_IDS, "case_ids": CASE_IDS,
                   "offset": {"type": "integer", "minimum": 0}, "limit": {"type": "integer", "minimum": 1, "maximum": 256}})
READ_ANALYSIS = _object({"result_id": _text(), "path": {"type": "array", "items": {"anyOf": [{"type": "string"}, {"type": "integer"}]}},
                        "offset": {"type": "integer", "minimum": 0}, "limit": {"type": "integer", "minimum": 1, "maximum": 256}}, ("result_id",))
ANALYSIS_SPEC = _object({"name": _text(120, 1), "description": _text(2000, 1), "code": _text(20000, 1),
    "checks": {"type": "array", "maxItems": 4, "items": _object({"data": {"type": "object", "additionalProperties": True},
                  "expected": {}}, ("data", "expected"))}}, ("name", "description", "code"))
MEASUREMENT_CONTRACT = _object({
    "window": _text(), "reference": _text(), "missing": _text(),
    "kind": _enum("scalar", "object"),
    "fields": {"type": "object", "additionalProperties": _object({
        "meaning": _text(), "unit": _text()}, ("meaning", "unit"))},
}, ("window", "reference", "missing", "kind", "fields"))
SPEC = _object({
    "name": _text(120, 1), "description": _text(2000, 1),
    "unit": _text(160, 1), "code": _text(20000, 1),
    # Observations and expected result components are dataset/method dependent.
    # Their data cleaning, finite/flat checks and execution stay in FeatureStore.
    "checks": {"type": "array", "maxItems": 4, "items": _object({
        "observation": {"type": "object", "additionalProperties": True},
        "expected": {}}, ("observation", "expected"))},
    "parent_feature_ids": _strings(4),
    "dependencies": {"type": "object", "additionalProperties": {"type": "string"}},
    "contract": MEASUREMENT_CONTRACT,
}, ("name", "description", "unit", "code"))

MAIN_TOOL_SCHEMAS = {
    "catalog": _object({"kind": _enum("data", "model", "lessons", "features", "analyses", "label_statistics", "model_relationships"), "query": _text(),
                        "scope": _enum("discovery", "validation", "development"), "case_ids": CASE_IDS,
                        "hypothesis_ids": _strings(4, 2), "offset": {"type": "integer", "minimum": 0}}),
    "request_features": _object({"question": _text(1600, 1), "case_ids": CASE_IDS,
                                  "feature_ids": FEATURE_IDS}, ("question",)),
    "inspect_feature": INSPECT,
    "read_analysis": READ_ANALYSIS,
    "submit_hypothesis": _object({
        "kind": _enum("natural", "phenomenon"), "explanation": _text(1600, 1),
        "portrait": _text(1800, 1), "direction": _enum("up", "down", "flat"),
        "polarity": _enum("support", "exclude"), "feature_ids": _strings(8, 1),
        "replace_ids": _strings(), "evidence_refs": _strings(),
        "revision_kind": _enum("new", "portrait_refinement", "explanation_revision", "unification"),
        "revision_of": {"anyOf": [_text(), {"type": "null"}]},
        # Stateful lineage rules decide which change kinds are appropriate.
        "change_kind": _text(), "change_summary": _text(),
    }, ("kind", "explanation", "portrait", "direction", "feature_ids")),
    "evaluate": _object({"candidate_ids": _strings(8)}),
    "finish": _object({"candidate_ids": _strings(), "note": _text(),
        "model_review_findings": {"type": "array", "maxItems": 4, "items": _object({
            "review_id": _text(160, 1), "conclusion": _enum("retain", "withdraw", "revise", "unresolved"),
            "reason": _text(1600, 1), "evidence_refs": CASE_IDS, "feature_ids": FEATURE_IDS},
            ("review_id", "conclusion", "reason", "evidence_refs", "feature_ids"))}}),
}

FEATURE_TOOL_SCHEMAS = {
    "str_replace_editor": _object({"command": _enum("view", "create", "str_replace"), "path": _text(),
        "file_text": _text(20000), "old_str": _text(20000), "new_str": _text(20000),
        "view_range": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2}}, ("command", "path")),
    "catalog": _object({"kind": _enum("data", "features", "analyses", "label_statistics"), "query": _text(),
                        "scope": _enum("discovery", "validation", "development"), "case_ids": CASE_IDS,
                        "offset": {"type": "integer", "minimum": 0}}),
    "read_cases": _object({
        "case_ids": CASE_IDS, "detail": {"type": "boolean"},
        "include_history": {"type": "boolean"}, "app_packages": _strings(12),
        # Preserve the handler's existing clamping/paging semantics.
        **{key: {"type": "integer"} for key in
           ("limit", "history_offset", "history_limit", "app_offset", "app_limit")},
    }),
    "develop_feature": _object({"spec": SPEC, "case_ids": CASE_IDS}, ("spec",)),
    "inspect_feature": INSPECT,
    "compare_features": _object({"feature_ids": _strings(4, 1), "case_ids": CASE_IDS,
        "scope": _enum("discovery", "development"),
        "fields": {"anyOf": [_strings(8), {"type": "null"}]}}, ("feature_ids",)),
    "run_analysis": _object({"path": _text(), "spec": ANALYSIS_SPEC, "program_id": _text(),
        "bindings": {"type": "object", "additionalProperties": {"type": "string"}},
        "params": {"type": "object", "additionalProperties": True},
        "scope": _enum("discovery", "development"), "case_ids": CASE_IDS,
        "include_observation": {"type": "boolean"}, "include_labels": {"type": "boolean"}}),
    "read_analysis": READ_ANALYSIS,
    "finish": _object({"feature_ids": FEATURE_IDS, "analysis_ids": _strings(8), "note": _text()}),
}
MAIN_TOOL_SCHEMAS = {key: prepare_response_schema(value) for key, value in MAIN_TOOL_SCHEMAS.items()}
FEATURE_TOOL_SCHEMAS = {key: prepare_response_schema(value) for key, value in FEATURE_TOOL_SCHEMAS.items()}
TOOL_SCHEMAS = {"main": MAIN_TOOL_SCHEMAS, "feature": FEATURE_TOOL_SCHEMAS}


class ToolArgumentError(ValueError):
    """A bounded structural error, with no argument values in its text."""


def validate_tool_arguments(role, tool, arguments):
    """Raise before dispatch; do not normalize, truncate, or mutate arguments."""
    registry = TOOL_SCHEMAS.get(role)
    if registry is None or tool not in registry:
        raise ToolArgumentError("tool: not available to this role")
    issue = _schema_issue(arguments, registry[tool], "arguments", text_length_multiplier=10)
    if issue is None:
        return
    path, rule = issue["path"], issue["category"]
    failed_schema = registry[tool]
    # The validator descends only declared properties, so this path contains
    # trusted field names and numeric list indexes, never user-created keys.
    for part in re.findall(r"\.([A-Za-z_]\w*)|\[(\d+)\]", path[len("arguments"):]):
        failed_schema = (failed_schema.get("properties", {}).get(part[0], {})
                         if part[0] else failed_schema.get("items", {}))
    if rule == "missing_required":
        # This name comes from our schema, never an untrusted extra key.
        path += "." + issue["fields"][0]
        rule = "required field"
    elif rule == "additional_properties":
        rule = "unknown fields are not accepted; use this tool's documented parameters"
    elif rule == "type":
        rule = "expected " + issue["expected"]
    elif rule == "enum":
        rule = "expected " + "|".join(failed_schema["enum"])
    elif rule == "any_of":
        choices = []
        for branch in failed_schema.get("anyOf", []):
            kind = branch.get("type", "value")
            if kind == "array":
                kind = "list of " + branch.get("items", {}).get("type", "value") + "s"
                if "maxItems" in branch:
                    kind += " (at most " + str(branch["maxItems"]) + " items)"
            choices.append(kind)
        rule = "expected " + " or ".join(choices)
    elif rule == "string_length" and is_prose_path(path):
        rule = "nonempty text, with at most 3000 words of local tolerance"
    elif rule in ("array_length", "string_length"):
        minimum, maximum = (("minItems", "maxItems") if rule == "array_length" else ("minLength", "maxLength"))
        unit = "items" if rule == "array_length" else "characters"
        lo, hi = failed_schema.get(minimum, 0), failed_schema.get(maximum)
        rule = (f"at most {hi} {unit}" if not lo and hi is not None else
                f"between {lo} and {hi} {unit}" if hi is not None else f"at least {lo} {unit}")
    else:
        rule = {"numeric_range": "number outside the allowed bounds"}.get(rule, rule)
    raise ToolArgumentError(path + ": " + rule)
