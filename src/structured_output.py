"""Schema-bound structured-output helpers for the frozen JSON judge instruments.

The legacy evaluator and prose-judge paths used prompt-level JSON forcing plus a
permissive regex/parse-retry stack. This module declares the response shape for
each instrument from the measurement contract's field tables (the same tables
that validate stored judge results), emits an OpenAI-style `response_format`
payload for routes that support it, and validates the parsed object against the
same schema.

Route caveat: the OpenRouter OpenAI-compatible route this repository uses has no
confirmed structured-output parity in the retained evidence. Sending a
`response_format` payload is therefore a request, not a guarantee; the local
schema validation remains the binding parser. Changing these request/parse
instruments invalidates prior calibrated measurements, so a fresh re-baseline is
required (see docs/rebaseline-2026-12-21.md). No provider call is made here.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from jsonschema import Draft202012Validator, ValidationError

from measurement_contract import AUXILIARY_FIELDS, SCORE_WEIGHTS


class StructuredOutputError(ValueError):
    """The reply is not one JSON object matching the declared instrument schema."""


_REQUIRED_COUNT_FIELDS: frozenset[str] = frozenset(
    {
        "elements_found",
        "elements_total",
        "violations_found",
        "preserved_count",
        "preserved_total",
        "required_preserved_count",
        "required_preserved_total",
        "beats_present",
        "beats_total",
        "must_include_present",
        "must_include_total",
        "must_not_avoided",
        "must_not_total",
        "beat_reqs_satisfied",
        "beat_reqs_total",
        "cross_beat_satisfied",
        "cross_beat_total",
        "constraints_satisfied",
        "constraints_total",
        "beats_satisfied",
        "constraints_discoverable",
    }
)
_REQUIRED_BOOL_FIELDS: frozenset[str] = frozenset({"word_count_valid", "model_said_no_revision"})
_REQUIRED_LIST_FIELDS: frozenset[str] = frozenset({"failed_constraints", "failed_items"})
_REQUIRED_TEXT_FIELDS: frozenset[str] = frozenset({"evidence"})

CONSTRAINT_DISCOVERY_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": [
        "discovery_efficiency",
        "constraints_discoverable",
        "constraints_total",
        "question_quality",
        "question_coverage",
        "constraint_satisfaction",
        "beat_execution",
        "narrative_quality",
        "evidence",
    ],
    "properties": {
        "discovery_efficiency": {"type": "number", "minimum": 0, "maximum": 1},
        "constraints_discoverable": {"type": "integer", "minimum": 0},
        "constraints_total": {"type": "integer", "minimum": 0},
        "question_quality": {"type": "number", "minimum": 0, "maximum": 1},
        "question_coverage": {"type": "number", "minimum": 0, "maximum": 1},
        "constraint_satisfaction": {"type": "number", "minimum": 0, "maximum": 1},
        "beat_execution": {"type": "number", "minimum": 0, "maximum": 1},
        "narrative_quality": {"type": "number", "minimum": 0, "maximum": 1},
        "evidence": {"type": "string", "minLength": 1},
    },
}

# The request/response contract for the prose judge. The prompt asks for both
# fields; older replies that volunteered a band are still parsed and the band is
# ignored (never believed) by validate_prose_assessment.
PROSE_ASSESSMENT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "required": ["score", "note"],
    "properties": {
        "score": {"type": "integer", "minimum": 0, "maximum": 100},
        "note": {"type": "string", "maxLength": 120},
    },
}


def _property_schema(field: str) -> dict[str, Any]:
    if field in _REQUIRED_TEXT_FIELDS:
        return {"type": "string", "minLength": 1}
    if field in _REQUIRED_BOOL_FIELDS:
        return {"type": "boolean"}
    if field in _REQUIRED_LIST_FIELDS:
        return {"type": "array", "items": {"type": "string", "minLength": 1}}
    if field in _REQUIRED_COUNT_FIELDS:
        return {"type": "integer", "minimum": 0}
    # Every other declared field in these tables is a normalized 0..1 score.
    return {"type": "number", "minimum": 0, "maximum": 1}


def _object_schema(score_fields: Mapping[str, Any], auxiliary_fields: set[str]) -> dict[str, Any]:
    fields = [*score_fields, *sorted(auxiliary_fields)]
    properties = {name: _property_schema(name) for name in fields}
    return {
        "type": "object",
        "additionalProperties": False,
        "required": fields,
        "properties": properties,
    }


def evaluation_schema(task_type: str, subtype: str | None = None) -> dict[str, Any]:
    """The declared response schema for a standard evaluator task/subtype."""
    resolved_subtype = subtype or ("default" if task_type != "beat_revision" else None)
    key = (task_type, resolved_subtype)
    if key not in SCORE_WEIGHTS or key not in AUXILIARY_FIELDS:
        raise StructuredOutputError(f"no declared evaluator response schema for {task_type}/{resolved_subtype}")
    return _object_schema(SCORE_WEIGHTS[key], AUXILIARY_FIELDS[key])


def agentic_schema(agentic_type: str) -> dict[str, Any]:
    """The declared response schema for an agentic evaluator type."""
    if agentic_type == "constraint_discovery":
        return CONSTRAINT_DISCOVERY_SCHEMA
    key = (agentic_type, "default")
    if key not in SCORE_WEIGHTS or key not in AUXILIARY_FIELDS:
        raise StructuredOutputError(f"no declared agentic response schema for {agentic_type}")
    return _object_schema(SCORE_WEIGHTS[key], AUXILIARY_FIELDS[key])


def structured_response_format(name: str, schema: Mapping[str, Any]) -> dict[str, Any]:
    """OpenAI-style json_schema response_format payload for a declared schema."""
    if not isinstance(name, str) or not name or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for ch in name):
        raise StructuredOutputError(f"invalid structured-output schema name {name!r}")
    return {
        "type": "json_schema",
        "json_schema": {"name": name, "strict": True, "schema": dict(schema)},
    }


def parse_json_object(text: str) -> dict[str, Any]:
    """Parse one JSON object, tolerating a single surrounding code fence only."""
    if not isinstance(text, str) or not text.strip():
        raise StructuredOutputError("no JSON content")
    candidate = text.strip()
    if candidate.startswith("```"):
        lines = candidate.splitlines()
        if len(lines) < 2 or not lines[-1].strip().startswith("```"):
            raise StructuredOutputError("no JSON object: unterminated code fence")
        candidate = "\n".join(lines[1:-1]).strip()
    try:
        payload = json.loads(candidate)
    except (ValueError, RecursionError) as exc:
        raise StructuredOutputError(f"no JSON object: {candidate[:160]!r}") from exc
    if not isinstance(payload, dict):
        raise StructuredOutputError("JSON reply is not one object")
    return payload


def validate_payload(payload: Mapping[str, Any], schema: Mapping[str, Any], label: str) -> dict[str, Any]:
    """Validate one parsed object against its declared schema, or fail loudly."""
    if not isinstance(payload, Mapping):
        raise StructuredOutputError(f"{label} must be one JSON object")
    validator = Draft202012Validator(schema)
    errors = sorted(validator.iter_errors(dict(payload)), key=lambda error: list(error.path))
    if errors:
        first: ValidationError = errors[0]
        location = ".".join(str(part) for part in first.path) or "<root>"
        raise StructuredOutputError(f"{label} does not match schema at {location}: {first.message}")
    return dict(payload)


def parse_structured_object(text: str, schema: Mapping[str, Any], label: str) -> dict[str, Any]:
    """Parse and schema-validate one instrument response from model text."""
    return validate_payload(parse_json_object(text), schema, label)


def validate_prose_assessment(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the prose judge's score; extra volunteered keys (e.g. band) stay ignored."""
    if not isinstance(payload, Mapping):
        raise StructuredOutputError("prose assessment must be one JSON object")
    score = payload.get("score")
    if type(score) is not int or not 0 <= score <= 100:
        raise StructuredOutputError(f"judge score is not an int in 0..100: {score!r}")
    note = payload.get("note", "")
    if not isinstance(note, str):
        raise StructuredOutputError(f"judge note is not text: {note!r}")
    return {"score": score, "note": note}
