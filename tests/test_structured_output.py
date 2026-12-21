"""Schema-bound JSON instruments: declared schemas, request payloads, strict parsing."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

import structured_output as so
from measurement_contract import AUXILIARY_FIELDS, SCORE_WEIGHTS


def test_every_declared_evaluator_and_agentic_schema_covers_its_contract_fields():
    for (task_type, subtype), weights in SCORE_WEIGHTS.items():
        if task_type in ("planning_execution", "iterative_revision", "critique_improvement"):
            schema = so.agentic_schema(task_type)
        else:
            schema = so.evaluation_schema(task_type, subtype)
        assert set(schema["required"]) == set(weights) | set(AUXILIARY_FIELDS[(task_type, subtype)])
        assert schema["additionalProperties"] is False
        assert set(schema["properties"]) == set(schema["required"])
    assert set(so.agentic_schema("constraint_discovery")["required"]) == {
        "discovery_efficiency", "constraints_discoverable", "constraints_total",
        "question_quality", "question_coverage", "constraint_satisfaction",
        "beat_execution", "narrative_quality", "evidence",
    }
    with pytest.raises(so.StructuredOutputError):
        so.evaluation_schema("unknown_task", "default")
    with pytest.raises(so.StructuredOutputError):
        so.agentic_schema("unknown_agentic")


def test_response_format_is_a_strict_json_schema_payload():
    schema = so.evaluation_schema("theory_conversion")
    payload = so.structured_response_format("story_bench_evaluation", schema)
    assert payload == {
        "type": "json_schema",
        "json_schema": {"name": "story_bench_evaluation", "strict": True, "schema": schema},
    }
    with pytest.raises(so.StructuredOutputError):
        so.structured_response_format("bad name", schema)


def test_schema_bound_parser_rejects_prose_missing_extra_and_out_of_range_fields():
    schema = so.evaluation_schema("theory_conversion")
    valid = {
        "beats_score": 0.5, "preservation_score": 0.5, "structural_accuracy_score": 0.5,
        "tone_score": 0.5, "beats_present": 1, "beats_total": 2, "preserved_count": 1,
        "preserved_total": 2, "word_count_valid": True, "evidence": "ok",
    }
    assert so.parse_structured_object(json.dumps(valid), schema, "test") == valid
    # fenced JSON is the one tolerated wrapper
    assert so.parse_structured_object("```json\n" + json.dumps(valid) + "\n```", schema, "test") == valid
    for mutated in (
        "prose before " + json.dumps(valid),
        json.dumps({**valid, "unknown_extra": 1}),
        json.dumps({**valid, "beats_score": 1.5}),
        json.dumps({k: v for k, v in valid.items() if k != "evidence"}),
    ):
        with pytest.raises(so.StructuredOutputError):
            so.parse_structured_object(mutated, schema, "test")


def test_prose_assessment_validator_ignores_volunteered_band_and_checks_score():
    assert so.validate_prose_assessment({"score": 85, "band": "ok", "note": "x"}) == {"score": 85, "note": "x"}
    assert so.validate_prose_assessment({"score": 0}) == {"score": 0, "note": ""}
    for payload in ({"score": "eighty"}, {"score": 101}, {"score": 5, "note": 7}, []):
        with pytest.raises(so.StructuredOutputError):
            so.validate_prose_assessment(payload)


def test_evaluator_sends_response_format_and_parses_schema_bound_reply(monkeypatch):
    import evaluator as ev

    calls = []
    valid = {
        "beats_score": 0.5, "preservation_score": 0.5, "structural_accuracy_score": 0.5,
        "tone_score": 0.5, "beats_present": 1, "beats_total": 2, "preserved_count": 1,
        "preserved_total": 2, "word_count_valid": True, "evidence": "ok",
    }

    def create(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(valid)))],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5),
        )

    monkeypatch.setattr(ev, "require_paid_dispatch", lambda: None)
    monkeypatch.setattr(ev.EvalPromptBuilder, "build_eval_prompt", classmethod(lambda cls, *a, **k: "prompt"))
    instance = object.__new__(ev.BenchmarkEvaluator)
    instance.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    instance.evaluator_model = "anthropic/claude-haiku-5.5"
    instance.scoring_weights = None
    instance.word_count_method = "gaussian"
    result = instance.evaluate_generation(
        {"task_id": "t", "task_type": "theory_conversion", "subtype": "default", "context_budget_bytes": 100000},
        {"generation_id": "g", "model": "m", "sample_index": 0, "output": "text", "word_count": 1},
    )
    assert result.success and result.final_score is None
    assert calls[0]["response_format"]["type"] == "json_schema"
    assert calls[0]["response_format"]["json_schema"]["name"] == "story_bench_evaluation"
    assert calls[0]["response_format"]["json_schema"]["schema"]["required"]


def test_prose_judge_request_declares_schema_and_asks_once(monkeypatch):
    from story_rl import assessor

    captured = []
    monkeypatch.setattr(assessor, "_provider_key", lambda: ("OPENROUTER_API_KEY", "test"))

    def fake_with_retries(request):
        captured.append(request.data)
        return {"choices": [{"message": {"content": '{"score": 80, "note": "ok"}'}}]}

    monkeypatch.setattr(assessor, "_with_retries", fake_with_retries)
    reply = assessor._post_openrouter("judge prompt")
    body = json.loads(captured[0].decode())
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["name"] == "prose_assessment"
    assert body["response_format"]["json_schema"]["schema"]["required"] == ["score", "note"]
    assert assessor.parse(reply["choices"][0]["message"]["content"]).score == 80

    calls = []

    def malformed(prompt):
        calls.append(prompt)
        return {"choices": [{"message": {"content": "not json"}}]}

    monkeypatch.setattr(assessor, "_post_openrouter", malformed)
    with pytest.raises(assessor.JudgeError):
        assessor.parse_with_retry("opening", "continuation", "en")
    assert len(calls) == 1
