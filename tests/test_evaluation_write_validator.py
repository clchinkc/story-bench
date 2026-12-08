"""Behavioural controls for the write-time evaluation-row validator.

Each rule in the task has an accepting and a refusing case, and every refusal
asserts the offending field path.  Fixtures are temporary JSON files, so the
tests exercise serialised rows rather than in-memory objects only.
"""
import copy
import json

import pytest

from measurement_contract import PROTOCOL, digest, validate_evaluation_row
from results_db import ResultsDatabase

MATERIAL = "Maya discovers the photograph. EARLY CAUSE END."
_PROSE = "the photograph is discovered"
TASK = {"task_id": "easy", "task_type": "theory_conversion", "subtype": "default"}
WEIGHTS = ("beats_score", "preservation_score", "structural_accuracy_score", "tone_score")


def _load(tmp_path, payload, name="row.json"):
    """Round-trip a row through a temporary JSON fixture, as the writer does."""
    path = tmp_path / name
    path.write_text(json.dumps(payload), encoding="utf-8")
    return json.loads(path.read_text(encoding="utf-8"))


def _numeric(**overrides):
    results = dict.fromkeys(WEIGHTS, 0.5)
    results.update(overrides)
    return results


def _row(**overrides):
    base = {
        "record_id": "eval-1",
        "protocol": PROTOCOL,
        "task_hash": digest(TASK),
        "task_type": TASK["task_type"],
        "subtype": TASK["subtype"],
        "judge_snapshot": "judge/model@2026-09-21",
        "llm_results": _numeric(),
        "context_parts": {"output": MATERIAL},
    }
    base.update(overrides)
    return base


def _judged(**overrides):
    """One explicit criterion judgment with evidence that occurs in MATERIAL."""
    results = _numeric()
    results["beats_score"] = {
        "verdict": "satisfied",
        "rationale": "the photograph is discovered in the judged output",
        "evidence": ["Maya discovers the photograph"],
    }
    results.update(overrides)
    return _row(llm_results=results)


# --- Rule 1: judge identity ------------------------------------------------

@pytest.mark.parametrize("identity", ["judge/model@2026-09-21", "a" * 64, "sha256:" + "b" * 64])
def test_judge_identity_versioned_or_hashed_accepted(tmp_path, identity):
    row = _load(tmp_path, _row(judge_snapshot=identity))
    assert validate_evaluation_row(row) is row


@pytest.mark.parametrize("identity", ["fake-judge", "anthropic/claude-haiku-4.5", "", None])
def test_bare_judge_alias_refused(tmp_path, identity):
    row = _load(tmp_path, _row(judge_snapshot=identity))
    with pytest.raises(ValueError, match=r"judge_snapshot"):
        validate_evaluation_row(row)


def test_bare_evaluator_model_alias_refused(tmp_path):
    row = _load(tmp_path, _row(judge_snapshot="judge/model@2026-09-21",
                               evaluator_model="anthropic/claude-haiku-4.5"))
    with pytest.raises(ValueError, match=r"evaluator_model"):
        validate_evaluation_row(row)


# --- Rule 2: protocol and dataset manifest identity ------------------------

def test_protocol_and_manifest_hash_accepted(tmp_path):
    row = _load(tmp_path, _row())
    assert validate_evaluation_row(row) is row


@pytest.mark.parametrize("field", ["protocol", "task_hash"])
def test_missing_protocol_or_manifest_refused(tmp_path, field):
    payload = _row()
    del payload[field]
    row = _load(tmp_path, payload)
    with pytest.raises(ValueError, match=field):
        validate_evaluation_row(row)


def test_non_hash_manifest_refused(tmp_path):
    row = _load(tmp_path, _row(task_hash="easy"))
    with pytest.raises(ValueError, match=r"task_hash"):
        validate_evaluation_row(row)


# --- Rule 3: closed verdict vocabulary -------------------------------------

@pytest.mark.parametrize("verdict", ["satisfied", "violated", "unknown", "not_applicable"])
def test_declared_verdict_tokens_accepted(tmp_path, verdict):
    row = _load(tmp_path, _judged())
    row["llm_results"]["beats_score"]["verdict"] = verdict
    assert validate_evaluation_row(row) is row


@pytest.mark.parametrize("verdict", ["pass", "correct", "SATISFIED", 1, None])
def test_unknown_verdict_refused_and_not_coerced(tmp_path, verdict):
    row = _load(tmp_path, _judged())
    row["llm_results"]["beats_score"]["verdict"] = verdict
    with pytest.raises(ValueError, match=r"llm_results\.beats_score\.verdict"):
        validate_evaluation_row(row)
    assert row["llm_results"]["beats_score"]["verdict"] == verdict


# --- Rule 4: evidence is present and occurs in the judged material ---------

def test_matching_evidence_span_accepted(tmp_path):
    row = _load(tmp_path, _judged())
    assert validate_evaluation_row(row) is row
    assert validate_evaluation_row(row, judged_material=MATERIAL) is row


def test_missing_evidence_refused(tmp_path):
    payload = _judged()
    del payload["llm_results"]["beats_score"]["evidence"]
    row = _load(tmp_path, payload)
    with pytest.raises(ValueError, match=r"llm_results\.beats_score\.evidence"):
        validate_evaluation_row(row)


def test_non_matching_evidence_refused(tmp_path):
    row = _load(tmp_path, _judged())
    row["llm_results"]["beats_score"]["evidence"] = ["LATE PAYOFF END"]
    with pytest.raises(ValueError, match=r"evidence"):
        validate_evaluation_row(row)


def test_evidence_without_judged_material_refused(tmp_path):
    payload = _judged()
    del payload["context_parts"]
    row = _load(tmp_path, payload)
    with pytest.raises(ValueError, match=r"evidence"):
        validate_evaluation_row(row)


# --- Rule 5: numeric scores are finite and in range ------------------------

@pytest.mark.parametrize("value", [0, 0.5, 1, 0.0, 1.0])
def test_finite_in_range_scores_accepted(tmp_path, value):
    row = _load(tmp_path, _row(llm_results=_numeric(beats_score=value), final_score=value))
    assert validate_evaluation_row(row) is row


@pytest.mark.parametrize("value", ["NaN", True, False, 1.5, -0.1, 100, [0.5], {"score": 0.5}])
def test_non_numeric_boolean_or_out_of_range_scores_refused(tmp_path, value):
    row = _load(tmp_path, _row(llm_results=_numeric(beats_score=value)))
    with pytest.raises(ValueError, match=r"llm_results\.beats_score"):
        validate_evaluation_row(row)


@pytest.mark.parametrize("value", ["NaN", True, 100, -1, float("nan"), float("inf")])
def test_final_score_is_finite_and_in_range(tmp_path, value):
    row = _load(tmp_path, _row(final_score=value))
    with pytest.raises(ValueError, match=r"final_score"):
        validate_evaluation_row(row)


# --- Rule 6: no silent defaults; refusal names the field path --------------

def test_missing_member_refused_with_full_field_path(tmp_path):
    payload = _row()
    del payload["llm_results"]["beats_score"]
    row = _load(tmp_path, payload)
    with pytest.raises(ValueError) as caught:
        validate_evaluation_row(row, path="rows[3].evaluations[1]")
    message = str(caught.value)
    assert "rows[3].evaluations[1].llm_results.beats_score" in message
    assert "missing criterion" in message


def test_missing_member_is_not_filled_with_a_default(tmp_path):
    payload = _row()
    del payload["llm_results"]["beats_score"]
    row = _load(tmp_path, payload)
    before = copy.deepcopy(row)
    with pytest.raises(ValueError, match=r"beats_score"):
        validate_evaluation_row(row)
    assert row == before
    assert row["llm_results"].keys() == before["llm_results"].keys()


def test_admitted_row_is_unchanged_not_defaulted(tmp_path):
    row = _load(tmp_path, _row())
    before = copy.deepcopy(row)
    admitted = validate_evaluation_row(row)
    assert admitted == before
    assert admitted["llm_results"] == before["llm_results"]


# --- Rule 7: legacy labelling ----------------------------------------------

def test_legacy_row_labelled_at_write_time(tmp_path):
    payload = _row(protocol="legacy-2025-12", judge_snapshot="legacy-judge/model@2025-12")
    row = _load(tmp_path, payload)
    admitted = validate_evaluation_row(row)
    assert admitted["legacy"] is True
    assert "legacy" not in row


def test_unlabelled_legacy_row_cannot_pool_with_repaired_rows(tmp_path):
    payload = _row(protocol="legacy-2025-12", judge_snapshot="legacy-judge/model@2025-12")
    row = _load(tmp_path, payload)
    with pytest.raises(ValueError, match=r"legacy"):
        validate_evaluation_row(row, pool_has_repaired=True)


def test_labelled_legacy_row_can_pool_with_repaired_rows(tmp_path):
    payload = _row(protocol="legacy-2025-12", judge_snapshot="legacy-judge/model@2025-12",
                   legacy=True)
    row = _load(tmp_path, payload)
    admitted = validate_evaluation_row(row, pool_has_repaired=True)
    assert admitted["legacy"] is True


def test_non_boolean_legacy_label_refused(tmp_path):
    payload = _row(protocol="legacy-2025-12", judge_snapshot="legacy-judge/model@2025-12",
                   legacy="yes")
    row = _load(tmp_path, payload)
    with pytest.raises(ValueError, match=r"legacy"):
        validate_evaluation_row(row)


# --- R04 regression: unrelated dict plus a numeric score of 100 ------------

def test_R04_regression_nonempty_unrelated_dict_and_score_100_refused(tmp_path):
    """R04's confirmed shape: a nonempty unrelated dict and score 100 both earn credit."""
    row = _load(tmp_path, _row(llm_results={"unrelated": True}, final_score=100))
    with pytest.raises(ValueError) as caught:
        validate_evaluation_row(row)
    assert "llm_results.unrelated" in str(caught.value)


def test_R04_nonempty_unrelated_dict_refused(tmp_path):
    row = _load(tmp_path, _row(llm_results={"unrelated": True}))
    with pytest.raises(ValueError, match=r"llm_results\.unrelated"):
        validate_evaluation_row(row)


def test_R04_numeric_score_100_refused(tmp_path):
    row = _load(tmp_path, _row(final_score=100))
    with pytest.raises(ValueError, match=r"final_score"):
        validate_evaluation_row(row)


# --- The existing writer is the enforcement point --------------------------

def test_writer_refuses_forbidden_row_and_accepts_repaired_row(tmp_path, fixture_records):
    manifest, data = fixture_records(tasks=("easy",))
    db_path = tmp_path / "benchmark_results.json"
    db = ResultsDatabase(db_path, assignment_manifest=manifest)
    db.add_generation(copy.deepcopy(data["generations"][0]))
    before_refusal = db_path.read_bytes()

    forbidden = copy.deepcopy(data["evaluations"][0])
    forbidden["record_id"] = "eval-forbidden"
    forbidden["llm_results"] = {"unrelated": True}
    forbidden["final_score"] = 100
    with pytest.raises(ValueError, match=r"llm_results|final_score"):
        db.add_evaluation(forbidden)
    assert db_path.read_bytes() == before_refusal

    accepted = copy.deepcopy(data["evaluations"][0])
    db.add_evaluation(accepted)
    stored = json.loads(db_path.read_text())
    assert stored["evaluations"] == [accepted]
    assert db.get_results_summary()["rows"]

def test_a_row_cannot_declare_a_schema_its_manifest_did_not_assign():
    """Schema shopping: a flawed case graded as no_flaw needs four criteria, not seven."""
    row = _row(task_type="beat_revision", subtype="no_flaw")
    manifest = {
        "assignments": [
            {
                "task_hash": row["task_hash"],
                "task": {"task_type": "beat_revision", "subtype": "flawed"},
            }
        ]
    }

    with pytest.raises(ValueError, match=r"evaluations\[0\]\.subtype"):
        validate_evaluation_row(row, assignment_manifest=manifest, judged_material=MATERIAL)


def test_a_row_without_judgments_is_refused():
    row = _row()
    del row["llm_results"]

    with pytest.raises(ValueError, match=r"evaluations\[0\]\.llm_results"):
        validate_evaluation_row(row, judged_material=MATERIAL)


def test_a_one_character_span_is_not_evidence():
    row = _judged(
        beats_score={"verdict": "satisfied", "rationale": _PROSE, "evidence": ["a"]},
    )

    with pytest.raises(ValueError, match="shorter than 8 characters"):
        validate_evaluation_row(row, judged_material=MATERIAL)


def test_a_one_character_rationale_is_refused():
    """A rationale is the reason; "x" is not a reason."""
    row = _judged(
        beats_score={"verdict": "satisfied", "rationale": "x", "evidence": [_PROSE]},
    )

    with pytest.raises(ValueError, match="a rationale of at least 8 characters"):
        validate_evaluation_row(row, judged_material=MATERIAL)


def test_the_save_path_refuses_a_row_that_deleted_its_protocol_key(tmp_path):
    """The guard must hold by identity, not by the key it is named after.

    The first version validated only rows whose `protocol` matched, so deleting one key
    walked a forbidden row past it - the guard protected exactly the rows that did not need
    it. A row that was not in the file when it was opened is held to the contract.
    """
    db_path = tmp_path / "benchmark_results.json"
    db = ResultsDatabase(db_path)
    db._data["evaluations"].append({"record_id": "rogue", "llm_results": {"beats_score": 99}})

    with pytest.raises(ValueError, match=r"evaluations\[0\]\.protocol"):
        db._save_unlocked()

    assert not db_path.exists()


def test_the_save_path_still_accepts_the_corpus_it_inherited(tmp_path):
    """2586 historical rows carry no `protocol`; re-validating them made the file unwritable."""
    db_path = tmp_path / "benchmark_results.json"
    legacy = {
        "protocol": None,
        "assignment_hash": None,
        "benchmark_version": "1.0.0",
        "last_updated": "",
        "generations": [],
        "evaluations": [{"record_id": "old-1", "llm_results": {}, "final_score": 0.4}],
        "metadata": {},
    }
    db_path.write_text(json.dumps(legacy), encoding="utf-8")

    ResultsDatabase(db_path)._save_unlocked()

    assert json.loads(db_path.read_text(encoding="utf-8"))["evaluations"][0]["record_id"] == "old-1"


def test_a_row_appended_behind_the_writer_is_refused(tmp_path):
    """The same file, one row added: the inherited row passes, the new one does not."""
    db_path = tmp_path / "benchmark_results.json"
    db = ResultsDatabase(db_path)
    db._data["evaluations"].append({"record_id": "new-1", "protocol": PROTOCOL})

    with pytest.raises(ValueError, match=r"evaluations\[0\]\.task_hash"):
        db._save_unlocked()

    assert not db_path.exists()

@pytest.mark.parametrize(
    "manifest",
    [
        {"assignments": [{"task_hash": digest(TASK), "task": {}}]},
        {"assignments": [{"task_hash": digest(TASK), "task": {"task_type": None}}]},
        {"assignments": {"task_hash": digest(TASK)}},
        {"assignments": [{"task_hash": digest(TASK), "task": "beat_revision"}]},
        {"assignments": ["nope"]},
    ],
)
def test_a_malformed_manifest_is_a_refusal_not_a_miss(manifest):
    """A miss used to let the row pick its own schema - the shopping R04 records."""
    row = _row(task_type="beat_revision", subtype="no_flaw")

    with pytest.raises(ValueError):
        validate_evaluation_row(row, assignment_manifest=manifest, judged_material=MATERIAL)


def test_an_assignment_with_no_task_type_cannot_be_shopped():
    row = _row(task_type="beat_revision", subtype="no_flaw")
    manifest = {"assignments": [{"task_hash": row["task_hash"], "task": {}}]}

    with pytest.raises(ValueError, match="declares no task type"):
        validate_evaluation_row(row, assignment_manifest=manifest, judged_material=MATERIAL)

def test_a_finding_that_never_occurs_in_the_material_is_refused():
    """A fabricated finding is not evidence, however long it is."""
    results = {
        key: 0.5
        for key in (
            "beats_score",
            "must_include_score",
            "must_not_score",
            "tone_score",
            "ending_score",
        )
    }
    results["failed_constraints"] = ["the hero never does this at all"]
    row = _row(task_type="constrained_continuation", subtype="default", llm_results=results)

    with pytest.raises(ValueError, match="a finding must occur in the judged material"):
        validate_evaluation_row(row, judged_material=MATERIAL)


def test_evidence_without_the_material_is_refused_for_criteria_and_auxiliary():
    """Both channels refuse unverifiable evidence; the criterion is simply checked first."""
    row = _judged(evidence=_PROSE)
    row.pop("context_parts")

    with pytest.raises(ValueError, match="cannot verify evidence without the judged material"):
        validate_evaluation_row(row, judged_material=None)
