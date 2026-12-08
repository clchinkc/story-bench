"""
Results Database for Story Theory Benchmark.

Provides persistent storage for benchmark results:
- Append-only generations/evaluations with content-checked record IDs
- Fixed-assignment measurement reporting (see get_results_summary)
- Atomic saves with file locking (concurrent-safe)

Legacy incremental-run, dedup and ranking helpers are disabled and raise
ValueError; use an explicit repaired assignment manifest instead.
"""

import fcntl
import json
import os
import tempfile
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from measurement_contract import (
    PROTOCOL,
    cost_summary,
    digest,
    identity,
    project_report,
    validate_evaluation_row,
)

from utils import get_project_root, load_all_tasks


@dataclass
class GenerationRecord:
    """A single generation result."""

    task_id: str
    task_type: str
    theory: str
    model: str
    sample: int
    output: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: (
        int  # Reasoning/thinking tokens (for CoT models like o3, DeepSeek-R1)
    )
    generation_cost: float
    timestamp: str
    success: bool
    error: str | None = None


@dataclass
class EvaluationRecord:
    """A single evaluation result with composite scoring."""

    task_id: str
    task_type: str
    model: str
    sample: int
    evaluator_model: str
    evaluation_cost: float
    timestamp: str
    success: bool
    final_score: float
    score_breakdown: dict[str, Any]
    llm_results: dict[str, Any]
    error: str | None = None


# THE LEGACY REFUSAL, SAID ONCE. Twelve stubs raised the same sentence spelled out in
# full, so a change to the remedy had to be made twelve times, and the tests that pin it
# could only match the whole string. One constant is what makes the sentence a fact.
LEGACY_DISABLED = (
    "Legacy mutation/cache/ranking disabled; "
    "use explicit assignment manifest and append-only records"
)


class ResultsDatabase:
    """
    JSON-based results database for the benchmark.

    Structure (metadata is rebuilt on every save):
    {
        "protocol": "...",
        "assignment_hash": "...",
        "benchmark_version": "1.0.0",
        "last_updated": "ISO timestamp",
        "generations": [...],
        "evaluations": [...],
        "metadata": {
            "generation_count": 0,
            "evaluation_count": 0,
            "models_evaluated": [...],
            "tasks_evaluated": [...],
            "cost": {...}
        }
    }
    """

    def __init__(self, db_path: str | Path | None = None, *, assignment_manifest: dict | None = None):
        self.assignment_manifest = assignment_manifest
        if db_path is None:
            db_path = get_project_root() / "results" / "benchmark_results.json"
        self.db_path = Path(db_path)
        self._data: dict[str, Any] = self._load_or_create()
        # The corpus that pre-dates this contract, frozen at load. A row is held to the
        # contract because it EXISTS, not because it carries the key the contract is named
        # by: filtering on `protocol` alone let one deleted key walk a forbidden row past the
        # guard and brick the file on the next write. A row that is not in this set and does
        # not carry `protocol` is refused.
        self._legacy_record_ids = frozenset(
            row.get("record_id")
            for row in self._data.get("evaluations", [])
            if isinstance(row, dict)
        )

    def _load_or_create(self) -> dict[str, Any]:
        """Load existing database or create new one."""
        if self.db_path.exists():
            with open(self.db_path, "r") as f:
                return json.load(f)
        return self._empty_db()

    def _empty_db(self) -> dict[str, Any]:
        """Create an empty database structure."""
        return {
            "protocol": PROTOCOL if self.assignment_manifest else None,
            "assignment_hash": digest(self.assignment_manifest) if self.assignment_manifest else None,
            "benchmark_version": "1.0.0",
            "last_updated": datetime.now().isoformat(),
            "generations": [],
            "evaluations": [],
            "metadata": {
                "total_generation_cost": 0.0,
                "total_evaluation_cost": 0.0,
                "models_evaluated": [],
                "tasks_evaluated": [],
            },
        }

    def _reload(self) -> dict[str, Any]:
        """Reload database from disk (for merging concurrent changes)."""
        if self.db_path.exists():
            with open(self.db_path, "r") as f:
                return json.load(f)
        return self._empty_db()

    def _save(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def _update_metadata(self):
        """Keep the recorded spend as-is here; the measurement report computes its own ledger."""
        self._data["metadata"] = {
            "generation_count": len(self._data["generations"]),
            "evaluation_count": len(self._data["evaluations"]),
            "models_evaluated": sorted({r["model"] for r in self._data["generations"]}),
            "tasks_evaluated": sorted({r["task_id"] for r in self._data["generations"]}),
            "cost": cost_summary([a for kind in ("generations", "evaluations") for r in self._data[kind] for a in r.get("attempts", [])])
        }

    # =========== Query Methods ===========

    def get_existing_generations(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def get_existing_evaluations(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def get_missing_generations(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def get_missing_evaluations(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def get_generation(self, task_id, model, sample=0, *, condition, assignment_manifest):
        # A lookup is a cache hit only against the complete current manifest.
        self.get_results_summary(assignment_manifest)
        return next((r for r in self._data["generations"] if identity(r) == (model, task_id, sample, condition)), None)

    def get_models(self) -> list[str]:
        """Get list of all models with at least one generation record."""
        return self._data["metadata"].get("models_evaluated", [])

    def get_tasks(self) -> list[str]:
        """Get list of all task IDs with at least one generation record."""
        return self._data["metadata"].get("tasks_evaluated", [])

    # =========== Write Methods ===========

    def add_generation(self, record):
        self.add_record("generations", asdict(record) if not isinstance(record, dict) else record)

    def add_evaluation(self, record):
        self.add_record("evaluations", asdict(record) if not isinstance(record, dict) else record)

    def add_record(self, kind, record):
        """Append-only, content-checked records under existing atomic merge lock."""
        if kind not in {"generations", "evaluations"}:
            raise ValueError("Unknown record kind")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.db_path.with_suffix(".lock"), "w") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                self._data = self._reload()
                self.get_results_summary()
                if kind == "evaluations":
                    record = validate_evaluation_row(
                        record,
                        path=f"evaluations[{len(self._data['evaluations'])}]",
                        assignment_manifest=self.assignment_manifest,
                        pool_has_repaired=bool(self.assignment_manifest) or any(
                            row.get("protocol") == PROTOCOL for row in self._data["evaluations"]
                        ),
                    )
                existing = [r for k in ("generations", "evaluations") for r in self._data[k] if r["record_id"] == record.get("record_id")]
                if existing:
                    if len(existing) == 1 and digest(existing[0]) == digest(record) and existing[0] in self._data[kind]:
                        return
                    raise ValueError("Conflicting record ID")
                candidate = {**self._data, kind: [*self._data[kind], record]}
                project_report(candidate, self.assignment_manifest)
                self._data = candidate
                self._save_unlocked()
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)

    def _save_unlocked(self) -> None:
        """Save database to disk (assumes lock is already held).

        `add_record` validates the row it is given, but that guards a method, not the file:
        anything holding `_data` can append a forbidden row and call this. Re-checking the
        evaluation rows here is the write-side equivalent of a type-checked boundary, and it
        costs nothing extra because `_data` is already in memory.
        """
        # Every row this writer did not inherit is held to the contract, whatever it says
        # about itself. A row that pre-dates the contract is identified by having been in the
        # file when it was opened, not by carrying the key the contract is named by.
        for index, row in enumerate(self._data["evaluations"]):
            if row.get("record_id") in self._legacy_record_ids:
                continue
            validate_evaluation_row(
                row,
                path=f"evaluations[{index}]",
                assignment_manifest=self.assignment_manifest,
                pool_has_repaired=True,
            )
        self._data["last_updated"] = datetime.now().isoformat()
        self._update_metadata()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

        # Write to temp file first (atomic write pattern)
        fd, temp_path = tempfile.mkstemp(
            dir=self.db_path.parent, prefix=".benchmark_results_", suffix=".tmp"
        )
        try:
            with os.fdopen(fd, "w") as f:
                json.dump(self._data, f, indent=2, ensure_ascii=False)
            # Atomic rename (works on POSIX systems)
            os.rename(temp_path, self.db_path)
        except Exception:
            # Clean up temp file on error
            if os.path.exists(temp_path):
                os.unlink(temp_path)
            raise

    def remove_failed_generations(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def remove_failed_evaluations(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def add_generations_batch(self, records):
        for record in records:
            self.add_record("generations", asdict(record) if not isinstance(record, dict) else record)

    def add_evaluations_batch(self, records):
        for record in records:
            self.add_record("evaluations", asdict(record) if not isinstance(record, dict) else record)

    # =========== Analysis Methods ===========

    def get_aggregated_score(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def get_score_breakdown(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def get_results_summary(self, assignment_manifest=None):
        """Fixed-assignment offline projection; legacy success-only ranking is disabled."""
        return project_report(self._data, assignment_manifest or self.assignment_manifest)

    def generate_leaderboard_md(self, assignment_manifest=None):
        report = self.get_results_summary(assignment_manifest)
        return "# Measurement report (unvalidated diagnostics)\n\n" + json.dumps(report, ensure_ascii=False, indent=2) + "\n"

    def get_task_analysis(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def generate_task_analysis_md(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)

    def print_status(self):
        print(json.dumps({"protocol": self._data.get("protocol", "legacy-unqualified"),
                          "generation_rows": len(self._data["generations"]),
                          "evaluation_rows": len(self._data["evaluations"]),
                          "measurement": "Explicit repaired assignment manifest required"}, indent=2))

    def rebuild_from_yaml(self, *args, **kwargs):
        raise ValueError(LEGACY_DISABLED)


# =========== Helper Functions ===========


def get_missing_work(
    gen_models: list[str],
    eval_models: list[str],
) -> tuple[list[tuple[str, str]], list[tuple[str, str, str]]]:
    """
    Get missing generations and evaluations for given models.

    Note: currently raises ValueError — the legacy missing-work queries are
    disabled; use an explicit assignment manifest instead.

    Returns:
        (missing_generations, missing_evaluations)
        - generations: list of (task_id, model) tuples
        - evaluations: list of (task_id, gen_model, eval_model) tuples
    """
    db = ResultsDatabase()
    tasks = load_all_tasks()
    task_ids = [t["task_id"] for t in tasks]

    missing_gens = db.get_missing_generations(task_ids, gen_models)
    missing_evals = db.get_missing_evaluations(gen_models, eval_models)

    return missing_gens, missing_evals


if __name__ == "__main__":
    # Quick test
    db = ResultsDatabase()
    db.print_status()
    print("\n" + db.generate_leaderboard_md())
