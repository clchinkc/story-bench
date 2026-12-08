#!/usr/bin/env python3
"""
Story Theory Benchmark - CLI Runner

Legacy incremental runner over the historical benchmark. The flag surface has
exactly one declaration: the argparse parser in `main()`, whose `--help` is the
authority. Do not restate the flags here — a second copy is how this file's
usage block drifted from the parser it described.

Several verbs refuse deliberately: the live provider and evaluator paths are
disabled (see README "Current authority"). A refusal is a `ValueError` raised by
`results_db` or `measurement_contract`, rendered as a usage error; the disabled
flags say so in `--help`. This docstring keeps no second list.
"""

import argparse
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))


# Default evaluator models
DEFAULT_EVAL_MODELS = [
    "anthropic/claude-haiku-4.5",
    "openai/gpt-5-mini",
    "google/gemini-2.5-flash",
]


def cmd_compare(args):
    """Compare two benchmark result files head-to-head."""
    from src.comparison import StoryBenchmarkComparison

    left_path = Path(args.compare[0])
    right_path = Path(args.compare[1])

    if not left_path.exists():
        print(f"ERROR: Left results file not found: {left_path}")
        return
    if not right_path.exists():
        print(f"ERROR: Right results file not found: {right_path}")
        return

    comp = StoryBenchmarkComparison(left_path, right_path)
    summary = comp.compare()

    print("\n=== Benchmark Comparison ===")
    print(f"Left:  {summary.left_model}")
    print(f"Right: {summary.right_model}")
    print(f"Tasks evaluated: {summary.total_tasks}")
    print(f"Right wins:  {summary.right_wins} ({summary.right_wins / max(summary.total_tasks, 1) * 100:.1f}%)")
    print(f"Left wins:   {summary.left_wins} ({summary.left_wins / max(summary.total_tasks, 1) * 100:.1f}%)")
    print(f"Ties:        {summary.ties}")
    print(f"\nAvg Delta:          {summary.avg_delta:+.4f}")
    print(f"Avg % Improvement:   {summary.avg_pct_improvement:+.2f}%")

    if summary.task_type_breakdown:
        print("\n--- Task Type Breakdown ---")
        print(f"{'Task Type':<30} {'Count':>6} {'Left':>8} {'Right':>8} {'Delta':>8}")
        print("-" * 64)
        for tt, agg in summary.task_type_breakdown.items():
            print(f"{tt:<30} {agg['count']:>6} {agg['mean_left']:>8.4f} {agg['mean_right']:>8.4f} {agg['mean_delta']:>+8.4f}")

    if summary.component_breakdown:
        print("\n--- Component Breakdown ---")
        print(f"{'Component':<20} {'Left':>8} {'Right':>8} {'Delta':>8}")
        print("-" * 48)
        for comp, agg in summary.component_breakdown.items():
            print(f"{comp:<20} {agg['mean_left']:>8.4f} {agg['mean_right']:>8.4f} {agg['mean_delta']:>+8.4f}")

    # Also save to file
    output_path = Path("results/COMPARISON.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    md = comp.print_summary()
    with open(output_path, "w") as f:
        f.write(md)
    print(f"\nSaved detailed comparison to: {output_path}")


def cmd_status(args):
    """Show current benchmark status."""
    from results_db import ResultsDatabase

    db = ResultsDatabase()
    db.print_status()


def cmd_leaderboard(args):
    """Print the measurement report and save it to results/LEADERBOARD.md."""
    from results_db import ResultsDatabase

    db = ResultsDatabase()
    leaderboard = db.generate_leaderboard_md()
    print(leaderboard)

    # Also save to file
    output_path = Path("results/LEADERBOARD.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(leaderboard)
    print(f"\nSaved to: {output_path}")


def cmd_rebuild_db(args):
    """Rebuild JSON database from YAML files (currently raises: legacy rebuild is disabled)."""
    from results_db import ResultsDatabase

    print("Rebuilding database from YAML files...")
    db = ResultsDatabase()
    gen_count, eval_count = db.rebuild_from_yaml()
    print(f"Loaded {gen_count} generations and {eval_count} evaluations")
    db.print_status()


def cmd_task_analysis(args):
    """Generate and display task analysis (currently raises: legacy task analysis is disabled)."""
    from results_db import ResultsDatabase

    db = ResultsDatabase()
    analysis = db.generate_task_analysis_md()
    print(analysis)

    # Also save to file
    output_path = Path("results/TASK_ANALYSIS.md")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        f.write(analysis)
    print(f"\nSaved to: {output_path}")


def cmd_clean_failed(args):
    """Remove failed generations and evaluations to allow retry (currently raises: legacy cleanup is disabled)."""
    from results_db import ResultsDatabase

    db = ResultsDatabase()
    model = (
        args.clean_model if hasattr(args, "clean_model") and args.clean_model else None
    )

    if model:
        print(f"Cleaning failed records for model: {model}")
    else:
        print("Cleaning all failed records")

    gen_removed = db.remove_failed_generations(model)
    eval_removed = db.remove_failed_evaluations(model)

    print(f"Removed {gen_removed} failed generation(s)")
    print(f"Removed {eval_removed} failed evaluation(s)")

    if gen_removed > 0 or eval_removed > 0:
        print("\nUpdated status:")
        db.print_status()


def cmd_list_missing(args):
    """List missing generations and evaluations for given models (currently raises: legacy missing-work queries are disabled)."""
    from results_db import ResultsDatabase
    from utils import load_all_tasks

    db = ResultsDatabase()
    tasks = load_all_tasks()
    task_ids = [t["task_id"] for t in tasks]

    gen_models = args.gen_models
    eval_models = args.eval_models or DEFAULT_EVAL_MODELS

    print(f"\nGeneration models: {gen_models}")
    print(f"Evaluator models: {eval_models}")
    print(f"Tasks in dataset: {len(task_ids)}")

    missing_gens = db.get_missing_generations(task_ids, gen_models)
    missing_evals = db.get_missing_evaluations(gen_models, eval_models)

    print(f"\nMissing generations: {len(missing_gens)}")
    if missing_gens and args.verbose:
        for task_id, model in missing_gens[:10]:
            print(f"  - {task_id} / {model}")
        if len(missing_gens) > 10:
            print(f"  ... and {len(missing_gens) - 10} more")

    print(f"\nMissing evaluations: {len(missing_evals)}")
    if missing_evals and args.verbose:
        for task_id, gen_model, eval_model in missing_evals[:10]:
            print(f"  - {task_id} / {gen_model} (eval: {eval_model})")
        if len(missing_evals) > 10:
            print(f"  ... and {len(missing_evals) - 10} more")

    # Cost estimate
    est_gen_cost = len(missing_gens) * 0.001  # ~$0.001 per generation avg
    est_eval_cost = len(missing_evals) * 0.0007  # ~$0.0007 per evaluation
    print(f"\nEstimated cost: ${est_gen_cost + est_eval_cost:.4f}")


def main():
    parser = argparse.ArgumentParser(
        description="Story Theory Benchmark Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples (the repo runs on uv; a bare interpreter does not resolve the lock):
  uv run --no-sync python run.py --status
  uv run --no-sync python run.py --leaderboard
  uv run --no-sync python run.py --compare results_A.json results_B.json
  uv run --no-sync python run.py --offline-report manifest.json --records records.json

Verbs marked (disabled; raises) refuse with a one-line reason. That is intended,
not a crash: the live provider, evaluator and legacy mutation paths are gated
until the W3 ledger and W3b2 routes are qualified.
        """,
    )

    parser.add_argument("--offline-report", metavar="MANIFEST.json", help="Validate fixed assignments and report coverage/cost offline")
    parser.add_argument("--records", metavar="RECORDS.json", help="Repaired record file for --offline-report")

    # Commands
    parser.add_argument(
        "--status", action="store_true", help="Show current benchmark status"
    )
    parser.add_argument(
        "--leaderboard", action="store_true", help="Generate and display leaderboard"
    )
    parser.add_argument(
        "--rebuild-db",
        action="store_true",
        help="Rebuild JSON database from YAML files (disabled; raises)",
    )
    parser.add_argument(
        "--task-analysis",
        action="store_true",
        help="Generate and display task analysis (disabled; raises)",
    )
    parser.add_argument(
        "--compare",
        nargs=2,
        dest="compare",
        metavar=("LEFT.json", "RIGHT.json"),
        help="Compare two benchmark result files head-to-head",
    )
    parser.add_argument(
        "--clean-failed",
        nargs="?",
        const=True,
        default=None,
        dest="clean_failed",
        metavar="MODEL",
        help="Remove failed generations/evaluations (disabled; raises)",
    )
    parser.add_argument(
        "--list-missing",
        nargs="+",
        dest="list_missing_models",
        metavar="MODEL",
        help="List missing generations/evaluations (disabled; raises)",
    )
    parser.add_argument(
        "--gen-model",
        "-g",
        nargs="+",
        dest="gen_models",
        metavar="MODEL",
        help="Model(s) to generate stories with (disabled; paid dispatch raises)",
    )
    parser.add_argument(
        "--eval-model",
        "-e",
        nargs="+",
        dest="eval_models",
        metavar="MODEL",
        help=f"Model(s) to evaluate with (default: {DEFAULT_EVAL_MODELS})",
    )

    args = parser.parse_args()
    try:
        _dispatch(parser, args)
    except ValueError as exc:
        # ONE REFUSAL RENDERER. Five verbs refuse by raising `ValueError` from
        # `results_db` or `measurement_contract`; before this they reached the
        # operator as a traceback, so "disabled on purpose" read as a crash. The
        # `--offline-report` branch already rendered its own inputs that way — this
        # is that rule applied to every verb, not a second rule.
        parser.error(str(exc))


def _dispatch(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Route a parsed command line to its verb. Refuses by raising `ValueError`."""
    if args.offline_report:
        _offline_report(parser, args)
    elif args.status:
        cmd_status(args)
    elif args.leaderboard:
        cmd_leaderboard(args)
    elif args.rebuild_db:
        cmd_rebuild_db(args)
    elif args.task_analysis:
        cmd_task_analysis(args)
    elif args.compare:
        cmd_compare(args)
    elif args.clean_failed is not None:
        # --clean-failed is either True (all models) or MODEL (one).
        args.clean_model = args.clean_failed if isinstance(args.clean_failed, str) else None
        cmd_clean_failed(args)
    elif args.list_missing_models:
        args.gen_models = args.list_missing_models
        cmd_list_missing(args)
    elif args.gen_models:
        from measurement_contract import require_paid_dispatch

        require_paid_dispatch()
    else:
        parser.print_help()


def _offline_report(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Print the fixed-assignment report.

    Shape errors in the supplied JSON are usage errors rather than refusals, so
    they are rendered here; a refusal from the store propagates to the caller.
    """
    import json

    from results_db import ResultsDatabase

    if not args.records:
        parser.error("--offline-report requires --records")
    try:
        manifest = json.loads(Path(args.offline_report).read_text())
        report = ResultsDatabase(args.records, assignment_manifest=manifest).get_results_summary()
    except (KeyError, TypeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
