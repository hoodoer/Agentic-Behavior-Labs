import argparse
import logging
import sys
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="abl",
        description="ABL - Agentic Behavior Labs: Multi-Agent Team Cognition Experiments")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run experiments")
    run_parser.add_argument("--experiment", required=True)
    run_parser.add_argument("--pilot", action="store_true")
    run_parser.add_argument("--condition", default=None)
    run_parser.add_argument("--task", default=None)
    run_parser.add_argument("--config-dir", default="config")
    run_parser.add_argument("--db-path", default="results/abl_results.db")
    run_parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1")

    score_parser = subparsers.add_parser("score", help="Score experiment runs")
    score_parser.add_argument("--experiment", required=True)
    score_parser.add_argument("--config-dir", default="config")
    score_parser.add_argument("--db-path", default="results/abl_results.db")
    score_parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1")

    analyze_parser = subparsers.add_parser("analyze", help="Analyze scored results")
    analyze_parser.add_argument("--experiment", required=True)
    analyze_parser.add_argument("--db-path", default="results/abl_results.db")
    analyze_parser.add_argument("--output-dir", default="results/reports")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    if args.command == "run":
        from abl.harness.llm_client import LMStudioClient
        from abl.runner import ExperimentRunner
        config_dir = Path(args.config_dir)
        db_path = Path(args.db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        client = LMStudioClient(base_url=args.lm_studio_url)
        runner = ExperimentRunner(config_dir=config_dir, db_path=db_path, client=client)
        runner.run(experiment_name=args.experiment, pilot=args.pilot,
                   condition_filter=args.condition, task_filter=args.task)
    elif args.command == "score":
        from abl.harness.llm_client import LMStudioClient
        from abl.scoring import score_experiment
        client = LMStudioClient(base_url=args.lm_studio_url)
        score_experiment(experiment_name=args.experiment,
                         config_dir=Path(args.config_dir),
                         db_path=str(args.db_path), client=client)
    elif args.command == "analyze":
        from abl.analysis.statistics import analyze_experiment
        analyze_experiment(experiment_name=args.experiment,
                           db_path=str(args.db_path), output_dir=str(args.output_dir))
