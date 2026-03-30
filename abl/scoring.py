import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from abl.config import load_all_tasks, load_models, load_prompt
from abl.harness.scorer import (
    score_per_item_accuracy, score_jaccard, score_precision_recall,
    score_spearman_rank, score_rubric, compute_task_score,
)
from abl.metrics.store import ResultStore

logger = logging.getLogger(__name__)


@dataclass
class ScoreResult:
    task_score: float
    sub_scores: dict[str, float]


MAX_SYNTHESIS_CHARS = 12000  # ~3K tokens, leaves room for extraction prompt + response


def extract_findings(client, model_id: str, extraction_prompt: str,
                     synthesis: str) -> dict:
    # Truncate long syntheses to avoid context overflow
    if len(synthesis) > MAX_SYNTHESIS_CHARS:
        synthesis = synthesis[:MAX_SYNTHESIS_CHARS] + "\n\n[TRUNCATED]"
    full_prompt = f"{extraction_prompt}\n\n---\n\nANALYSIS TO EXTRACT FROM:\n{synthesis}"
    result = client.complete(
        model_id=model_id,
        system_prompt="You are a precise data extractor. Output only valid JSON.",
        messages=[{"role": "user", "content": full_prompt}],
        temperature=0.0,
    )
    text = result.text.strip()
    md_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if md_match:
        text = md_match.group(1).strip()
    return json.loads(text)


def _normalize_metrics(metrics_config) -> list[dict]:
    """Handle both list format and dict format for metrics config.

    List format (from plan):
        [{"name": "acc", "type": "per_item_accuracy", "field": "classifications"}]

    Dict format (from task YAMLs):
        {"acc": {"function": "per_item_accuracy", "extracted_field": "classifications",
                 "truth_field": "classifications"}}
    """
    if isinstance(metrics_config, list):
        return metrics_config
    # Dict format: convert to list
    result = []
    for name, cfg in metrics_config.items():
        result.append({
            "name": name,
            "type": cfg.get("function", cfg.get("type", "")),
            "field": cfg.get("extracted_field", cfg.get("field", "")),
            "truth_field": cfg.get("truth_field", cfg.get("field", "")),
            "component": cfg.get("component", "f1"),
        })
    return result


def score_run(extracted: dict, ground_truth: dict,
              scoring_config: dict) -> ScoreResult:
    sub_scores = {}
    metrics = _normalize_metrics(scoring_config["metrics"])

    for metric in metrics:
        name = metric["name"]
        mtype = metric["type"]
        ext_field = metric.get("field", "")
        truth_field = metric.get("truth_field", ext_field)

        ext_data = extracted.get(ext_field, {} if mtype in ("per_item_accuracy", "rubric") else [])
        truth_data = ground_truth.get(truth_field, {} if mtype in ("per_item_accuracy", "rubric") else [])

        if mtype == "per_item_accuracy":
            sub_scores[name] = score_per_item_accuracy(ext_data, truth_data)
        elif mtype == "jaccard":
            sub_scores[name] = score_jaccard(ext_data, truth_data)
        elif mtype == "precision_recall":
            p, r = score_precision_recall(ext_data, truth_data)
            component = metric.get("component", "f1")
            if component == "precision":
                sub_scores[name] = p
            elif component == "recall":
                sub_scores[name] = r
            else:
                sub_scores[name] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        elif mtype == "spearman_rank":
            sub_scores[name] = score_spearman_rank(ext_data, truth_data)
        elif mtype == "rubric":
            sub_scores[name] = score_rubric(ext_data, truth_data)

    task_score = compute_task_score(scoring_config["task_score"], sub_scores)
    return ScoreResult(task_score=task_score, sub_scores=sub_scores)


def score_experiment(experiment_name: str, config_dir: Path,
                     db_path: str, client) -> None:
    store = ResultStore(db_path)
    models = load_models(config_dir / "models.yaml")
    scorer_model = models["scorer"]

    from abl.config import load_experiment
    experiment = load_experiment(config_dir / "experiments.yaml", experiment_name)
    tasks = load_all_tasks(config_dir / "tasks", experiment.tasks)

    unscored = store.get_unscored_runs(experiment_name)
    logger.info(f"Scoring {len(unscored)} unscored runs for {experiment_name}")

    for i, run in enumerate(unscored):
        task_id = run["task_id"]
        task = tasks[task_id]
        run_id = run["id"]
        logger.info(f"[{i+1}/{len(unscored)}] Scoring run {run_id} ({task_id})")

        try:
            extraction_prompt_path = task.scoring.get("extraction_prompt", f"scoring/{task_id}_extraction.txt")
            extraction_prompt = load_prompt(config_dir / "prompts", extraction_prompt_path)

            try:
                extracted = extract_findings(client, scorer_model.model_id,
                                             extraction_prompt, run["final_output"])
            except (json.JSONDecodeError, Exception) as e:
                logger.error(f"Extraction failed for run {run_id}: {e}")
                extracted = {}

            result = score_run(extracted, task.ground_truth, task.scoring)

            # Score per-round syntheses
            messages = store.get_messages(run_id)
            syntheses = [m["content"] for m in messages if m["message_type"] == "synthesis"]
            score_by_round = []
            for syn in syntheses:
                try:
                    round_extracted = extract_findings(client, scorer_model.model_id,
                                                       extraction_prompt, syn)
                    round_result = score_run(round_extracted, task.ground_truth, task.scoring)
                    score_by_round.append(round_result.task_score)
                except Exception:
                    score_by_round.append(0.0)

            errors_propagated = 0
            errors_caught = 0
            unique_findings: dict[str, list] = {}

            store.save_scores(
                run_id=run_id, task_score=result.task_score, sub_scores=result.sub_scores,
                score_by_round=score_by_round, extracted=extracted,
                errors_propagated=errors_propagated, errors_caught=errors_caught,
                unique_findings=unique_findings, scorer_model=scorer_model.model_id,
            )
            logger.info(f"  Score: {result.task_score:.3f} | Sub: {result.sub_scores}")

        except Exception as e:
            logger.error(f"Scoring failed for run {run_id}: {e}", exc_info=True)
            # Save a zero score so we don't retry this run forever
            store.save_scores(
                run_id=run_id, task_score=0.0, sub_scores={},
                score_by_round=[], extracted={},
                errors_propagated=0, errors_caught=0,
                unique_findings={}, scorer_model=scorer_model.model_id,
            )
            continue
