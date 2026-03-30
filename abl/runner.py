import hashlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from abl.config import (
    load_models, load_experiment, load_all_tasks,
    load_prompt, render_prompt,
)
from abl.harness.orchestrator import run_task
from abl.harness.state_manager import StateManager
from abl.harness.team import Team
from abl.metrics.collector import MetricsCollector
from abl.metrics.store import ResultStore

logger = logging.getLogger(__name__)


def generate_seed(experiment: str, condition: str, task_id: str, replication: int) -> int:
    key = f"{experiment}{condition}{task_id}{replication}"
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % (2**32)


class ExperimentRunner:
    def __init__(self, config_dir: Path | str, db_path: Path | str, client):
        self.config_dir = Path(config_dir)
        self.store = ResultStore(str(db_path))
        self.store.initialize()
        self.client = client

    def run(self, experiment_name: str, pilot: bool = False,
            condition_filter: str | None = None,
            task_filter: str | None = None) -> None:
        models_registry = load_models(self.config_dir / "models.yaml")
        experiment = load_experiment(self.config_dir / "experiments.yaml", experiment_name)
        tasks = load_all_tasks(self.config_dir / "tasks", experiment.tasks)

        prompts = self._load_prompts()

        reps = min(3, experiment.replications) if pilot else experiment.replications

        if pilot:
            simple = [t for t in tasks.values() if t.complexity == "simple"]
            complex_ = [t for t in tasks.values() if t.complexity == "complex"]
            pilot_tasks = {}
            if simple:
                pilot_tasks[simple[0].id] = simple[0]
            if complex_:
                pilot_tasks[complex_[0].id] = complex_[0]
            if not pilot_tasks:
                pilot_tasks = dict(list(tasks.items())[:2])
            task_list = pilot_tasks
        else:
            task_list = tasks

        conditions = experiment.conditions
        if condition_filter:
            conditions = {k: v for k, v in conditions.items() if k == condition_filter}
        if task_filter:
            task_list = {k: v for k, v in task_list.items() if k == task_filter}

        total_runs = len(conditions) * len(task_list) * reps
        completed = 0
        start_time = time.time()

        for cond_name, condition in conditions.items():
            for task_id, task in task_list.items():
                for rep in range(1, reps + 1):
                    if self.store.is_run_complete(experiment_name, cond_name, task_id, rep):
                        completed += 1
                        logger.info(f"Skipping completed: {cond_name}/{task_id}/rep{rep}")
                        continue

                    seed = generate_seed(experiment_name, cond_name, task_id, rep)
                    logger.info(f"[{completed + 1}/{total_runs}] {cond_name}/{task_id}/rep{rep} (seed={seed})")

                    state_manager = None
                    if condition.sharing == "shared_state":
                        state_manager = StateManager(
                            self_summary_prompt=load_prompt(
                                self.config_dir / "prompts", "state_templates/self_summary.txt"),
                            state_template=load_prompt(
                                self.config_dir / "prompts", "state_templates/state_update.txt"),
                        )

                    team = Team.from_config(
                        condition, models_registry, prompts, self.client,
                        mission=task.description,
                        success_criteria=f"Complete analysis of {task.name}",
                    )

                    collector = MetricsCollector()
                    run_start = time.time()
                    result = run_task(team, task, collector, state_manager=state_manager)
                    wall_clock = time.time() - run_start

                    result.experiment = experiment_name
                    result.condition = cond_name
                    result.replication = rep
                    result.random_seed = seed
                    result.models_used = {
                        role: agent.model_id for role, agent in team.all_agents().items()
                    }
                    result.wall_clock_seconds = wall_clock
                    result.timestamp = datetime.now(timezone.utc).isoformat()

                    self.store.save_run(result)
                    completed += 1

                    elapsed = time.time() - start_time
                    if completed > 0:
                        avg = elapsed / completed
                        remaining = avg * (total_runs - completed)
                        logger.info(f"  Completed in {wall_clock:.1f}s | Tokens: {result.total_tokens} | "
                                    f"Rounds: {result.num_rounds} | ETA: {remaining / 60:.0f}min")

    def _load_prompts(self) -> dict[str, str]:
        prompts_dir = self.config_dir / "prompts"
        return {
            "lead": load_prompt(prompts_dir, "roles/lead.txt"),
            "analyst": load_prompt(prompts_dir, "roles/analyst.txt"),
            "isolated_agent": load_prompt(prompts_dir, "roles/isolated_agent.txt"),
            "shared_briefing": load_prompt(prompts_dir, "briefings/shared_briefing.txt"),
        }
