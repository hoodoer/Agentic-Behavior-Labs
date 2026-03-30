from pathlib import Path
from typing import Any

import yaml
from jinja2 import Template

from abl.models import (
    ModelConfig, ExperimentConfig, ConditionConfig, TaskConfig,
)


def load_models(path: Path) -> dict[str, ModelConfig]:
    data = yaml.safe_load(path.read_text())
    models = {}
    for name, cfg in data["models"].items():
        models[name] = ModelConfig(
            name=name,
            model_id=cfg["model_id"],
            context_length=cfg["context_length"],
            default_temperature=cfg["default_temperature"],
        )
    return models


def load_experiment(path: Path, experiment_name: str) -> ExperimentConfig:
    data = yaml.safe_load(path.read_text())
    exp = data["experiments"][experiment_name]
    conditions = {}
    for cond_name, cond_cfg in exp["conditions"].items():
        if "models" in cond_cfg:
            models = cond_cfg["models"]
        elif "model" in cond_cfg:
            models = {"_default": cond_cfg["model"]}
        else:
            models = {}
        conditions[cond_name] = ConditionConfig(
            name=cond_name,
            team_size=cond_cfg["team_size"],
            sharing=cond_cfg["sharing"],
            models=models,
        )
    return ExperimentConfig(
        name=experiment_name,
        description=exp["description"],
        tasks=exp["tasks"],
        replications=exp["replications"],
        conditions=conditions,
    )


def load_task(path: Path) -> TaskConfig:
    data = yaml.safe_load(path.read_text())
    return TaskConfig(
        id=data["id"],
        name=data["name"],
        complexity=data["complexity"],
        description=data["description"],
        prompt=data["prompt"],
        input_data=data.get("input_data", {}),
        ground_truth=data.get("ground_truth", {}),
        scoring=data.get("scoring", {}),
    )


def load_all_tasks(tasks_dir: Path, task_ids: list[str]) -> dict[str, TaskConfig]:
    tasks = {}
    for yaml_file in sorted(tasks_dir.glob("*.yaml")):
        task = load_task(yaml_file)
        if task.id in task_ids:
            tasks[task.id] = task
    return tasks


def render_prompt(template_text: str, **kwargs) -> str:
    template = Template(template_text)
    return template.render(**kwargs)


def load_prompt(prompts_dir: Path, relative_path: str) -> str:
    return (prompts_dir / relative_path).read_text()
