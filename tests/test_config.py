import yaml
import pytest

from abl.config import load_models, load_experiment, load_task, render_prompt
from abl.models import ModelConfig, ExperimentConfig, TaskConfig


@pytest.fixture
def config_dir(tmp_path):
    models = {"models": {"qwen-35b": {
        "model_id": "qwen3.5-35b-a3b", "context_length": 32768, "default_temperature": 0.7,
    }}}
    (tmp_path / "models.yaml").write_text(yaml.dump(models))

    experiments = {"experiments": {"test_exp": {
        "description": "Test experiment", "tasks": ["S1"], "replications": 3,
        "conditions": {
            "cond_a": {"team_size": 3, "sharing": "shared_briefing", "model": "qwen-35b"},
            "diverse_cond": {"team_size": 3, "sharing": "shared_briefing",
                             "models": {"lead": "qwen-35b", "analyst_a": "qwen-35b"}},
        },
    }}}
    (tmp_path / "experiments.yaml").write_text(yaml.dump(experiments))

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    task = {"id": "S1", "name": "CVE Triage", "complexity": "simple",
            "description": "Classify CVEs",
            "prompt": "Analyze these CVEs:\n{{ cve_list }}",
            "input_data": {"cve_list": "CVE-2024-0001: buffer overflow"},
            "ground_truth": {"classifications": {"CVE-2024-0001": "critical"}},
            "scoring": {"extraction_prompt": "scoring/S1_extraction.txt",
                        "metrics": [{"name": "accuracy", "type": "per_item_accuracy", "field": "classifications"}],
                        "task_score": "mean(accuracy)"}}
    (tasks_dir / "S1_cve_triage.yaml").write_text(yaml.dump(task))

    prompts_dir = tmp_path / "prompts"
    (prompts_dir / "roles").mkdir(parents=True)
    (prompts_dir / "briefings").mkdir(parents=True)
    (prompts_dir / "roles" / "lead.txt").write_text("You are the Lead.")
    (prompts_dir / "roles" / "analyst.txt").write_text("You are {{ role }}.")
    (prompts_dir / "roles" / "isolated_agent.txt").write_text("You are a security analyst.")
    (prompts_dir / "briefings" / "shared_briefing.txt").write_text(
        "TEAM BRIEFING:\nMission: {{ mission }}\nTeam: {{ team_description }}")
    return tmp_path


def test_load_models(config_dir):
    models = load_models(config_dir / "models.yaml")
    assert "qwen-35b" in models
    assert models["qwen-35b"].model_id == "qwen3.5-35b-a3b"
    assert isinstance(models["qwen-35b"], ModelConfig)


def test_load_experiment(config_dir):
    exp = load_experiment(config_dir / "experiments.yaml", "test_exp")
    assert isinstance(exp, ExperimentConfig)
    assert exp.name == "test_exp"
    assert len(exp.conditions) == 2
    assert exp.conditions["cond_a"].team_size == 3


def test_load_experiment_diverse_models(config_dir):
    exp = load_experiment(config_dir / "experiments.yaml", "test_exp")
    diverse = exp.conditions["diverse_cond"]
    assert diverse.models["lead"] == "qwen-35b"


def test_load_experiment_single_model(config_dir):
    exp = load_experiment(config_dir / "experiments.yaml", "test_exp")
    cond = exp.conditions["cond_a"]
    assert cond.models == {"_default": "qwen-35b"}


def test_load_task(config_dir):
    task = load_task(config_dir / "tasks" / "S1_cve_triage.yaml")
    assert isinstance(task, TaskConfig)
    assert task.id == "S1"
    assert task.complexity == "simple"


def test_render_prompt():
    result = render_prompt("You are {{ role }}.", role="Analyst A")
    assert "Analyst A" in result


def test_render_prompt_briefing():
    result = render_prompt("Mission: {{ mission }}\nTeam: {{ team_description }}",
                           mission="Analyze CVEs", team_description="3 agents")
    assert "Analyze CVEs" in result
    assert "3 agents" in result
