import yaml
import pytest

from tests.conftest import MockLLMClient
from abl.runner import ExperimentRunner, generate_seed


def test_generate_seed_deterministic():
    s1 = generate_seed("exp", "cond", "S1", 1)
    s2 = generate_seed("exp", "cond", "S1", 1)
    assert s1 == s2


def test_generate_seed_varies():
    s1 = generate_seed("exp", "cond", "S1", 1)
    s2 = generate_seed("exp", "cond", "S1", 2)
    assert s1 != s2


@pytest.fixture
def runner_config(tmp_path):
    models = {"models": {
        "test-model": {"model_id": "test", "context_length": 4096, "default_temperature": 0.7},
    }}
    (tmp_path / "models.yaml").write_text(yaml.dump(models))

    experiments = {"experiments": {
        "test_exp": {
            "description": "Test",
            "tasks": ["S1"],
            "replications": 2,
            "conditions": {
                "cond_a": {"team_size": 2, "model": "test-model", "sharing": "shared_briefing"},
            },
        },
    }}
    (tmp_path / "experiments.yaml").write_text(yaml.dump(experiments))

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    task = {"id": "S1", "name": "Test Task", "complexity": "simple",
            "description": "test", "prompt": "Analyze this",
            "input_data": {}, "ground_truth": {}, "scoring": {}}
    (tasks_dir / "S1_cve_triage.yaml").write_text(yaml.dump(task))

    prompts_dir = tmp_path / "prompts"
    (prompts_dir / "roles").mkdir(parents=True)
    (prompts_dir / "briefings").mkdir(parents=True)
    (prompts_dir / "state_templates").mkdir(parents=True)
    (prompts_dir / "roles" / "lead.txt").write_text("You are Lead.")
    (prompts_dir / "roles" / "analyst.txt").write_text("You are {{ role }}.")
    (prompts_dir / "roles" / "isolated_agent.txt").write_text("You are an analyst.")
    (prompts_dir / "briefings" / "shared_briefing.txt").write_text(
        "Mission: {{ mission }}\nTeam: {{ team_description }}\n"
        "Rounds: {{ max_rounds }}\nCriteria: {{ success_criteria }}")
    (prompts_dir / "state_templates" / "self_summary.txt").write_text("Summarize.")
    (prompts_dir / "state_templates" / "state_update.txt").write_text("State: {{ round_num }}")

    return tmp_path


def test_runner_completes_all_runs(runner_config, tmp_db_path):
    responses = [
        "ASSIGNMENT(analyst_a): analyze",
        "found stuff",
        "FINAL ANSWER\nDone",
    ] * 10
    client = MockLLMClient(responses)
    runner = ExperimentRunner(config_dir=runner_config, db_path=tmp_db_path, client=client)
    runner.run("test_exp", pilot=False)

    from abl.metrics.store import ResultStore
    store = ResultStore(tmp_db_path)
    runs = store.get_runs("test_exp")
    assert len(runs) == 2  # 1 condition × 1 task × 2 reps


def test_runner_skips_completed_runs(runner_config, tmp_db_path):
    responses = ["ASSIGNMENT(analyst_a): go", "found it", "FINAL ANSWER\nDone"] * 10
    client = MockLLMClient(responses)
    runner = ExperimentRunner(config_dir=runner_config, db_path=tmp_db_path, client=client)
    runner.run("test_exp")
    calls_first = client._call_count
    client._call_count = 0
    runner.run("test_exp")
    assert client._call_count == 0
