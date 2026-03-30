"""End-to-end integration test with mock LLM."""
import json
import yaml
from pathlib import Path

import pytest
from tests.conftest import MockLLMClient
from abl.runner import ExperimentRunner
from abl.scoring import score_experiment
from abl.metrics.store import ResultStore


@pytest.fixture
def full_config(tmp_path):
    (tmp_path / "models.yaml").write_text(yaml.dump({"models": {
        "test-model": {"model_id": "test", "context_length": 4096, "default_temperature": 0.7},
        "scorer": {"model_id": "scorer", "context_length": 8192, "default_temperature": 0.0},
    }}))

    (tmp_path / "experiments.yaml").write_text(yaml.dump({"experiments": {
        "integration_test": {
            "description": "Integration test experiment",
            "tasks": ["S1"],
            "replications": 2,
            "conditions": {
                "baseline": {"team_size": 3, "model": "test-model", "sharing": "shared_briefing"},
            },
        },
    }}))

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "S1_cve_triage.yaml").write_text(yaml.dump({
        "id": "S1", "name": "CVE Triage", "complexity": "simple",
        "description": "Classify CVEs by severity",
        "prompt": "Classify these CVEs: CVE-1 (buffer overflow), CVE-2 (info disclosure)",
        "input_data": {},
        "ground_truth": {
            "classifications": {"CVE-1": "critical", "CVE-2": "medium"},
            "top_3": ["CVE-1"],
        },
        "scoring": {
            "extraction_prompt": "scoring/S1_extraction.txt",
            "metrics": [
                {"name": "classification_accuracy", "type": "per_item_accuracy", "field": "classifications"},
                {"name": "top_3_jaccard", "type": "jaccard", "field": "top_3"},
            ],
            "task_score": "mean(classification_accuracy, top_3_jaccard)",
        },
    }))

    prompts = tmp_path / "prompts"
    (prompts / "roles").mkdir(parents=True)
    (prompts / "briefings").mkdir(parents=True)
    (prompts / "state_templates").mkdir(parents=True)
    (prompts / "scoring").mkdir(parents=True)
    (prompts / "roles" / "lead.txt").write_text("You are Lead.")
    (prompts / "roles" / "analyst.txt").write_text("You are {{ role }}.")
    (prompts / "roles" / "isolated_agent.txt").write_text("Analyst.")
    (prompts / "briefings" / "shared_briefing.txt").write_text(
        "Mission: {{ mission }}\nTeam: {{ team_description }}\n"
        "Max rounds: {{ max_rounds }}\nCriteria: {{ success_criteria }}")
    (prompts / "state_templates" / "self_summary.txt").write_text("Summarize.")
    (prompts / "state_templates" / "state_update.txt").write_text("State: {{ round_num }}")
    (prompts / "scoring" / "S1_extraction.txt").write_text("Extract CVE classifications as JSON.")

    return tmp_path


def test_full_pipeline(full_config, tmp_db_path):
    """Run experiment -> score -> verify results."""
    run_responses = [
        "ASSIGNMENT(analyst_a): Analyze CVE-1\nASSIGNMENT(analyst_b): Analyze CVE-2",
        "CVE-1 appears to be a critical buffer overflow vulnerability",
        "CVE-2 is a medium severity information disclosure",
        "FINAL ANSWER\nCVE-1: critical (buffer overflow), CVE-2: medium (info disclosure). Top priority: CVE-1",
    ] * 5

    run_client = MockLLMClient(run_responses)
    runner = ExperimentRunner(config_dir=full_config, db_path=tmp_db_path, client=run_client)
    runner.run("integration_test")

    store = ResultStore(tmp_db_path)
    runs = store.get_runs("integration_test")
    assert len(runs) == 2

    messages = store.get_messages(runs[0]["id"])
    assert len(messages) > 0

    score_response = json.dumps({
        "classifications": {"CVE-1": "critical", "CVE-2": "medium"},
        "top_3": ["CVE-1"],
    })
    score_client = MockLLMClient([score_response] * 10)
    score_experiment(
        experiment_name="integration_test",
        config_dir=full_config,
        db_path=tmp_db_path,
        client=score_client,
    )

    scores = store.get_scores(runs[0]["id"])
    assert scores is not None
    assert scores["task_score"] == 1.0

    df = store.load_scored_runs("integration_test")
    assert len(df) == 2
    assert all(df["task_score"] == 1.0)
