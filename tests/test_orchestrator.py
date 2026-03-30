import pytest

from tests.conftest import MockLLMClient
from abl.harness.orchestrator import run_task, parse_assignments
from abl.harness.team import Team
from abl.harness.agent import Agent
from abl.metrics.collector import MetricsCollector
from abl.models import ConditionConfig, ModelConfig, TeamConfig, TaskConfig


def _make_task() -> TaskConfig:
    return TaskConfig(
        id="S1", name="CVE Triage", complexity="simple",
        description="Classify CVEs", prompt="Analyze these 10 CVEs:\nCVE-2024-0001: ...",
        input_data={}, ground_truth={}, scoring={},
    )


def _make_team(responses: list[str]) -> Team:
    client = MockLLMClient(responses)
    lead = Agent("lead", "test-model", "Lead prompt", client)
    analysts = {
        "analyst_a": Agent("analyst_a", "test-model", "Analyst prompt", client),
        "analyst_b": Agent("analyst_b", "test-model", "Analyst prompt", client),
    }
    config = TeamConfig(sharing_level="shared_briefing", max_rounds=3)
    return Team(lead, analysts, config)


class TestParseAssignments:
    def test_parse_single_assignment(self):
        text = "Let me split this up.\nASSIGNMENT(analyst_a): Analyze CVE-1 through CVE-5"
        result = parse_assignments(text, ["analyst_a", "analyst_b"])
        assert "analyst_a" in result
        assert "CVE-1" in result["analyst_a"]

    def test_parse_multiple_assignments(self):
        text = (
            "ASSIGNMENT(analyst_a): Do the first half\n"
            "ASSIGNMENT(analyst_b): Do the second half"
        )
        result = parse_assignments(text, ["analyst_a", "analyst_b"])
        assert len(result) == 2
        assert "first half" in result["analyst_a"]

    def test_fallback_on_no_markers(self):
        text = "Here is my analysis plan: look at everything"
        result = parse_assignments(text, ["analyst_a", "analyst_b"])
        assert result["analyst_a"] == text
        assert result["analyst_b"] == text


class TestRunTask:
    def test_basic_run_completes(self):
        responses = [
            "ASSIGNMENT(analyst_a): Analyze first 5\nASSIGNMENT(analyst_b): Analyze last 5",
            "Finding: CVE-1 is critical",
            "Finding: CVE-6 is low",
            "FINAL ANSWER\nCVE-1: critical, CVE-6: low",
        ]
        team = _make_team(responses)
        task = _make_task()
        collector = MetricsCollector()
        result = run_task(team, task, collector)
        assert "FINAL ANSWER" in result.final_output
        assert result.num_rounds == 1
        assert len(collector.messages) > 0
        assert len(collector.per_round_syntheses) >= 1

    def test_runs_multiple_rounds_until_final(self):
        responses = [
            "ASSIGNMENT(analyst_a): Check CVEs\nASSIGNMENT(analyst_b): Check configs",
            "Found CVE issues", "Found config issues",
            "Need more detail.\nASSIGNMENT(analyst_a): Deep dive CVE-3\nASSIGNMENT(analyst_b): Verify configs",
            "CVE-3 is exploitable", "Configs verified",
            "FINAL ANSWER\nComplete analysis here",
        ]
        team = _make_team(responses)
        task = _make_task()
        collector = MetricsCollector()
        result = run_task(team, task, collector)
        assert result.num_rounds == 2

    def test_stops_at_max_rounds(self):
        responses = ["ASSIGNMENT(analyst_a): X\nASSIGNMENT(analyst_b): Y"] + \
                    ["some finding"] * 20
        team = _make_team(responses)
        task = _make_task()
        collector = MetricsCollector()
        result = run_task(team, task, collector)
        assert result.num_rounds == 3

    def test_collector_tracks_tokens(self):
        responses = [
            "ASSIGNMENT(analyst_a): Go\nASSIGNMENT(analyst_b): Go",
            "Found stuff", "Found more",
            "FINAL ANSWER\nDone",
        ]
        team = _make_team(responses)
        task = _make_task()
        collector = MetricsCollector()
        run_task(team, task, collector)
        assert collector.total_tokens > 0
        assert "lead" in collector.tokens_by_agent
