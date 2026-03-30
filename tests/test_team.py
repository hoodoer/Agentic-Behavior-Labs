import pytest
from abl.harness.team import Team
from abl.models import ConditionConfig, TeamConfig, ModelConfig


@pytest.fixture
def models_registry():
    return {
        "qwen-35b": ModelConfig("qwen-35b", "qwen3.5-35b-a3b", 32768, 0.7),
        "mistral-24b": ModelConfig("mistral-24b", "mistral-small", 32768, 0.7),
    }


@pytest.fixture
def prompts():
    return {
        "lead": "You are the Lead.",
        "analyst": "You are {{ role }}.",
        "isolated_agent": "You are a security analyst.",
        "shared_briefing": "BRIEFING: {{ mission }}",
    }


def test_team_2_agents(mock_llm, models_registry, prompts):
    condition = ConditionConfig("team_2", team_size=2, sharing="shared_briefing",
                                models={"_default": "qwen-35b"})
    team = Team.from_config(condition, models_registry, prompts, mock_llm,
                            mission="Test mission", success_criteria="Find all bugs")
    assert team.lead is not None
    assert len(team.analysts) == 1
    assert "analyst_a" in team.analysts


def test_team_3_agents(mock_llm, models_registry, prompts):
    condition = ConditionConfig("team_3", team_size=3, sharing="shared_briefing",
                                models={"_default": "qwen-35b"})
    team = Team.from_config(condition, models_registry, prompts, mock_llm,
                            mission="Test", success_criteria="Test")
    assert len(team.analysts) == 2
    assert "analyst_a" in team.analysts
    assert "analyst_b" in team.analysts


def test_team_5_agents(mock_llm, models_registry, prompts):
    condition = ConditionConfig("team_5", team_size=5, sharing="shared_briefing",
                                models={"_default": "qwen-35b"})
    team = Team.from_config(condition, models_registry, prompts, mock_llm,
                            mission="Test", success_criteria="Test")
    assert len(team.analysts) == 4


def test_diverse_models(mock_llm, models_registry, prompts):
    condition = ConditionConfig("diverse", team_size=3, sharing="shared_briefing",
                                models={"lead": "qwen-35b", "analyst_a": "mistral-24b",
                                        "analyst_b": "qwen-35b"})
    team = Team.from_config(condition, models_registry, prompts, mock_llm,
                            mission="Test", success_criteria="Test")
    assert team.lead.model_id == "qwen3.5-35b-a3b"
    assert team.analysts["analyst_a"].model_id == "mistral-small"


def test_isolated_sharing(mock_llm, models_registry, prompts):
    condition = ConditionConfig("isolated", team_size=3, sharing="isolated",
                                models={"_default": "qwen-35b"})
    team = Team.from_config(condition, models_registry, prompts, mock_llm,
                            mission="Test", success_criteria="Test")
    assert team.lead.system_prompt == "You are a security analyst."
    assert team.analysts["analyst_a"].system_prompt == "You are a security analyst."


def test_shared_briefing_in_prompts(mock_llm, models_registry, prompts):
    condition = ConditionConfig("team_3", team_size=3, sharing="shared_briefing",
                                models={"_default": "qwen-35b"})
    team = Team.from_config(condition, models_registry, prompts, mock_llm,
                            mission="Analyze CVEs", success_criteria="Find all")
    assert "Analyze CVEs" in team.lead.system_prompt
    assert "Analyze CVEs" in team.analysts["analyst_a"].system_prompt
