from abl.models import (
    CompletionResult, TokenUsage, AgentResponse, Message,
    RunResult, TaskConfig, ModelConfig, ConditionConfig,
    ExperimentConfig, TeamConfig,
)


def test_completion_result():
    r = CompletionResult(text="hello", prompt_tokens=10, completion_tokens=5, total_tokens=15)
    assert r.text == "hello"
    assert r.total_tokens == 15


def test_token_usage_add():
    usage = TokenUsage()
    assert usage.total_tokens == 0
    r = CompletionResult(text="x", prompt_tokens=100, completion_tokens=50, total_tokens=150)
    usage.add(r)
    assert usage.prompt_tokens == 100
    assert usage.completion_tokens == 50
    assert usage.total_tokens == 150
    usage.add(r)
    assert usage.total_tokens == 300


def test_message():
    m = Message(round=1, from_role="lead", to_role="analyst_a",
                message_type="assignment", content="do this", tokens=42)
    assert m.message_type == "assignment"


def test_task_config():
    t = TaskConfig(id="S1", name="CVE Triage", complexity="simple",
                   description="test", prompt="analyze", input_data={},
                   ground_truth={}, scoring={})
    assert t.complexity == "simple"


def test_condition_config():
    c = ConditionConfig(name="team_3", team_size=3, sharing="shared_briefing",
                        models={"lead": "qwen-35b", "analyst_a": "qwen-35b"})
    assert c.team_size == 3


def test_team_config_defaults():
    tc = TeamConfig(sharing_level="shared_briefing")
    assert tc.max_rounds == 5
