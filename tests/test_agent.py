from abl.harness.agent import Agent
from abl.models import TokenUsage


def test_agent_act(mock_llm):
    agent = Agent(role="analyst_a", model_id="test-model",
                  system_prompt="You are an analyst.", client=mock_llm)
    response = agent.act("Analyze these CVEs")
    assert response.text == "Mock response"
    assert len(agent.message_history) == 2
    assert agent.message_history[0] == {"role": "user", "content": "Analyze these CVEs"}
    assert agent.message_history[1] == {"role": "assistant", "content": "Mock response"}


def test_agent_accumulates_history(mock_llm):
    mock_llm.responses = ["First response", "Second response"]
    agent = Agent(role="lead", model_id="m", system_prompt="sys", client=mock_llm)
    agent.act("Message 1")
    agent.act("Message 2")
    assert len(agent.message_history) == 4
    assert len(mock_llm.calls[1]["messages"]) == 3


def test_agent_tracks_tokens(mock_llm):
    agent = Agent(role="lead", model_id="m", system_prompt="sys", client=mock_llm)
    agent.act("Hello")
    agent.act("World")
    assert agent.token_usage.total_tokens > 0
    assert agent.token_usage.prompt_tokens > 0
    assert agent.token_usage.completion_tokens > 0


def test_agent_reset(mock_llm):
    agent = Agent(role="lead", model_id="m", system_prompt="sys", client=mock_llm)
    agent.act("Hello")
    assert len(agent.message_history) == 2
    agent.reset()
    assert len(agent.message_history) == 0
    assert agent.token_usage.total_tokens == 0
