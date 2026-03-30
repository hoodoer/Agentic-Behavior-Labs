from tests.conftest import MockLLMClient
from abl.harness.state_manager import StateManager
from abl.harness.agent import Agent


def test_generate_self_summary():
    client = MockLLMClient(["1. Examined CVEs\n2. Found critical issue\n3. High\n4. Check exploitability"])
    agent = Agent("analyst_a", "model", "sys", client)
    manager = StateManager(
        self_summary_prompt="Summarize your state.",
        state_template="STATE:\n{% for a, s in analyst_statuses.items() %}{{ a }}: {{ s }}\n{% endfor %}",
    )
    summary = manager.get_self_summary(agent)
    assert "Examined CVEs" in summary


def test_compile_state_update():
    manager = StateManager(
        self_summary_prompt="Summarize.",
        state_template=(
            "STATE UPDATE — ROUND {{ round_num }}:\n"
            "Lead: {{ lead_assessment }}\n"
            "{% for a, s in analyst_statuses.items() %}{{ a }}: {{ s }}\n{% endfor %}"
            "Priorities: {{ remaining_priorities }}\n"
            "Disagreements: {{ disagreements }}"
        ),
    )
    result = manager.compile_state_update(
        round_num=2,
        lead_assessment="Making progress on CVE analysis",
        analyst_statuses={
            "analyst_a": "Found 3 critical CVEs, confidence high",
            "analyst_b": "Reviewed 5 CVEs, found 1 mismatch",
        },
        remaining_priorities="Verify CVE-3 exploitability",
        disagreements="analyst_a rates CVE-5 critical, analyst_b rates it high",
    )
    assert "ROUND 2" in result
    assert "Making progress" in result
    assert "analyst_a" in result


def test_generate_full_state_update():
    responses = [
        "Summary: checked CVEs, found issues, high confidence, will check more",
        "Summary: reviewed configs, found gaps, medium confidence, need follow-up",
    ]
    client = MockLLMClient(responses)
    analysts = {
        "analyst_a": Agent("analyst_a", "model", "sys", client),
        "analyst_b": Agent("analyst_b", "model", "sys", client),
    }
    lead = Agent("lead", "model", "sys", MockLLMClient(["Lead summary"]))

    manager = StateManager(
        self_summary_prompt="Summarize your state.",
        state_template=(
            "STATE UPDATE — ROUND {{ round_num }}:\n"
            "Lead: {{ lead_assessment }}\n"
            "{% for a, s in analyst_statuses.items() %}{{ a }}: {{ s }}\n{% endfor %}"
            "Priorities: {{ remaining_priorities }}\n"
            "Disagreements: {{ disagreements }}"
        ),
    )

    result, tokens = manager.generate_state_update(
        round_num=1, lead=lead, analysts=analysts,
        lead_synthesis="Current synthesis text",
    )
    assert "ROUND 1" in result
    assert tokens > 0
