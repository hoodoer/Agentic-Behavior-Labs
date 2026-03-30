from abl.metrics.collector import MetricsCollector


def test_collector_record_message():
    collector = MetricsCollector()
    collector.record_message(round=1, from_role="lead", to_role="analyst_a",
                             message_type="assignment", content="Do analysis", tokens=100)
    assert len(collector.messages) == 1
    assert collector.messages[0].from_role == "lead"


def test_collector_record_round_tokens():
    collector = MetricsCollector()
    collector.add_round_tokens(1, 500)
    collector.add_round_tokens(2, 700)
    assert collector.tokens_by_round == [500, 700]


def test_collector_record_agent_tokens():
    collector = MetricsCollector()
    collector.add_agent_tokens("lead", 200)
    collector.add_agent_tokens("analyst_a", 300)
    collector.add_agent_tokens("lead", 100)
    assert collector.tokens_by_agent["lead"] == 300
    assert collector.tokens_by_agent["analyst_a"] == 300


def test_collector_record_synthesis():
    collector = MetricsCollector()
    collector.record_synthesis(1, "Round 1 analysis")
    collector.record_synthesis(2, "Round 2 final")
    assert len(collector.per_round_syntheses) == 2
    assert collector.per_round_syntheses[0] == "Round 1 analysis"


def test_collector_total_tokens():
    collector = MetricsCollector()
    collector.add_agent_tokens("lead", 200)
    collector.add_agent_tokens("analyst_a", 300)
    assert collector.total_tokens == 500
