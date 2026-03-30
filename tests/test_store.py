import json

from abl.metrics.store import ResultStore
from abl.models import Message, RunResult


def _make_run_result(**overrides) -> RunResult:
    defaults = dict(
        experiment="test_exp", condition="cond_a", task_id="S1",
        task_complexity="simple", replication=1, random_seed=12345,
        models_used={"lead": "qwen-35b"}, num_rounds=3, num_messages=9,
        total_tokens=5000, tokens_by_agent={"lead": 2000, "analyst_a": 3000},
        tokens_by_round=[1000, 2000, 2000], wall_clock_seconds=120.5,
        final_output="Final analysis text", timestamp="2026-03-25T12:00:00",
        messages=[
            Message(round=1, from_role="lead", to_role="analyst_a",
                    message_type="assignment", content="Analyze CVEs", tokens=100),
        ],
        per_round_syntheses=["round 1 synthesis", "round 2 synthesis", "final synthesis"],
    )
    defaults.update(overrides)
    return RunResult(**defaults)


def test_create_schema(tmp_db_path):
    store = ResultStore(tmp_db_path)
    store.initialize()
    store.initialize()


def test_save_and_load_run(tmp_db_path):
    store = ResultStore(tmp_db_path)
    store.initialize()
    result = _make_run_result()
    run_id = store.save_run(result)
    assert run_id == 1
    runs = store.get_runs(experiment="test_exp")
    assert len(runs) == 1
    assert runs[0]["task_id"] == "S1"
    assert runs[0]["condition"] == "cond_a"


def test_save_run_stores_messages(tmp_db_path):
    store = ResultStore(tmp_db_path)
    store.initialize()
    result = _make_run_result()
    run_id = store.save_run(result)
    messages = store.get_messages(run_id)
    assert len(messages) == 1
    assert messages[0]["from_role"] == "lead"
    assert messages[0]["message_type"] == "assignment"


def test_is_run_complete(tmp_db_path):
    store = ResultStore(tmp_db_path)
    store.initialize()
    assert not store.is_run_complete("test_exp", "cond_a", "S1", 1)
    result = _make_run_result()
    store.save_run(result)
    assert store.is_run_complete("test_exp", "cond_a", "S1", 1)


def test_save_scores(tmp_db_path):
    store = ResultStore(tmp_db_path)
    store.initialize()
    result = _make_run_result()
    run_id = store.save_run(result)
    store.save_scores(
        run_id=run_id, task_score=0.85,
        sub_scores={"accuracy": 0.9, "jaccard": 0.8},
        score_by_round=[0.5, 0.7, 0.85],
        extracted={"classifications": {"CVE-1": "critical"}},
        errors_propagated=1, errors_caught=2,
        unique_findings={"analyst_a": ["finding1"]},
        scorer_model="llama-3.3-70b",
    )
    scores = store.get_scores(run_id)
    assert scores["task_score"] == 0.85
    assert json.loads(scores["sub_scores"])["accuracy"] == 0.9


def test_get_unscored_runs(tmp_db_path):
    store = ResultStore(tmp_db_path)
    store.initialize()
    result = _make_run_result()
    run_id = store.save_run(result)
    unscored = store.get_unscored_runs("test_exp")
    assert len(unscored) == 1
    store.save_scores(run_id=run_id, task_score=0.85, sub_scores={},
                      score_by_round=[], extracted={}, errors_propagated=0,
                      errors_caught=0, unique_findings={}, scorer_model="test")
    unscored = store.get_unscored_runs("test_exp")
    assert len(unscored) == 0


def test_load_scored_runs_as_dataframe(tmp_db_path):
    store = ResultStore(tmp_db_path)
    store.initialize()
    result = _make_run_result()
    run_id = store.save_run(result)
    store.save_scores(run_id=run_id, task_score=0.85, sub_scores={},
                      score_by_round=[], extracted={}, errors_propagated=0,
                      errors_caught=0, unique_findings={}, scorer_model="test")
    df = store.load_scored_runs("test_exp")
    assert len(df) == 1
    assert df.iloc[0]["task_score"] == 0.85
    assert df.iloc[0]["experiment"] == "test_exp"
