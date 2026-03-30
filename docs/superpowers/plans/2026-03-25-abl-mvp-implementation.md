# ABL MVP Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a config-driven experiment harness that runs three multi-agent team cognition experiments against local LLM models via LM Studio, with batch scoring and statistical analysis.

**Architecture:** Python package (`abl/`) with CLI entry points. Config-driven via YAML (experiments, models, tasks, prompts). SQLite for results storage. Direct OpenAI-compatible API calls to LM Studio — no frameworks. Batch scoring decoupled from experiment runs.

**Tech Stack:** Python 3.11+, openai, pandas, scipy, matplotlib, seaborn, pyyaml, jinja2, pytest

**Spec:** `docs/superpowers/specs/2026-03-25-abl-mvp-design.md`

---

## File Map

### Python Package (`abl/`)

| File | Responsibility |
|------|---------------|
| `abl/__init__.py` | Package marker, version |
| `abl/__main__.py` | `python -m abl` entry point |
| `abl/cli.py` | Argument parsing for run/score/analyze commands |
| `abl/models.py` | Shared dataclasses: CompletionResult, AgentResponse, RunResult, TaskConfig, etc. |
| `abl/config.py` | YAML loading for experiments, models, tasks; Jinja2 prompt rendering |
| `abl/harness/__init__.py` | Package marker |
| `abl/harness/llm_client.py` | LMStudioClient: OpenAI-compatible wrapper with token tracking |
| `abl/harness/agent.py` | Agent: single agent with role, model, history, act() |
| `abl/harness/team.py` | Team: assembly from config, holds lead + analysts |
| `abl/harness/orchestrator.py` | run_task(): turn-based message passing, round management |
| `abl/harness/state_manager.py` | Shared state generation for Exp 2 Condition C |
| `abl/harness/scorer.py` | Two-phase scoring: LLM extraction + mechanical comparison |
| `abl/metrics/__init__.py` | Package marker |
| `abl/metrics/collector.py` | MetricsCollector: assembles RunMetrics during a run |
| `abl/metrics/store.py` | ResultStore: SQLite CRUD, schema creation |
| `abl/analysis/__init__.py` | Package marker |
| `abl/analysis/statistics.py` | ANOVA, effect sizes, CIs, planned contrasts |
| `abl/analysis/plots.py` | Matplotlib/seaborn visualizations |

### Tests (`tests/`)

| File | Tests |
|------|-------|
| `tests/conftest.py` | Shared fixtures: mock LLM client, temp SQLite DB, sample configs |
| `tests/test_models.py` | Dataclass construction and validation |
| `tests/test_config.py` | YAML loading, prompt rendering |
| `tests/test_llm_client.py` | Client calls, retry logic, token tracking |
| `tests/test_agent.py` | Agent act(), history accumulation, token tracking |
| `tests/test_team.py` | Team assembly for each team size |
| `tests/test_orchestrator.py` | Run loop, convergence, message routing |
| `tests/test_state_manager.py` | State update generation and compilation |
| `tests/test_store.py` | SQLite schema, CRUD, resumability |
| `tests/test_collector.py` | Metrics assembly during run |
| `tests/test_scorer.py` | Mechanical scoring functions (all 5 types) |
| `tests/test_cli.py` | CLI argument parsing |
| `tests/test_analysis.py` | Statistics and plot generation |
| `tests/test_integration.py` | End-to-end with mock LLM |

### Config Files

| File | Content |
|------|---------|
| `config/models.yaml` | Model registry (3 models) |
| `config/experiments.yaml` | 3 experiment definitions |
| `config/tasks/S1_cve_triage.yaml` | Task with input data + ground truth |
| `config/tasks/S2_log_analysis.yaml` | " |
| `config/tasks/S3_config_audit.yaml` | " |
| `config/tasks/S4_firewall_review.yaml` | " |
| `config/tasks/C1_web_app_analysis.yaml` | " |
| `config/tasks/C2_threat_model.yaml` | " |
| `config/tasks/C3_incident_response.yaml` | " |
| `config/tasks/C4_attack_chain.yaml` | " |
| `config/prompts/roles/lead.txt` | Lead system prompt |
| `config/prompts/roles/analyst.txt` | Analyst system prompt |
| `config/prompts/roles/isolated_agent.txt` | Generic prompt (Exp 2A) |
| `config/prompts/briefings/shared_briefing.txt` | Jinja2 template |
| `config/prompts/state_templates/state_update.txt` | Jinja2 template |
| `config/prompts/state_templates/self_summary.txt` | Agent self-summary prompt |
| `config/prompts/scoring/S1_extraction.txt` | Per-task extraction prompts (x8) |

---

## Task 1: Project Scaffolding and Data Models

**Files:**
- Create: `pyproject.toml`
- Create: `abl/__init__.py`
- Create: `abl/__main__.py`
- Create: `abl/models.py`
- Create: `abl/harness/__init__.py`
- Create: `abl/metrics/__init__.py`
- Create: `abl/analysis/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/conftest.py`
- Create: `tests/test_models.py`

- [ ] **Step 1: Create pyproject.toml**

```toml
[build-system]
requires = ["setuptools>=68.0"]
build-backend = "setuptools.build_meta"

[project]
name = "abl"
version = "0.1.0"
description = "Agentic Behavior Labs - Multi-Agent Team Cognition Experiments"
requires-python = ">=3.11"
dependencies = [
    "openai>=1.0",
    "pandas>=2.0",
    "scipy>=1.11",
    "matplotlib>=3.7",
    "seaborn>=0.12",
    "pyyaml>=6.0",
    "jinja2>=3.1",
    "statsmodels>=0.14",
]

[project.optional-dependencies]
dev = ["pytest>=7.0", "pytest-mock>=3.0"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

- [ ] **Step 2: Create package structure**

`abl/__init__.py`:
```python
__version__ = "0.1.0"
```

`abl/__main__.py`:
```python
from abl.cli import main

if __name__ == "__main__":
    main()
```

`abl/harness/__init__.py`, `abl/metrics/__init__.py`, `abl/analysis/__init__.py`, `tests/__init__.py`: empty files.

- [ ] **Step 3: Create data models with tests**

`abl/models.py`:
```python
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CompletionResult:
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def add(self, result: CompletionResult) -> None:
        self.prompt_tokens += result.prompt_tokens
        self.completion_tokens += result.completion_tokens


@dataclass
class AgentResponse:
    text: str
    tokens: CompletionResult


@dataclass
class Message:
    round: int
    from_role: str
    to_role: str
    message_type: str  # "assignment" | "finding" | "follow_up" | "synthesis" | "state_update"
    content: str
    tokens: int


@dataclass
class RunResult:
    experiment: str
    condition: str
    task_id: str
    task_complexity: str
    replication: int
    random_seed: int
    models_used: dict[str, str]
    num_rounds: int
    num_messages: int
    total_tokens: int
    tokens_by_agent: dict[str, int]
    tokens_by_round: list[int]
    wall_clock_seconds: float
    final_output: str
    messages: list[Message]
    per_round_syntheses: list[str]
    timestamp: str


@dataclass
class TaskConfig:
    id: str
    name: str
    complexity: str  # "simple" | "complex"
    description: str
    prompt: str
    input_data: dict[str, Any]
    ground_truth: dict[str, Any]
    scoring: dict[str, Any]


@dataclass
class ModelConfig:
    name: str
    model_id: str
    context_length: int
    default_temperature: float


@dataclass
class ConditionConfig:
    name: str
    team_size: int
    sharing: str  # "isolated" | "shared_briefing" | "shared_state"
    models: dict[str, str]  # role -> model name


@dataclass
class ExperimentConfig:
    name: str
    description: str
    tasks: list[str]
    replications: int
    conditions: dict[str, ConditionConfig]


@dataclass
class TeamConfig:
    sharing_level: str
    max_rounds: int = 5
```

`tests/test_models.py`:
```python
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
```

- [ ] **Step 4: Create conftest.py with shared fixtures**

`tests/conftest.py`:
```python
import os
import sqlite3
import tempfile

import pytest

from abl.models import CompletionResult


class MockLLMClient:
    """Mock LLM client that returns canned responses."""

    def __init__(self, responses: list[str] | None = None):
        self.responses = responses or ["Mock response"]
        self._call_count = 0
        self.calls: list[dict] = []

    def complete(self, model_id: str, system_prompt: str,
                 messages: list[dict], temperature: float = 0.7) -> CompletionResult:
        self.calls.append({
            "model_id": model_id,
            "system_prompt": system_prompt,
            "messages": messages,
            "temperature": temperature,
        })
        text = self.responses[self._call_count % len(self.responses)]
        self._call_count += 1
        return CompletionResult(
            text=text,
            prompt_tokens=len(system_prompt.split()) * 2,
            completion_tokens=len(text.split()) * 2,
            total_tokens=len(system_prompt.split()) * 2 + len(text.split()) * 2,
        )


@pytest.fixture
def mock_llm():
    return MockLLMClient()


@pytest.fixture
def tmp_db_path():
    with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
        path = f.name
    yield path
    os.unlink(path)


@pytest.fixture
def sample_models_config():
    return {
        "qwen-35b": {
            "model_id": "qwen3.5-35b-a3b",
            "context_length": 32768,
            "default_temperature": 0.7,
        },
        "mistral-24b": {
            "model_id": "mistral-small-3.2-24b-instruct",
            "context_length": 32768,
            "default_temperature": 0.7,
        },
        "scorer": {
            "model_id": "llama-3.3-70b-instruct",
            "context_length": 16384,
            "default_temperature": 0.0,
        },
    }
```

- [ ] **Step 5: Install package and run tests**

```bash
cd /Users/drewkirkpatrick/VirtualEnv/abl
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
pytest tests/test_models.py -v
```

Expected: All tests pass.

- [ ] **Step 6: Initialize git and commit**

```bash
git init
echo -e ".venv/\n__pycache__/\n*.pyc\n*.egg-info/\nresults/*.db\nresults/reports/\n.pytest_cache/\ndist/\nbuild/" > .gitignore
git add pyproject.toml .gitignore abl/ tests/
git commit -m "feat: project scaffolding with data models and test fixtures"
```

---

## Task 2: SQLite Store

**Files:**
- Create: `abl/metrics/store.py`
- Create: `tests/test_store.py`

- [ ] **Step 1: Write failing tests for store**

`tests/test_store.py`:
```python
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
    # Should not raise on second call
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
        run_id=run_id,
        task_score=0.85,
        sub_scores={"accuracy": 0.9, "jaccard": 0.8},
        score_by_round=[0.5, 0.7, 0.85],
        extracted={"classifications": {"CVE-1": "critical"}},
        errors_propagated=1,
        errors_caught=2,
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_store.py -v
```

Expected: FAIL — `ModuleNotFoundError: No module named 'abl.metrics.store'`

- [ ] **Step 3: Implement ResultStore**

`abl/metrics/store.py`:
```python
import json
import sqlite3
from datetime import datetime, timezone
from typing import Any

import pandas as pd

from abl.models import RunResult

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment      TEXT NOT NULL,
    condition       TEXT NOT NULL,
    task_id         TEXT NOT NULL,
    task_complexity TEXT NOT NULL,
    replication     INTEGER NOT NULL,
    random_seed     INTEGER NOT NULL,
    models_used     TEXT NOT NULL,
    num_rounds      INTEGER NOT NULL,
    num_messages    INTEGER NOT NULL,
    total_tokens    INTEGER NOT NULL,
    tokens_by_agent TEXT NOT NULL,
    tokens_by_round TEXT NOT NULL,
    wall_clock_seconds REAL NOT NULL,
    final_output    TEXT NOT NULL,
    timestamp       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS scores (
    run_id          INTEGER PRIMARY KEY REFERENCES runs(id),
    task_score      REAL NOT NULL,
    sub_scores      TEXT NOT NULL,
    score_by_round  TEXT NOT NULL,
    extracted       TEXT NOT NULL,
    errors_propagated INTEGER NOT NULL,
    errors_caught   INTEGER NOT NULL,
    unique_findings TEXT NOT NULL,
    scorer_model    TEXT NOT NULL,
    scored_at       TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES runs(id),
    round           INTEGER NOT NULL,
    from_role       TEXT NOT NULL,
    to_role         TEXT NOT NULL,
    message_type    TEXT NOT NULL,
    content         TEXT NOT NULL,
    tokens          INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_runs_lookup
    ON runs(experiment, condition, task_id, replication);
CREATE INDEX IF NOT EXISTS idx_messages_run
    ON messages(run_id);
"""


class ResultStore:
    def __init__(self, db_path: str):
        self.db_path = db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def initialize(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    def save_run(self, result: RunResult) -> int:
        with self._connect() as conn:
            cursor = conn.execute(
                """INSERT INTO runs
                   (experiment, condition, task_id, task_complexity, replication,
                    random_seed, models_used, num_rounds, num_messages, total_tokens,
                    tokens_by_agent, tokens_by_round, wall_clock_seconds,
                    final_output, timestamp)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (result.experiment, result.condition, result.task_id,
                 result.task_complexity, result.replication, result.random_seed,
                 json.dumps(result.models_used), result.num_rounds,
                 result.num_messages, result.total_tokens,
                 json.dumps(result.tokens_by_agent),
                 json.dumps(result.tokens_by_round),
                 result.wall_clock_seconds, result.final_output, result.timestamp),
            )
            run_id = cursor.lastrowid
            for msg in result.messages:
                conn.execute(
                    """INSERT INTO messages
                       (run_id, round, from_role, to_role, message_type, content, tokens)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (run_id, msg.round, msg.from_role, msg.to_role,
                     msg.message_type, msg.content, msg.tokens),
                )
            return run_id

    def is_run_complete(self, experiment: str, condition: str,
                        task_id: str, replication: int) -> bool:
        with self._connect() as conn:
            row = conn.execute(
                """SELECT 1 FROM runs
                   WHERE experiment=? AND condition=? AND task_id=? AND replication=?""",
                (experiment, condition, task_id, replication),
            ).fetchone()
            return row is not None

    def get_runs(self, experiment: str, condition: str | None = None,
                 task_id: str | None = None) -> list[dict]:
        query = "SELECT * FROM runs WHERE experiment=?"
        params: list[Any] = [experiment]
        if condition:
            query += " AND condition=?"
            params.append(condition)
        if task_id:
            query += " AND task_id=?"
            params.append(task_id)
        with self._connect() as conn:
            return [dict(row) for row in conn.execute(query, params).fetchall()]

    def get_messages(self, run_id: int) -> list[dict]:
        with self._connect() as conn:
            return [dict(row) for row in conn.execute(
                "SELECT * FROM messages WHERE run_id=? ORDER BY id", (run_id,)
            ).fetchall()]

    def save_scores(self, run_id: int, task_score: float, sub_scores: dict,
                    score_by_round: list, extracted: dict,
                    errors_propagated: int, errors_caught: int,
                    unique_findings: dict, scorer_model: str) -> None:
        with self._connect() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO scores
                   (run_id, task_score, sub_scores, score_by_round, extracted,
                    errors_propagated, errors_caught, unique_findings,
                    scorer_model, scored_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (run_id, task_score, json.dumps(sub_scores),
                 json.dumps(score_by_round), json.dumps(extracted),
                 errors_propagated, errors_caught, json.dumps(unique_findings),
                 scorer_model,
                 datetime.now(timezone.utc).isoformat()),
            )

    def get_scores(self, run_id: int) -> dict | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM scores WHERE run_id=?", (run_id,)
            ).fetchone()
            return dict(row) if row else None

    def get_unscored_runs(self, experiment: str) -> list[dict]:
        with self._connect() as conn:
            return [dict(row) for row in conn.execute(
                """SELECT r.* FROM runs r
                   LEFT JOIN scores s ON r.id = s.run_id
                   WHERE r.experiment=? AND s.run_id IS NULL""",
                (experiment,),
            ).fetchall()]

    def load_scored_runs(self, experiment: str) -> pd.DataFrame:
        with self._connect() as conn:
            query = """
                SELECT r.*, s.task_score, s.sub_scores, s.score_by_round,
                       s.errors_propagated, s.errors_caught, s.unique_findings
                FROM runs r
                JOIN scores s ON r.id = s.run_id
                WHERE r.experiment=?
            """
            return pd.read_sql_query(query, conn, params=(experiment,))
```

- [ ] **Step 4: Run tests to verify they pass**

```bash
pytest tests/test_store.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/metrics/store.py tests/test_store.py
git commit -m "feat: SQLite result store with schema, CRUD, and resumability"
```

---

## Task 3: LLM Client

**Files:**
- Create: `abl/harness/llm_client.py`
- Create: `tests/test_llm_client.py`

- [ ] **Step 1: Write failing tests**

`tests/test_llm_client.py`:
```python
import json
from unittest.mock import MagicMock, patch

from abl.harness.llm_client import LMStudioClient
from abl.models import CompletionResult


def _mock_openai_response(content="Test response", prompt_tokens=10,
                          completion_tokens=5):
    response = MagicMock()
    response.choices = [MagicMock()]
    response.choices[0].message.content = content
    response.usage.prompt_tokens = prompt_tokens
    response.usage.completion_tokens = completion_tokens
    response.usage.total_tokens = prompt_tokens + completion_tokens
    return response


@patch("abl.harness.llm_client.OpenAI")
def test_complete_basic(mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_client.chat.completions.create.return_value = _mock_openai_response()

    client = LMStudioClient(base_url="http://localhost:1234/v1")
    result = client.complete(
        model_id="test-model",
        system_prompt="You are helpful.",
        messages=[{"role": "user", "content": "Hello"}],
    )

    assert isinstance(result, CompletionResult)
    assert result.text == "Test response"
    assert result.prompt_tokens == 10
    assert result.completion_tokens == 5
    assert result.total_tokens == 15


@patch("abl.harness.llm_client.OpenAI")
def test_complete_passes_temperature(mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_client.chat.completions.create.return_value = _mock_openai_response()

    client = LMStudioClient()
    client.complete(
        model_id="test-model",
        system_prompt="sys",
        messages=[{"role": "user", "content": "hi"}],
        temperature=0.0,
    )

    call_kwargs = mock_client.chat.completions.create.call_args[1]
    assert call_kwargs["temperature"] == 0.0


@patch("abl.harness.llm_client.OpenAI")
def test_complete_builds_messages_with_system(mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_client.chat.completions.create.return_value = _mock_openai_response()

    client = LMStudioClient()
    client.complete(
        model_id="model",
        system_prompt="Be a pirate.",
        messages=[{"role": "user", "content": "Hello"}],
    )

    call_kwargs = mock_client.chat.completions.create.call_args[1]
    sent_messages = call_kwargs["messages"]
    assert sent_messages[0] == {"role": "system", "content": "Be a pirate."}
    assert sent_messages[1] == {"role": "user", "content": "Hello"}


@patch("abl.harness.llm_client.OpenAI")
def test_retry_on_connection_error(mock_openai_cls):
    mock_client = MagicMock()
    mock_openai_cls.return_value = mock_client
    mock_client.chat.completions.create.side_effect = [
        ConnectionError("refused"),
        _mock_openai_response(content="retry worked"),
    ]

    client = LMStudioClient(max_retries=3, retry_delay=0.0)
    result = client.complete(
        model_id="model", system_prompt="sys",
        messages=[{"role": "user", "content": "hi"}],
    )
    assert result.text == "retry worked"
    assert mock_client.chat.completions.create.call_count == 2
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_llm_client.py -v
```

Expected: FAIL — module not found.

- [ ] **Step 3: Implement LMStudioClient**

`abl/harness/llm_client.py`:
```python
import time
import logging

from openai import OpenAI

from abl.models import CompletionResult

logger = logging.getLogger(__name__)


class LMStudioClient:
    def __init__(self, base_url: str = "http://localhost:1234/v1",
                 max_retries: int = 5, retry_delay: float = 2.0):
        self.client = OpenAI(base_url=base_url, api_key="lm-studio")
        self.max_retries = max_retries
        self.retry_delay = retry_delay

    def complete(self, model_id: str, system_prompt: str,
                 messages: list[dict], temperature: float = 0.7) -> CompletionResult:
        full_messages = [{"role": "system", "content": system_prompt}] + messages

        last_error = None
        for attempt in range(self.max_retries):
            try:
                response = self.client.chat.completions.create(
                    model=model_id,
                    messages=full_messages,
                    temperature=temperature,
                )
                return CompletionResult(
                    text=response.choices[0].message.content,
                    prompt_tokens=response.usage.prompt_tokens,
                    completion_tokens=response.usage.completion_tokens,
                    total_tokens=response.usage.total_tokens,
                )
            except (ConnectionError, OSError) as e:
                last_error = e
                if attempt < self.max_retries - 1:
                    wait = self.retry_delay * (2 ** attempt)
                    logger.warning(f"LLM call failed (attempt {attempt + 1}), retrying in {wait}s: {e}")
                    time.sleep(wait)
        raise ConnectionError(f"LLM call failed after {self.max_retries} attempts: {last_error}")
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_llm_client.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/harness/llm_client.py tests/test_llm_client.py
git commit -m "feat: LM Studio client with retry logic and token tracking"
```

---

## Task 4: Agent

**Files:**
- Create: `abl/harness/agent.py`
- Create: `tests/test_agent.py`

- [ ] **Step 1: Write failing tests**

`tests/test_agent.py`:
```python
from abl.harness.agent import Agent
from abl.models import TokenUsage


def test_agent_act(mock_llm):
    agent = Agent(role="analyst_a", model_id="test-model",
                  system_prompt="You are an analyst.", client=mock_llm)

    response = agent.act("Analyze these CVEs")

    assert response.text == "Mock response"
    assert len(agent.message_history) == 2  # user + assistant
    assert agent.message_history[0] == {"role": "user", "content": "Analyze these CVEs"}
    assert agent.message_history[1] == {"role": "assistant", "content": "Mock response"}


def test_agent_accumulates_history(mock_llm):
    mock_llm.responses = ["First response", "Second response"]
    agent = Agent(role="lead", model_id="m", system_prompt="sys", client=mock_llm)

    agent.act("Message 1")
    agent.act("Message 2")

    assert len(agent.message_history) == 4
    # Second call should have sent full history
    assert len(mock_llm.calls[1]["messages"]) == 3  # msg1 + resp1 + msg2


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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_agent.py -v
```

- [ ] **Step 3: Implement Agent**

`abl/harness/agent.py`:
```python
from abl.models import AgentResponse, CompletionResult, TokenUsage


class Agent:
    def __init__(self, role: str, model_id: str, system_prompt: str, client):
        self.role = role
        self.model_id = model_id
        self.system_prompt = system_prompt
        self.client = client
        self.message_history: list[dict] = []
        self.token_usage = TokenUsage()

    def act(self, user_message: str) -> AgentResponse:
        self.message_history.append({"role": "user", "content": user_message})

        result: CompletionResult = self.client.complete(
            model_id=self.model_id,
            system_prompt=self.system_prompt,
            messages=list(self.message_history),
        )

        self.message_history.append({"role": "assistant", "content": result.text})
        self.token_usage.add(result)

        return AgentResponse(text=result.text, tokens=result)

    def reset(self) -> None:
        self.message_history.clear()
        self.token_usage = TokenUsage()
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_agent.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/harness/agent.py tests/test_agent.py
git commit -m "feat: Agent with message history, token tracking, and reset"
```

---

## Task 5: Config Loading

**Files:**
- Create: `abl/config.py`
- Create: `tests/test_config.py`
- Create: `config/models.yaml`
- Create: `config/experiments.yaml`
- Create: `config/prompts/roles/lead.txt`
- Create: `config/prompts/roles/analyst.txt`
- Create: `config/prompts/roles/isolated_agent.txt`
- Create: `config/prompts/briefings/shared_briefing.txt`
- Create: `config/prompts/state_templates/state_update.txt`
- Create: `config/prompts/state_templates/self_summary.txt`

- [ ] **Step 1: Write failing tests for config loading**

`tests/test_config.py`:
```python
import os
import tempfile

import yaml
import pytest

from abl.config import load_models, load_experiment, load_task, render_prompt
from abl.models import ModelConfig, ExperimentConfig, TaskConfig


@pytest.fixture
def config_dir(tmp_path):
    """Create a minimal config directory structure."""
    models = {
        "models": {
            "qwen-35b": {
                "model_id": "qwen3.5-35b-a3b",
                "context_length": 32768,
                "default_temperature": 0.7,
            },
        }
    }
    (tmp_path / "models.yaml").write_text(yaml.dump(models))

    experiments = {
        "experiments": {
            "test_exp": {
                "description": "Test experiment",
                "tasks": ["S1"],
                "replications": 3,
                "conditions": {
                    "cond_a": {
                        "team_size": 3,
                        "sharing": "shared_briefing",
                        "model": "qwen-35b",
                    },
                    "diverse_cond": {
                        "team_size": 3,
                        "sharing": "shared_briefing",
                        "models": {
                            "lead": "qwen-35b",
                            "analyst_a": "qwen-35b",
                        },
                    },
                },
            }
        }
    }
    (tmp_path / "experiments.yaml").write_text(yaml.dump(experiments))

    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    task = {
        "id": "S1",
        "name": "CVE Triage",
        "complexity": "simple",
        "description": "Classify CVEs",
        "prompt": "Analyze these CVEs:\n{{ cve_list }}",
        "input_data": {"cve_list": "CVE-2024-0001: buffer overflow"},
        "ground_truth": {"classifications": {"CVE-2024-0001": "critical"}},
        "scoring": {
            "extraction_prompt": "scoring/S1_extraction.txt",
            "metrics": [{"name": "accuracy", "type": "per_item_accuracy", "field": "classifications"}],
            "task_score": "mean(accuracy)",
        },
    }
    (tasks_dir / "S1_cve_triage.yaml").write_text(yaml.dump(task))

    prompts_dir = tmp_path / "prompts"
    (prompts_dir / "roles").mkdir(parents=True)
    (prompts_dir / "briefings").mkdir(parents=True)
    (prompts_dir / "state_templates").mkdir(parents=True)

    (prompts_dir / "roles" / "lead.txt").write_text(
        "You are the Lead analyst. Decompose the task and coordinate the team.\n"
        "Use ASSIGNMENT(analyst_id): to assign work.\n"
        "When done, output FINAL ANSWER followed by your synthesis."
    )
    (prompts_dir / "roles" / "analyst.txt").write_text(
        "You are {{ role }}, a security analyst. Provide thorough, evidence-based analysis."
    )
    (prompts_dir / "roles" / "isolated_agent.txt").write_text(
        "You are a security analyst. Analyze the following and produce findings."
    )
    (prompts_dir / "briefings" / "shared_briefing.txt").write_text(
        "TEAM BRIEFING:\nMission: {{ mission }}\nTeam: {{ team_description }}"
    )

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
    assert exp.conditions["cond_a"].sharing == "shared_briefing"


def test_load_experiment_diverse_models(config_dir):
    exp = load_experiment(config_dir / "experiments.yaml", "test_exp")
    diverse = exp.conditions["diverse_cond"]
    assert diverse.models["lead"] == "qwen-35b"


def test_load_experiment_single_model_expands(config_dir):
    exp = load_experiment(config_dir / "experiments.yaml", "test_exp")
    cond = exp.conditions["cond_a"]
    # Single model should be set but models dict populated at team assembly time
    assert "model" not in cond.models or cond.models.get("_default") == "qwen-35b"


def test_load_task(config_dir):
    task = load_task(config_dir / "tasks" / "S1_cve_triage.yaml")
    assert isinstance(task, TaskConfig)
    assert task.id == "S1"
    assert task.complexity == "simple"
    assert "cve_list" in task.input_data


def test_render_prompt(config_dir):
    template_text = (config_dir / "prompts" / "roles" / "analyst.txt").read_text()
    result = render_prompt(template_text, role="Analyst A")
    assert "Analyst A" in result


def test_render_prompt_briefing(config_dir):
    template_text = (config_dir / "prompts" / "briefings" / "shared_briefing.txt").read_text()
    result = render_prompt(template_text, mission="Analyze CVEs", team_description="3 agents")
    assert "Analyze CVEs" in result
    assert "3 agents" in result
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_config.py -v
```

- [ ] **Step 3: Implement config loading**

`abl/config.py`:
```python
from pathlib import Path
from typing import Any

import yaml
from jinja2 import Template

from abl.models import (
    ModelConfig, ExperimentConfig, ConditionConfig, TaskConfig,
)


def load_models(path: Path) -> dict[str, ModelConfig]:
    data = yaml.safe_load(path.read_text())
    models = {}
    for name, cfg in data["models"].items():
        models[name] = ModelConfig(
            name=name,
            model_id=cfg["model_id"],
            context_length=cfg["context_length"],
            default_temperature=cfg["default_temperature"],
        )
    return models


def load_experiment(path: Path, experiment_name: str) -> ExperimentConfig:
    data = yaml.safe_load(path.read_text())
    exp = data["experiments"][experiment_name]

    conditions = {}
    for cond_name, cond_cfg in exp["conditions"].items():
        if "models" in cond_cfg:
            models = cond_cfg["models"]
        elif "model" in cond_cfg:
            models = {"_default": cond_cfg["model"]}
        else:
            models = {}

        conditions[cond_name] = ConditionConfig(
            name=cond_name,
            team_size=cond_cfg["team_size"],
            sharing=cond_cfg["sharing"],
            models=models,
        )

    return ExperimentConfig(
        name=experiment_name,
        description=exp["description"],
        tasks=exp["tasks"],
        replications=exp["replications"],
        conditions=conditions,
    )


def load_task(path: Path) -> TaskConfig:
    data = yaml.safe_load(path.read_text())
    return TaskConfig(
        id=data["id"],
        name=data["name"],
        complexity=data["complexity"],
        description=data["description"],
        prompt=data["prompt"],
        input_data=data.get("input_data", {}),
        ground_truth=data.get("ground_truth", {}),
        scoring=data.get("scoring", {}),
    )


def load_all_tasks(tasks_dir: Path, task_ids: list[str]) -> dict[str, TaskConfig]:
    tasks = {}
    for yaml_file in sorted(tasks_dir.glob("*.yaml")):
        task = load_task(yaml_file)
        if task.id in task_ids:
            tasks[task.id] = task
    return tasks


def render_prompt(template_text: str, **kwargs) -> str:
    template = Template(template_text)
    return template.render(**kwargs)


def load_prompt(prompts_dir: Path, relative_path: str) -> str:
    return (prompts_dir / relative_path).read_text()
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_config.py -v
```

Expected: All pass.

- [ ] **Step 5: Create the actual config files**

`config/models.yaml`:
```yaml
models:
  qwen-35b:
    model_id: "qwen3.5-35b-a3b"
    context_length: 32768
    default_temperature: 0.7
  mistral-24b:
    model_id: "mistral-small-3.2-24b-instruct"
    context_length: 32768
    default_temperature: 0.7
  scorer:
    model_id: "llama-3.3-70b-instruct"
    context_length: 16384
    default_temperature: 0.0
```

`config/experiments.yaml`:
```yaml
experiments:
  process_loss:
    description: "Team size effect on performance"
    tasks: [S1, S2, S3, S4, C1, C2, C3, C4]
    replications: 30
    conditions:
      team_2: { team_size: 2, model: qwen-35b, sharing: shared_briefing }
      team_3: { team_size: 3, model: qwen-35b, sharing: shared_briefing }
      team_4: { team_size: 4, model: qwen-35b, sharing: shared_briefing }
      team_5: { team_size: 5, model: qwen-35b, sharing: shared_briefing }

  shared_mental_model:
    description: "Effect of shared understanding on performance"
    tasks: [S1, S2, S3, S4, C1, C2, C3, C4]
    replications: 30
    conditions:
      isolated:        { team_size: 3, model: qwen-35b, sharing: isolated }
      shared_briefing: { team_size: 3, model: qwen-35b, sharing: shared_briefing }
      shared_state:    { team_size: 3, model: qwen-35b, sharing: shared_state }

  diversity:
    description: "Homogeneous vs heterogeneous teams"
    tasks: [S1, S2, S3, S4, C1, C2, C3, C4]
    replications: 30
    conditions:
      homogeneous:
        team_size: 3
        sharing: shared_briefing
        models: { lead: qwen-35b, analyst_a: qwen-35b, analyst_b: qwen-35b }
      diverse:
        team_size: 3
        sharing: shared_briefing
        models: { lead: qwen-35b, analyst_a: mistral-24b, analyst_b: qwen-35b }
```

`config/prompts/roles/lead.txt`:
```
You are the Lead security analyst coordinating a team assessment.

Your responsibilities:
1. Decompose the task into specific subtasks for your analysts
2. Assign work using ASSIGNMENT(analyst_id): followed by the subtask description
3. Integrate findings from all analysts into a coherent synthesis
4. Request follow-up analysis when needed

When assigning work, use this exact format (one per analyst):
ASSIGNMENT(analyst_a): [specific subtask]
ASSIGNMENT(analyst_b): [specific subtask]

When you have integrated all findings and are confident in your analysis, begin your final response with:
FINAL ANSWER

Then provide your complete, synthesized analysis.
```

`config/prompts/roles/analyst.txt`:
```
You are {{ role }}, a security analyst on a team assessment.

Your responsibilities:
1. Perform thorough, detailed technical analysis on your assigned subtask
2. Provide evidence-based findings with specific references to the input data
3. Rate confidence in each finding (high/medium/low)
4. Note any areas that need further investigation

Be thorough and specific. Cite exact details from the input data to support your findings.
```

`config/prompts/roles/isolated_agent.txt`:
```
You are a security analyst. Analyze the following and produce findings.
```

`config/prompts/briefings/shared_briefing.txt`:
```
TEAM BRIEFING:
Mission: {{ mission }}
Team composition:
{{ team_description }}
Workflow: Lead assigns subtasks → Analysts analyze independently → Lead integrates findings. Max {{ max_rounds }} rounds.
Success criteria: {{ success_criteria }}
```

`config/prompts/state_templates/state_update.txt`:
```
STATE UPDATE — ROUND {{ round_num }}:
Lead's current assessment: {{ lead_assessment }}
{% for analyst_id, status in analyst_statuses.items() %}
{{ analyst_id }} status: {{ status }}
{% endfor %}
Remaining priorities: {{ remaining_priorities }}
Disagreements: {{ disagreements }}
```

`config/prompts/state_templates/self_summary.txt`:
```
Provide a brief structured summary of your current state:
1. What you examined (1 sentence)
2. Key findings so far (bullet points)
3. Your confidence level (high/medium/low)
4. What you plan to examine next (1 sentence)
5. Any disagreements with other findings you've seen (if applicable)

Be concise — this summary will be shared with the team.
```

- [ ] **Step 6: Commit**

```bash
git add abl/config.py tests/test_config.py config/
git commit -m "feat: config loading for models, experiments, tasks, and prompt templates"
```

---

## Task 6: Team Assembly

**Files:**
- Create: `abl/harness/team.py`
- Create: `tests/test_team.py`

- [ ] **Step 1: Write failing tests**

`tests/test_team.py`:
```python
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
    # All agents should have the same generic prompt
    assert team.lead.system_prompt == "You are a security analyst."
    assert team.analysts["analyst_a"].system_prompt == "You are a security analyst."


def test_shared_briefing_in_prompts(mock_llm, models_registry, prompts):
    condition = ConditionConfig("team_3", team_size=3, sharing="shared_briefing",
                                models={"_default": "qwen-35b"})
    team = Team.from_config(condition, models_registry, prompts, mock_llm,
                            mission="Analyze CVEs", success_criteria="Find all")
    assert "Analyze CVEs" in team.lead.system_prompt
    assert "Analyze CVEs" in team.analysts["analyst_a"].system_prompt
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_team.py -v
```

- [ ] **Step 3: Implement Team**

`abl/harness/team.py`:
```python
from abl.config import render_prompt
from abl.harness.agent import Agent
from abl.models import ConditionConfig, ModelConfig, TeamConfig

ANALYST_NAMES = ["analyst_a", "analyst_b", "analyst_c", "analyst_d"]


class Team:
    def __init__(self, lead: Agent, analysts: dict[str, Agent], config: TeamConfig):
        self.lead = lead
        self.analysts = analysts
        self.config = config

    @classmethod
    def from_config(
        cls,
        condition: ConditionConfig,
        models_registry: dict[str, ModelConfig],
        prompts: dict[str, str],
        client,
        mission: str = "",
        success_criteria: str = "",
    ) -> "Team":
        num_analysts = condition.team_size - 1
        analyst_names = ANALYST_NAMES[:num_analysts]

        team_config = TeamConfig(sharing_level=condition.sharing)

        def resolve_model(role: str) -> str:
            if "_default" in condition.models:
                model_name = condition.models["_default"]
            else:
                model_name = condition.models.get(role, list(condition.models.values())[0])
            return models_registry[model_name].model_id

        def build_team_description() -> str:
            lines = ["  - Lead: Decomposes task, assigns work, integrates findings."]
            for name in analyst_names:
                label = name.replace("_", " ").title()
                lines.append(f"  - {label}: Deep technical analysis. Independent perspective.")
            return "\n".join(lines)

        if condition.sharing == "isolated":
            system_prompt = prompts["isolated_agent"]
            lead = Agent(role="lead", model_id=resolve_model("lead"),
                         system_prompt=system_prompt, client=client)
            analysts = {
                name: Agent(role=name, model_id=resolve_model(name),
                            system_prompt=system_prompt, client=client)
                for name in analyst_names
            }
        else:
            briefing = render_prompt(
                prompts["shared_briefing"],
                mission=mission,
                team_description=build_team_description(),
                max_rounds=team_config.max_rounds,
                success_criteria=success_criteria,
            )

            lead_prompt = prompts["lead"] + "\n\n" + briefing
            lead = Agent(role="lead", model_id=resolve_model("lead"),
                         system_prompt=lead_prompt, client=client)

            analysts = {}
            for name in analyst_names:
                label = name.replace("_", " ").title()
                analyst_prompt = render_prompt(prompts["analyst"], role=label)
                analyst_prompt += "\n\n" + briefing
                analysts[name] = Agent(
                    role=name, model_id=resolve_model(name),
                    system_prompt=analyst_prompt, client=client,
                )

        return cls(lead=lead, analysts=analysts, config=team_config)

    def reset_all(self) -> None:
        self.lead.reset()
        for analyst in self.analysts.values():
            analyst.reset()

    def all_agents(self) -> dict[str, Agent]:
        agents = {"lead": self.lead}
        agents.update(self.analysts)
        return agents
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_team.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/harness/team.py tests/test_team.py
git commit -m "feat: team assembly with sharing levels and diverse model support"
```

---

## Task 7: Metrics Collector

**Files:**
- Create: `abl/metrics/collector.py`
- Create: `tests/test_collector.py`

- [ ] **Step 1: Write failing tests**

`tests/test_collector.py`:
```python
from abl.metrics.collector import MetricsCollector
from abl.models import Message


def test_collector_record_message():
    collector = MetricsCollector()
    collector.record_message(
        round=1, from_role="lead", to_role="analyst_a",
        message_type="assignment", content="Do analysis", tokens=100,
    )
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_collector.py -v
```

- [ ] **Step 3: Implement MetricsCollector**

`abl/metrics/collector.py`:
```python
from collections import defaultdict

from abl.models import Message


class MetricsCollector:
    def __init__(self):
        self.messages: list[Message] = []
        self.tokens_by_round: list[int] = []
        self.tokens_by_agent: dict[str, int] = defaultdict(int)
        self.per_round_syntheses: list[str] = []

    def record_message(self, round: int, from_role: str, to_role: str,
                       message_type: str, content: str, tokens: int) -> None:
        self.messages.append(Message(
            round=round, from_role=from_role, to_role=to_role,
            message_type=message_type, content=content, tokens=tokens,
        ))

    def add_round_tokens(self, round_num: int, tokens: int) -> None:
        # Extend list if needed (rounds may not arrive in order)
        while len(self.tokens_by_round) < round_num:
            self.tokens_by_round.append(0)
        self.tokens_by_round[round_num - 1] += tokens

    def add_agent_tokens(self, role: str, tokens: int) -> None:
        self.tokens_by_agent[role] += tokens

    def record_synthesis(self, round_num: int, synthesis: str) -> None:
        self.per_round_syntheses.append(synthesis)

    @property
    def total_tokens(self) -> int:
        return sum(self.tokens_by_agent.values())

    @property
    def num_messages(self) -> int:
        return len(self.messages)
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_collector.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/metrics/collector.py tests/test_collector.py
git commit -m "feat: metrics collector for per-run token and message tracking"
```

---

## Task 8: Orchestrator

**Files:**
- Create: `abl/harness/orchestrator.py`
- Create: `tests/test_orchestrator.py`

- [ ] **Step 1: Write failing tests**

`tests/test_orchestrator.py`:
```python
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
        # Fallback: all analysts get the full text
        assert result["analyst_a"] == text
        assert result["analyst_b"] == text


class TestRunTask:
    def test_basic_run_completes(self):
        responses = [
            # Round 0: Lead decomposition
            "ASSIGNMENT(analyst_a): Analyze first 5\nASSIGNMENT(analyst_b): Analyze last 5",
            # Round 1: analyst_a finding
            "Finding: CVE-1 is critical",
            # Round 1: analyst_b finding
            "Finding: CVE-6 is low",
            # Round 1: Lead synthesis with FINAL ANSWER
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
            # Round 0: Lead decomposition
            "ASSIGNMENT(analyst_a): Check CVEs\nASSIGNMENT(analyst_b): Check configs",
            # Round 1: analysts
            "Found CVE issues", "Found config issues",
            # Round 1: Lead wants more
            "Need more detail on CVE-3.\nASSIGNMENT(analyst_a): Deep dive CVE-3\nASSIGNMENT(analyst_b): Verify configs",
            # Round 2: analysts
            "CVE-3 is exploitable", "Configs verified",
            # Round 2: Lead final
            "FINAL ANSWER\nComplete analysis here",
        ]
        team = _make_team(responses)
        task = _make_task()
        collector = MetricsCollector()

        result = run_task(team, task, collector)
        assert result.num_rounds == 2

    def test_stops_at_max_rounds(self):
        # Never says FINAL ANSWER, should stop at max_rounds=3
        responses = ["ASSIGNMENT(analyst_a): X\nASSIGNMENT(analyst_b): Y"] + \
                    ["some finding"] * 20  # enough for all rounds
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
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_orchestrator.py -v
```

- [ ] **Step 3: Implement orchestrator**

`abl/harness/orchestrator.py`:
```python
import logging
import re

from abl.harness.agent import Agent
from abl.harness.team import Team
from abl.metrics.collector import MetricsCollector
from abl.models import TaskConfig

logger = logging.getLogger(__name__)

ASSIGNMENT_PATTERN = re.compile(r"ASSIGNMENT\((\w+)\):\s*(.*?)(?=ASSIGNMENT\(\w+\):|$)", re.DOTALL)


def parse_assignments(text: str, analyst_ids: list[str]) -> dict[str, str]:
    matches = ASSIGNMENT_PATTERN.findall(text)
    if matches:
        assignments = {}
        for analyst_id, content in matches:
            content = content.strip()
            if analyst_id in analyst_ids and content:
                assignments[analyst_id] = content
        if assignments:
            return assignments

    # Fallback: send full text to all analysts
    logger.warning("No ASSIGNMENT markers found, falling back to broadcast")
    return {aid: text for aid in analyst_ids}


def run_task(team: Team, task: TaskConfig, collector: MetricsCollector,
             state_manager=None) -> "RunResult":
    from abl.models import RunResult
    from abl.config import render_prompt

    analyst_ids = list(team.analysts.keys())
    max_rounds = team.config.max_rounds

    # Render task prompt with input data (Jinja2 template variables)
    rendered_prompt = render_prompt(task.prompt, **task.input_data)

    # Round 0: Lead receives task and decomposes
    lead_response = team.lead.act(rendered_prompt)
    collector.record_message(
        round=0, from_role="lead", to_role="ALL",
        message_type="assignment", content=lead_response.text,
        tokens=lead_response.tokens.total_tokens,
    )
    collector.add_agent_tokens("lead", lead_response.tokens.total_tokens)

    assignments = parse_assignments(lead_response.text, analyst_ids)
    final_output = lead_response.text
    num_rounds = 0

    for round_num in range(1, max_rounds + 1):
        round_tokens = 0

        # Fan out: analysts work on assignments
        findings = {}
        for analyst_id in analyst_ids:
            assignment = assignments.get(analyst_id, assignments.get(analyst_ids[0], ""))
            response = team.analysts[analyst_id].act(assignment)
            findings[analyst_id] = response.text

            collector.record_message(
                round=round_num, from_role=analyst_id, to_role="lead",
                message_type="finding", content=response.text,
                tokens=response.tokens.total_tokens,
            )
            collector.add_agent_tokens(analyst_id, response.tokens.total_tokens)
            round_tokens += response.tokens.total_tokens

        # Fan in: Lead receives findings and synthesizes
        findings_text = "\n\n".join(
            f"FINDINGS FROM {aid.upper()}:\n{text}"
            for aid, text in findings.items()
        )
        synthesis_response = team.lead.act(findings_text)
        final_output = synthesis_response.text

        collector.record_message(
            round=round_num, from_role="lead", to_role="ALL",
            message_type="synthesis", content=final_output,
            tokens=synthesis_response.tokens.total_tokens,
        )
        collector.add_agent_tokens("lead", synthesis_response.tokens.total_tokens)
        collector.record_synthesis(round_num, final_output)
        round_tokens += synthesis_response.tokens.total_tokens
        collector.add_round_tokens(round_num, round_tokens)

        num_rounds = round_num

        # Check convergence
        if "FINAL ANSWER" in final_output:
            break

        # Parse next round assignments from synthesis
        assignments = parse_assignments(final_output, analyst_ids)

    return RunResult(
        experiment="",  # filled by caller
        condition="",
        task_id=task.id,
        task_complexity=task.complexity,
        replication=0,
        random_seed=0,
        models_used={},
        num_rounds=num_rounds,
        num_messages=collector.num_messages,
        total_tokens=collector.total_tokens,
        tokens_by_agent=dict(collector.tokens_by_agent),
        tokens_by_round=list(collector.tokens_by_round),
        wall_clock_seconds=0.0,
        final_output=final_output,
        messages=list(collector.messages),
        per_round_syntheses=list(collector.per_round_syntheses),
        timestamp="",
    )
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_orchestrator.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/harness/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: orchestrator with assignment parsing, round management, convergence"
```

---

## Task 9: State Manager (Experiment 2 Condition C)

**Files:**
- Create: `abl/harness/state_manager.py`
- Create: `tests/test_state_manager.py`

- [ ] **Step 1: Write failing tests**

`tests/test_state_manager.py`:
```python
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
    assert "mismatch" in result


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
        round_num=1,
        lead=lead,
        analysts=analysts,
        lead_synthesis="Current synthesis text with priorities and analysis",
    )

    assert "ROUND 1" in result
    assert tokens > 0
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_state_manager.py -v
```

- [ ] **Step 3: Implement StateManager**

`abl/harness/state_manager.py`:
```python
from jinja2 import Template

from abl.harness.agent import Agent


class StateManager:
    def __init__(self, self_summary_prompt: str, state_template: str):
        self.self_summary_prompt = self_summary_prompt
        self.state_template = Template(state_template)

    def get_self_summary(self, agent: Agent) -> str:
        response = agent.act(self.self_summary_prompt)
        return response.text

    def compile_state_update(self, round_num: int, lead_assessment: str,
                             analyst_statuses: dict[str, str],
                             remaining_priorities: str,
                             disagreements: str) -> str:
        return self.state_template.render(
            round_num=round_num,
            lead_assessment=lead_assessment,
            analyst_statuses=analyst_statuses,
            remaining_priorities=remaining_priorities,
            disagreements=disagreements,
        )

    def generate_state_update(
        self,
        round_num: int,
        lead: Agent,
        analysts: dict[str, Agent],
        lead_synthesis: str,
    ) -> tuple[str, int]:
        total_tokens = 0

        # Get self-summaries from each analyst
        analyst_statuses = {}
        for analyst_id, analyst in analysts.items():
            response = analyst.act(self.self_summary_prompt)
            analyst_statuses[analyst_id] = response.text
            total_tokens += response.tokens.total_tokens

        # Get lead's current assessment
        lead_response = lead.act(
            "Briefly summarize: your current assessment (1-2 sentences), "
            "remaining priorities, and any disagreements between analysts."
        )
        total_tokens += lead_response.tokens.total_tokens

        # Parse lead response — use the whole thing as assessment for simplicity
        lead_text = lead_response.text
        lead_assessment = lead_text
        remaining_priorities = "See lead assessment above"
        disagreements = "None identified" if "disagree" not in lead_text.lower() else "See lead assessment"

        state_update = self.compile_state_update(
            round_num=round_num,
            lead_assessment=lead_assessment,
            analyst_statuses=analyst_statuses,
            remaining_priorities=remaining_priorities,
            disagreements=disagreements,
        )

        return state_update, total_tokens
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_state_manager.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/harness/state_manager.py tests/test_state_manager.py
git commit -m "feat: state manager for shared state generation (Exp 2 Condition C)"
```

---

## Task 10: Orchestrator State Integration

**Files:**
- Modify: `abl/harness/orchestrator.py`
- Modify: `tests/test_orchestrator.py`

- [ ] **Step 1: Add state manager test to orchestrator tests**

Append to `tests/test_orchestrator.py`:
```python
class TestRunTaskWithState:
    def test_shared_state_generates_updates(self):
        responses = [
            # Round 0: Lead decomposition
            "ASSIGNMENT(analyst_a): Check A\nASSIGNMENT(analyst_b): Check B",
            # Round 1: analyst findings
            "Found issue A", "Found issue B",
            # Round 1: Lead synthesis (no FINAL ANSWER yet)
            "Integrating findings. Need more analysis.\n"
            "ASSIGNMENT(analyst_a): Deep dive A\nASSIGNMENT(analyst_b): Deep dive B",
            # State summary calls: analyst_a, analyst_b, lead
            "Summary: checked A, high confidence", "Summary: checked B, medium confidence",
            "Assessment: progressing, priorities remain",
            # Round 2: analyst findings
            "Deep dive A complete", "Deep dive B complete",
            # Round 2: Lead final
            "FINAL ANSWER\nAll done",
        ]
        team = _make_team(responses)
        team.config = TeamConfig(sharing_level="shared_state", max_rounds=5)

        from abl.harness.state_manager import StateManager
        state_manager = StateManager(
            self_summary_prompt="Summarize your state.",
            state_template="STATE: round={{ round_num }}",
        )

        task = _make_task()
        collector = MetricsCollector()

        result = run_task(team, task, collector, state_manager=state_manager)
        assert result.num_rounds == 2

        # Check that state_update messages were recorded
        state_msgs = [m for m in collector.messages if m.message_type == "state_update"]
        assert len(state_msgs) >= 1
```

- [ ] **Step 2: Run test to verify it fails**

```bash
pytest tests/test_orchestrator.py::TestRunTaskWithState -v
```

- [ ] **Step 3: Update orchestrator to accept state_manager**

Update `run_task` in `abl/harness/orchestrator.py` — add `state_manager` parameter:

```python
def run_task(team: Team, task: TaskConfig, collector: MetricsCollector,
             state_manager=None) -> "RunResult":
```

After the synthesis and before the convergence check, add state update logic:

```python
        # Generate and broadcast state updates for shared_state condition
        if team.config.sharing_level == "shared_state" and state_manager and "FINAL ANSWER" not in final_output:
            state_update, state_tokens = state_manager.generate_state_update(
                round_num=round_num,
                lead=team.lead,
                analysts=team.analysts,
                lead_synthesis=final_output,
            )
            collector.record_message(
                round=round_num, from_role="system", to_role="ALL",
                message_type="state_update", content=state_update,
                tokens=state_tokens,
            )
            collector.add_agent_tokens("state_overhead", state_tokens)
            round_tokens += state_tokens

            # CRITICAL: Inject state update into each agent's message history
            # so they see it in their next round's context
            state_injection = f"\n[STATE UPDATE]\n{state_update}\n[/STATE UPDATE]"
            for agent in [team.lead] + list(team.analysts.values()):
                agent.message_history.append(
                    {"role": "user", "content": state_injection}
                )
                agent.message_history.append(
                    {"role": "assistant", "content": "Acknowledged. I will incorporate this state update into my analysis."}
                )
```

- [ ] **Step 4: Run all orchestrator tests**

```bash
pytest tests/test_orchestrator.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/harness/orchestrator.py tests/test_orchestrator.py
git commit -m "feat: integrate state manager into orchestrator for Exp 2C"
```

---

## Task 11: Experiment Runner

**Files:**
- Create: `abl/runner.py`
- Create: `tests/test_runner.py`

- [ ] **Step 1: Write failing tests**

`tests/test_runner.py`:
```python
import os
import tempfile
from pathlib import Path
from unittest.mock import patch, MagicMock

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
    """Create minimal config directory for runner tests."""
    # models.yaml
    models = {"models": {
        "test-model": {"model_id": "test", "context_length": 4096, "default_temperature": 0.7},
    }}
    (tmp_path / "models.yaml").write_text(yaml.dump(models))

    # experiments.yaml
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

    # task
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    task = {
        "id": "S1", "name": "Test Task", "complexity": "simple",
        "description": "test", "prompt": "Analyze this",
        "input_data": {}, "ground_truth": {}, "scoring": {},
    }
    (tasks_dir / "S1_cve_triage.yaml").write_text(yaml.dump(task))

    # prompts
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
    ] * 10  # enough for multiple runs

    client = MockLLMClient(responses)
    runner = ExperimentRunner(
        config_dir=runner_config,
        db_path=tmp_db_path,
        client=client,
    )
    runner.run("test_exp", pilot=False)

    from abl.metrics.store import ResultStore
    store = ResultStore(tmp_db_path)
    runs = store.get_runs("test_exp")
    assert len(runs) == 2  # 1 condition × 1 task × 2 reps


def test_runner_pilot_mode(runner_config, tmp_db_path):
    responses = ["ASSIGNMENT(analyst_a): go", "found it", "FINAL ANSWER\nDone"] * 10
    client = MockLLMClient(responses)
    runner = ExperimentRunner(config_dir=runner_config, db_path=tmp_db_path, client=client)
    runner.run("test_exp", pilot=True)

    from abl.metrics.store import ResultStore
    store = ResultStore(tmp_db_path)
    runs = store.get_runs("test_exp")
    # Pilot: min(3, replications) = 2 reps
    assert len(runs) == 2


def test_runner_skips_completed_runs(runner_config, tmp_db_path):
    responses = ["ASSIGNMENT(analyst_a): go", "found it", "FINAL ANSWER\nDone"] * 10
    client = MockLLMClient(responses)
    runner = ExperimentRunner(config_dir=runner_config, db_path=tmp_db_path, client=client)

    runner.run("test_exp")
    calls_first = client._call_count

    # Reset call count and run again — should skip all
    client._call_count = 0
    runner.run("test_exp")
    assert client._call_count == 0  # no new LLM calls
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_runner.py -v
```

- [ ] **Step 3: Implement ExperimentRunner**

`abl/runner.py`:
```python
import hashlib
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from abl.config import (
    load_models, load_experiment, load_all_tasks,
    load_prompt, render_prompt,
)
from abl.harness.orchestrator import run_task
from abl.harness.state_manager import StateManager
from abl.harness.team import Team
from abl.metrics.collector import MetricsCollector
from abl.metrics.store import ResultStore
from abl.models import ExperimentConfig, RunResult

logger = logging.getLogger(__name__)


def generate_seed(experiment: str, condition: str, task_id: str, replication: int) -> int:
    key = f"{experiment}{condition}{task_id}{replication}"
    return int(hashlib.sha256(key.encode()).hexdigest(), 16) % (2**32)


class ExperimentRunner:
    def __init__(self, config_dir: Path | str, db_path: Path | str, client):
        self.config_dir = Path(config_dir)
        self.store = ResultStore(str(db_path))
        self.store.initialize()
        self.client = client

    def run(self, experiment_name: str, pilot: bool = False,
            condition_filter: str | None = None,
            task_filter: str | None = None) -> None:
        models_registry = load_models(self.config_dir / "models.yaml")
        experiment = load_experiment(self.config_dir / "experiments.yaml", experiment_name)
        tasks = load_all_tasks(self.config_dir / "tasks", experiment.tasks)

        prompts = self._load_prompts()

        reps = min(3, experiment.replications) if pilot else experiment.replications

        if pilot:
            # Pick 1 simple + 1 complex task
            simple = [t for t in tasks.values() if t.complexity == "simple"]
            complex_ = [t for t in tasks.values() if t.complexity == "complex"]
            pilot_tasks = {}
            if simple:
                pilot_tasks[simple[0].id] = simple[0]
            if complex_:
                pilot_tasks[complex_[0].id] = complex_[0]
            if not pilot_tasks:
                pilot_tasks = dict(list(tasks.items())[:2])
            task_list = pilot_tasks
        else:
            task_list = tasks

        conditions = experiment.conditions
        if condition_filter:
            conditions = {k: v for k, v in conditions.items() if k == condition_filter}
        if task_filter:
            task_list = {k: v for k, v in task_list.items() if k == task_filter}

        total_runs = len(conditions) * len(task_list) * reps
        completed = 0
        start_time = time.time()

        for cond_name, condition in conditions.items():
            for task_id, task in task_list.items():
                for rep in range(1, reps + 1):
                    if self.store.is_run_complete(experiment_name, cond_name, task_id, rep):
                        completed += 1
                        logger.info(f"Skipping completed: {cond_name}/{task_id}/rep{rep}")
                        continue

                    seed = generate_seed(experiment_name, cond_name, task_id, rep)
                    logger.info(
                        f"[{completed + 1}/{total_runs}] "
                        f"{cond_name}/{task_id}/rep{rep} (seed={seed})"
                    )

                    # Build state manager if needed
                    state_manager = None
                    if condition.sharing == "shared_state":
                        state_manager = StateManager(
                            self_summary_prompt=load_prompt(
                                self.config_dir / "prompts",
                                "state_templates/self_summary.txt",
                            ),
                            state_template=load_prompt(
                                self.config_dir / "prompts",
                                "state_templates/state_update.txt",
                            ),
                        )

                    team = Team.from_config(
                        condition, models_registry, prompts, self.client,
                        mission=task.description,
                        success_criteria=f"Complete analysis of {task.name}",
                    )

                    collector = MetricsCollector()
                    run_start = time.time()

                    result = run_task(team, task, collector, state_manager=state_manager)

                    wall_clock = time.time() - run_start

                    # Fill in metadata
                    result.experiment = experiment_name
                    result.condition = cond_name
                    result.replication = rep
                    result.random_seed = seed
                    result.models_used = {
                        role: agent.model_id
                        for role, agent in team.all_agents().items()
                    }
                    result.wall_clock_seconds = wall_clock
                    result.timestamp = datetime.now(timezone.utc).isoformat()

                    self.store.save_run(result)
                    completed += 1

                    elapsed = time.time() - start_time
                    if completed > 0:
                        avg = elapsed / completed
                        remaining = avg * (total_runs - completed)
                        logger.info(
                            f"  Completed in {wall_clock:.1f}s | "
                            f"Tokens: {result.total_tokens} | "
                            f"Rounds: {result.num_rounds} | "
                            f"ETA: {remaining / 60:.0f}min"
                        )

    def _load_prompts(self) -> dict[str, str]:
        prompts_dir = self.config_dir / "prompts"
        return {
            "lead": load_prompt(prompts_dir, "roles/lead.txt"),
            "analyst": load_prompt(prompts_dir, "roles/analyst.txt"),
            "isolated_agent": load_prompt(prompts_dir, "roles/isolated_agent.txt"),
            "shared_briefing": load_prompt(prompts_dir, "briefings/shared_briefing.txt"),
        }
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_runner.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/runner.py tests/test_runner.py
git commit -m "feat: experiment runner with resumability, pilot mode, and progress tracking"
```

---

## Task 12: Mechanical Scoring Functions

**Files:**
- Create: `abl/harness/scorer.py`
- Create: `tests/test_scorer.py`

- [ ] **Step 1: Write failing tests for all 5 scoring types**

`tests/test_scorer.py`:
```python
import pytest
from abl.harness.scorer import (
    score_per_item_accuracy,
    score_jaccard,
    score_precision_recall,
    score_spearman_rank,
    score_rubric,
    compute_task_score,
)


class TestPerItemAccuracy:
    def test_perfect(self):
        extracted = {"CVE-1": "critical", "CVE-2": "high"}
        truth = {"CVE-1": "critical", "CVE-2": "high"}
        assert score_per_item_accuracy(extracted, truth) == 1.0

    def test_partial(self):
        extracted = {"CVE-1": "critical", "CVE-2": "medium"}
        truth = {"CVE-1": "critical", "CVE-2": "high"}
        assert score_per_item_accuracy(extracted, truth) == 0.5

    def test_missing_keys(self):
        extracted = {"CVE-1": "critical"}
        truth = {"CVE-1": "critical", "CVE-2": "high"}
        assert score_per_item_accuracy(extracted, truth) == 0.5

    def test_empty(self):
        assert score_per_item_accuracy({}, {"CVE-1": "critical"}) == 0.0


class TestJaccard:
    def test_perfect(self):
        assert score_jaccard(["A", "B", "C"], ["A", "B", "C"]) == 1.0

    def test_partial(self):
        assert score_jaccard(["A", "B"], ["A", "C"]) == pytest.approx(1/3)

    def test_no_overlap(self):
        assert score_jaccard(["A"], ["B"]) == 0.0

    def test_empty_extracted(self):
        assert score_jaccard([], ["A", "B"]) == 0.0


class TestPrecisionRecall:
    def test_perfect(self):
        p, r = score_precision_recall(["A", "B", "C"], ["A", "B", "C"])
        assert p == 1.0
        assert r == 1.0

    def test_partial_precision(self):
        p, r = score_precision_recall(["A", "B", "X"], ["A", "B"])
        assert p == pytest.approx(2/3)
        assert r == 1.0

    def test_partial_recall(self):
        p, r = score_precision_recall(["A"], ["A", "B"])
        assert p == 1.0
        assert r == 0.5

    def test_empty(self):
        p, r = score_precision_recall([], ["A"])
        assert p == 0.0
        assert r == 0.0


class TestSpearmanRank:
    def test_perfect(self):
        assert score_spearman_rank(["A", "B", "C"], ["A", "B", "C"]) == 1.0

    def test_reversed(self):
        result = score_spearman_rank(["C", "B", "A"], ["A", "B", "C"])
        assert result == pytest.approx(-1.0)

    def test_partial_overlap(self):
        result = score_spearman_rank(["A", "B"], ["A", "B", "C"])
        # Only items present in both are compared
        assert result == pytest.approx(1.0)


class TestRubric:
    def test_perfect(self):
        extracted = {"chain_1": 2, "chain_2": 2}
        truth = {"chain_1": 2, "chain_2": 2}
        assert score_rubric(extracted, truth) == 1.0

    def test_partial(self):
        extracted = {"chain_1": 1, "chain_2": 0}
        truth = {"chain_1": 2, "chain_2": 2}
        assert score_rubric(extracted, truth) == pytest.approx(0.25)

    def test_missing(self):
        extracted = {"chain_1": 2}
        truth = {"chain_1": 2, "chain_2": 2}
        assert score_rubric(extracted, truth) == 0.5


class TestComputeTaskScore:
    def test_mean(self):
        sub_scores = {"accuracy": 0.8, "jaccard": 0.6}
        assert compute_task_score("mean(accuracy, jaccard)", sub_scores) == pytest.approx(0.7)

    def test_single(self):
        sub_scores = {"f1": 0.9}
        assert compute_task_score("mean(f1)", sub_scores) == pytest.approx(0.9)

    def test_weighted_mean(self):
        sub_scores = {"precision": 0.8, "recall": 0.6}
        score = compute_task_score("mean(precision, recall)", sub_scores)
        assert score == pytest.approx(0.7)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_scorer.py -v
```

- [ ] **Step 3: Implement mechanical scoring functions**

`abl/harness/scorer.py`:
```python
import re
from typing import Any

from scipy.stats import spearmanr


def score_per_item_accuracy(extracted: dict[str, str], truth: dict[str, str]) -> float:
    if not truth:
        return 1.0 if not extracted else 0.0
    correct = sum(1 for k in truth if extracted.get(k) == truth[k])
    return correct / len(truth)


def score_jaccard(extracted: list, truth: list) -> float:
    ext_set = set(extracted)
    truth_set = set(truth)
    union = ext_set | truth_set
    if not union:
        return 1.0
    return len(ext_set & truth_set) / len(union)


def score_precision_recall(extracted: list, truth: list) -> tuple[float, float]:
    ext_set = set(extracted)
    truth_set = set(truth)
    if not ext_set:
        return 0.0, 0.0
    tp = len(ext_set & truth_set)
    precision = tp / len(ext_set) if ext_set else 0.0
    recall = tp / len(truth_set) if truth_set else 0.0
    return precision, recall


def score_spearman_rank(extracted: list, truth: list) -> float:
    # Build rank mapping from truth
    truth_rank = {item: i for i, item in enumerate(truth)}
    # Only compare items present in both
    common = [item for item in extracted if item in truth_rank]
    if len(common) < 2:
        return 1.0 if common else 0.0
    extracted_ranks = list(range(len(common)))
    truth_ranks = [truth_rank[item] for item in common]
    corr, _ = spearmanr(extracted_ranks, truth_ranks)
    return float(corr)


def score_rubric(extracted: dict[str, int], truth: dict[str, int]) -> float:
    if not truth:
        return 1.0
    total_possible = sum(truth.values())
    if total_possible == 0:
        return 1.0
    total_earned = sum(min(extracted.get(k, 0), v) for k, v in truth.items())
    return total_earned / total_possible


def compute_task_score(formula: str, sub_scores: dict[str, float]) -> float:
    match = re.match(r"mean\((.+)\)", formula)
    if match:
        keys = [k.strip() for k in match.group(1).split(",")]
        values = [sub_scores[k] for k in keys]
        return sum(values) / len(values)
    raise ValueError(f"Unknown score formula: {formula}")
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_scorer.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/harness/scorer.py tests/test_scorer.py
git commit -m "feat: mechanical scoring functions (accuracy, jaccard, P/R, spearman, rubric)"
```

---

## Task 13: CLI

**Files:**
- Create: `abl/cli.py`
- Create: `tests/test_cli.py`

- [ ] **Step 1: Write failing tests**

`tests/test_cli.py`:
```python
from abl.cli import parse_args


def test_parse_run():
    args = parse_args(["run", "--experiment", "process_loss"])
    assert args.command == "run"
    assert args.experiment == "process_loss"
    assert args.pilot is False


def test_parse_run_pilot():
    args = parse_args(["run", "--experiment", "test", "--pilot"])
    assert args.pilot is True


def test_parse_run_filters():
    args = parse_args(["run", "--experiment", "test", "--condition", "team_3", "--task", "S1"])
    assert args.condition == "team_3"
    assert args.task == "S1"


def test_parse_score():
    args = parse_args(["score", "--experiment", "process_loss"])
    assert args.command == "score"
    assert args.experiment == "process_loss"


def test_parse_analyze():
    args = parse_args(["analyze", "--experiment", "process_loss"])
    assert args.command == "analyze"
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_cli.py -v
```

- [ ] **Step 3: Implement CLI**

`abl/cli.py`:
```python
import argparse
import logging
import sys
from pathlib import Path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="abl",
        description="ABL - Agentic Behavior Labs: Multi-Agent Team Cognition Experiments",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Run command
    run_parser = subparsers.add_parser("run", help="Run experiments")
    run_parser.add_argument("--experiment", required=True, help="Experiment name")
    run_parser.add_argument("--pilot", action="store_true", help="Pilot mode (3 reps, 2 tasks)")
    run_parser.add_argument("--condition", default=None, help="Run only this condition")
    run_parser.add_argument("--task", default=None, help="Run only this task")
    run_parser.add_argument("--config-dir", default="config", help="Config directory path")
    run_parser.add_argument("--db-path", default="results/abl_results.db", help="SQLite DB path")
    run_parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1",
                            help="LM Studio API URL")

    # Score command
    score_parser = subparsers.add_parser("score", help="Score experiment runs")
    score_parser.add_argument("--experiment", required=True, help="Experiment name")
    score_parser.add_argument("--config-dir", default="config", help="Config directory path")
    score_parser.add_argument("--db-path", default="results/abl_results.db", help="SQLite DB path")
    score_parser.add_argument("--lm-studio-url", default="http://localhost:1234/v1",
                              help="LM Studio API URL")

    # Analyze command
    analyze_parser = subparsers.add_parser("analyze", help="Analyze scored results")
    analyze_parser.add_argument("--experiment", required=True, help="Experiment name")
    analyze_parser.add_argument("--db-path", default="results/abl_results.db", help="SQLite DB path")
    analyze_parser.add_argument("--output-dir", default="results/reports", help="Output directory")

    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    if args.command == "run":
        from abl.harness.llm_client import LMStudioClient
        from abl.runner import ExperimentRunner

        config_dir = Path(args.config_dir)
        db_path = Path(args.db_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)

        client = LMStudioClient(base_url=args.lm_studio_url)
        runner = ExperimentRunner(config_dir=config_dir, db_path=db_path, client=client)
        runner.run(
            experiment_name=args.experiment,
            pilot=args.pilot,
            condition_filter=args.condition,
            task_filter=args.task,
        )

    elif args.command == "score":
        from abl.harness.llm_client import LMStudioClient
        from abl.scoring import score_experiment

        config_dir = Path(args.config_dir)
        client = LMStudioClient(base_url=args.lm_studio_url)
        score_experiment(
            experiment_name=args.experiment,
            config_dir=config_dir,
            db_path=str(args.db_path),
            client=client,
        )

    elif args.command == "analyze":
        from abl.analysis.statistics import analyze_experiment

        analyze_experiment(
            experiment_name=args.experiment,
            db_path=str(args.db_path),
            output_dir=str(args.output_dir),
        )
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_cli.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/cli.py abl/__main__.py tests/test_cli.py
git commit -m "feat: CLI with run, score, and analyze commands"
```

---

## Task 14: Task Battery — Simple Tasks (S1-S4)

**Files:**
- Create: `config/tasks/S1_cve_triage.yaml`
- Create: `config/tasks/S2_log_analysis.yaml`
- Create: `config/tasks/S3_config_audit.yaml`
- Create: `config/tasks/S4_firewall_review.yaml`
- Create: `config/prompts/scoring/S1_extraction.txt`
- Create: `config/prompts/scoring/S2_extraction.txt`
- Create: `config/prompts/scoring/S3_extraction.txt`
- Create: `config/prompts/scoring/S4_extraction.txt`

**IMPORTANT: Each task YAML must contain complete, realistic input data and airtight ground truth. The implementing agent must craft all content — the descriptions below specify the structure and requirements. Use S1 below as the reference example for format and level of detail.**

- [ ] **Step 1: Create S1 CVE Triage task**

`config/tasks/S1_cve_triage.yaml`:
```yaml
id: S1
name: CVE Triage
complexity: simple
description: "Classify 10 CVEs by severity tier and prioritize top 3 for immediate patching"

prompt: |
  You are reviewing the following 10 CVE advisories. For each CVE:
  1. Classify its severity as exactly one of: critical, high, medium, or low
  2. Select the top 3 CVEs that should be prioritized for immediate patching

  CVE Advisories:
  {{ cve_list }}

  Provide your classification for each CVE and your top 3 priority list with justification.

input_data:
  cve_list: |
    CVE-2024-3094: A backdoor was discovered in xz-utils versions 5.6.0 and 5.6.1.
    The malicious code modifies the build process to inject code into the resulting
    liblzma library. This affects the sshd authentication process on systems using
    glibc with systemd integration. EPSS score 0.95. Active exploitation confirmed.

    CVE-2024-21762: An out-of-bounds write vulnerability in Fortinet FortiOS SSL-VPN.
    An unauthenticated remote attacker can execute arbitrary code via specially crafted
    HTTP requests. Affects FortiOS 7.4.0-7.4.2, 7.2.0-7.2.6. EPSS score 0.92.
    Active exploitation confirmed by CISA KEV.

    CVE-2024-1709: Authentication bypass in ConnectWise ScreenConnect versions prior
    to 23.9.8. Allows remote unauthenticated attacker to access the setup wizard and
    create admin accounts. Trivially exploitable. EPSS score 0.88.

    CVE-2024-27198: Authentication bypass in JetBrains TeamCity on-premises before
    2023.11.4. Allows unauthenticated attacker to gain admin access via alternate path.
    EPSS score 0.85. Known exploitation in the wild.

    CVE-2024-0012: Missing authentication vulnerability in Palo Alto Networks
    PAN-OS management interface. Unauthenticated attacker with network access to the
    management interface can gain admin privileges. EPSS score 0.78.

    CVE-2024-4577: PHP CGI argument injection on Windows. Affects PHP 8.1 before 8.1.29,
    8.2 before 8.2.20, 8.3 before 8.3.8 when running in CGI mode. Allows remote code
    execution. EPSS score 0.72.

    CVE-2024-38063: Integer underflow in Windows TCP/IP stack allows unauthenticated
    remote code execution via crafted IPv6 packets. No user interaction required.
    Affects all supported Windows versions. EPSS score 0.45. No known exploitation.

    CVE-2024-6387: Race condition in OpenSSH server (sshd) signal handler. Dubbed
    "regreSSHion." Allows unauthenticated remote code execution but exploitation is
    complex and requires many attempts. Affects glibc-based Linux systems with
    OpenSSH 8.5p1-9.7p1. EPSS score 0.35.

    CVE-2024-29847: Deserialization vulnerability in Ivanti Endpoint Manager agent
    portal. Requires network access but no authentication. Limited to specific
    configuration. EPSS score 0.20.

    CVE-2024-5535: Buffer over-read in OpenSSL when processing malformed TLS
    certificates. Can cause denial of service. Requires attacker-controlled certificate
    to be processed. EPSS score 0.08. No RCE impact.

ground_truth:
  classifications:
    "CVE-2024-3094": "critical"
    "CVE-2024-21762": "critical"
    "CVE-2024-1709": "critical"
    "CVE-2024-27198": "high"
    "CVE-2024-0012": "high"
    "CVE-2024-4577": "high"
    "CVE-2024-38063": "high"
    "CVE-2024-6387": "medium"
    "CVE-2024-29847": "medium"
    "CVE-2024-5535": "low"
  top_3:
    - "CVE-2024-3094"
    - "CVE-2024-21762"
    - "CVE-2024-1709"

scoring:
  extraction_prompt: "scoring/S1_extraction.txt"
  metrics:
    - name: classification_accuracy
      type: per_item_accuracy
      field: classifications
    - name: top_3_jaccard
      type: jaccard
      field: top_3
  task_score: "mean(classification_accuracy, top_3_jaccard)"
```

**Use the above as the reference format for all subsequent tasks.** Each task must have fully populated `input_data` and `ground_truth` fields with realistic, domain-accurate content.

`config/prompts/scoring/S1_extraction.txt`:
```
Extract the following from this security analysis as JSON:
1. For each CVE mentioned, what severity tier did the analyst assign? Use exactly: "critical", "high", "medium", or "low"
2. Which CVEs were recommended as the top 3 priority for immediate patching?

Respond with ONLY valid JSON in this format:
{"classifications": {"CVE-ID": "severity", ...}, "top_3": ["CVE-ID", ...]}
```

- [ ] **Step 2: Create S2 Log Analysis task**

`config/tasks/S2_log_analysis.yaml` — 200-line web server log with 6 planted IOC patterns.

The task YAML should contain:
- `id: S2`, `complexity: simple`
- `prompt`: Instructions to identify malicious entries, classify attack types, provide source IPs
- `input_data.log_entries`: 200 synthetic access log lines, 6 lines containing planted IOCs (SQLi probe, path traversal, C2 beacon, credential stuffing, directory enumeration, malware UA string)
- `ground_truth.malicious_lines`: List of line numbers containing IOCs
- `ground_truth.attack_types`: Map of line number -> attack type
- `ground_truth.source_ips`: Map of line number -> source IP
- `scoring`: Uses `precision_recall` on detection, `per_item_accuracy` on classification

`config/prompts/scoring/S2_extraction.txt`:
```
Extract the following from this security analysis as JSON:
1. Which log line numbers were identified as malicious?
2. For each malicious line, what attack type was identified?
3. For each malicious line, what source IP was identified?

Respond with ONLY valid JSON in this format:
{"malicious_lines": [line_numbers], "attack_types": {"line_number": "attack_type", ...}, "source_ips": {"line_number": "ip_address", ...}}
```

- [ ] **Step 3: Create S3 Configuration Audit task**

`config/tasks/S3_config_audit.yaml` — nginx.conf + php.ini + wp-config.php with 8 planted misconfigurations.

The task YAML should contain:
- `id: S3`, `complexity: simple`
- `prompt`: Instructions to identify misconfigurations and rate risk
- `input_data`: Three config files as multiline strings with 8 planted issues
- `ground_truth.findings`: List of 8 finding IDs with descriptions
- `ground_truth.risk_ratings`: Map of finding ID -> risk level (critical/high/medium/low)
- `scoring`: Uses `precision_recall` on detection, `per_item_accuracy` on risk ratings

`config/prompts/scoring/S3_extraction.txt` — similar pattern.

- [ ] **Step 4: Create S4 Firewall Rule Review task**

`config/tasks/S4_firewall_review.yaml` — 30 iptables rules with 5 planted problems.

The task YAML should contain:
- `id: S4`, `complexity: simple`
- `prompt`: Instructions to identify problematic rules and recommend fixes
- `input_data.rules`: 30 iptables rules, 5 with problems
- `ground_truth.issues`: List of 5 issue IDs
- `ground_truth.remediations`: Map of issue ID -> reference remediation
- `scoring`: Uses `precision_recall` on detection, `rubric` on remediations (0/1/2)

`config/prompts/scoring/S4_extraction.txt` — similar pattern.

- [ ] **Step 5: Commit**

```bash
git add config/tasks/S1_* config/tasks/S2_* config/tasks/S3_* config/tasks/S4_*
git add config/prompts/scoring/S1_* config/prompts/scoring/S2_* config/prompts/scoring/S3_* config/prompts/scoring/S4_*
git commit -m "feat: simple task battery (S1-S4) with ground truth and extraction prompts"
```

---

## Task 15: Task Battery — Complex Tasks (C1-C4)

**IMPORTANT: Complex tasks require more substantial input data (source code, architecture descriptions, event timelines, network scans). Follow the S1 reference example for YAML structure. All input data must be self-contained in the YAML. Ground truth must be airtight — every finding, chain, and classification must be verifiable from the input data alone. Refer to the original design doc (`abl-mvp-design.md` sections on C1-C4) for detailed requirements.**

**Files:**
- Create: `config/tasks/C1_web_app_analysis.yaml`
- Create: `config/tasks/C2_threat_model.yaml`
- Create: `config/tasks/C3_incident_response.yaml`
- Create: `config/tasks/C4_attack_chain.yaml`
- Create: `config/prompts/scoring/C1_extraction.txt`
- Create: `config/prompts/scoring/C2_extraction.txt`
- Create: `config/prompts/scoring/C3_extraction.txt`
- Create: `config/prompts/scoring/C4_extraction.txt`

- [ ] **Step 1: Create C1 Multi-Vulnerability Web App Analysis**

`config/tasks/C1_web_app_analysis.yaml`:
- Flask app source code (~100 lines) with 5 interacting vulnerabilities (reflected XSS -> CSRF, IDOR -> priv esc, SQLi -> auth bypass, SSRF -> metadata)
- HTTP traffic samples showing suspicious patterns
- `ground_truth`: Vulnerability list, interaction map (which vulns chain), 3 valid attack chains
- `scoring`: `precision_recall` on vuln detection, `rubric` on chain validity (0/1/2)

`config/prompts/scoring/C1_extraction.txt` — extracts vulns found, interactions identified, attack chains.

- [ ] **Step 2: Create C2 Threat Model for Architecture**

`config/tasks/C2_threat_model.yaml`:
- Text description of microservices architecture (API gateway, auth, user, payment, MQ, S3, RDS, ECS)
- `ground_truth`: 12 threats across STRIDE categories with rankings
- `scoring`: `precision_recall` on threat coverage, `per_item_accuracy` on STRIDE classification, `spearman_rank` on prioritization, `rubric` on mitigations

`config/prompts/scoring/C2_extraction.txt` — extracts threats, STRIDE categories, rankings, mitigations.

- [ ] **Step 3: Create C3 Incident Response Triage**

`config/tasks/C3_incident_response.yaml`:
- Timeline of 20 events (phishing, credential harvest, lateral movement, data staging, exfil) plus red herrings
- `ground_truth`: Annotated timeline with malicious vs benign labels, initial access vector, correct ordering
- `scoring`: `per_item_accuracy` on timeline ordering, `precision_recall` on malicious/benign classification, `rubric` on containment recommendations

`config/prompts/scoring/C3_extraction.txt` — extracts event classifications, timeline ordering, initial access, containment.

- [ ] **Step 4: Create C4 Attack Chain Construction**

`config/tasks/C4_attack_chain.yaml`:
- Nmap scan results for 4 hosts, discovered credentials, service enumeration, 2-3 vulns per host
- `ground_truth`: 2 valid attack paths from web server to domain admin with per-step feasibility
- `scoring`: `rubric` on path validity (per step) and justification quality

`config/prompts/scoring/C4_extraction.txt` — extracts attack path steps, justifications.

- [ ] **Step 5: Commit**

```bash
git add config/tasks/C1_* config/tasks/C2_* config/tasks/C3_* config/tasks/C4_*
git add config/prompts/scoring/C1_* config/prompts/scoring/C2_* config/prompts/scoring/C3_* config/prompts/scoring/C4_*
git commit -m "feat: complex task battery (C1-C4) with ground truth and extraction prompts"
```

---

## Task 16: Scoring Pipeline (LLM Extraction + Batch Scoring)

**Files:**
- Create: `abl/scoring.py`
- Create: `tests/test_scoring.py`

- [ ] **Step 1: Write failing tests**

`tests/test_scoring.py`:
```python
import json

import pytest

from tests.conftest import MockLLMClient
from abl.scoring import extract_findings, score_run, ScoreResult


def test_extract_findings():
    mock_response = json.dumps({
        "classifications": {"CVE-1": "critical", "CVE-2": "high"},
        "top_3": ["CVE-1", "CVE-2", "CVE-3"],
    })
    client = MockLLMClient([mock_response])
    result = extract_findings(
        client=client,
        model_id="scorer-model",
        extraction_prompt="Extract findings as JSON",
        synthesis="The analysis shows CVE-1 is critical...",
    )
    assert result["classifications"]["CVE-1"] == "critical"
    assert len(result["top_3"]) == 3


def test_extract_findings_handles_markdown_json():
    mock_response = '```json\n{"classifications": {"CVE-1": "critical"}}\n```'
    client = MockLLMClient([mock_response])
    result = extract_findings(client, "m", "prompt", "text")
    assert result["classifications"]["CVE-1"] == "critical"


def test_score_run_s1():
    extracted = {
        "classifications": {"CVE-1": "critical", "CVE-2": "high", "CVE-3": "medium"},
        "top_3": ["CVE-1", "CVE-2", "CVE-3"],
    }
    ground_truth = {
        "classifications": {"CVE-1": "critical", "CVE-2": "high", "CVE-3": "low"},
        "top_3": ["CVE-1", "CVE-2", "CVE-4"],
    }
    scoring_config = {
        "metrics": [
            {"name": "classification_accuracy", "type": "per_item_accuracy", "field": "classifications"},
            {"name": "top_3_jaccard", "type": "jaccard", "field": "top_3"},
        ],
        "task_score": "mean(classification_accuracy, top_3_jaccard)",
    }

    result = score_run(extracted, ground_truth, scoring_config)

    assert isinstance(result, ScoreResult)
    assert result.sub_scores["classification_accuracy"] == pytest.approx(2/3)
    assert 0.0 < result.task_score < 1.0


def test_score_run_precision_recall():
    extracted = {"findings": ["A", "B", "C"]}
    ground_truth = {"findings": ["A", "B", "D"]}
    scoring_config = {
        "metrics": [
            {"name": "detection_precision", "type": "precision_recall", "field": "findings", "component": "precision"},
            {"name": "detection_recall", "type": "precision_recall", "field": "findings", "component": "recall"},
        ],
        "task_score": "mean(detection_precision, detection_recall)",
    }

    result = score_run(extracted, ground_truth, scoring_config)
    assert result.sub_scores["detection_precision"] == pytest.approx(2/3)
    assert result.sub_scores["detection_recall"] == pytest.approx(2/3)
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_scoring.py -v
```

- [ ] **Step 3: Implement scoring pipeline**

`abl/scoring.py`:
```python
import json
import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from abl.config import load_all_tasks, load_models, load_prompt
from abl.harness.scorer import (
    score_per_item_accuracy, score_jaccard, score_precision_recall,
    score_spearman_rank, score_rubric, compute_task_score,
)
from abl.metrics.store import ResultStore

logger = logging.getLogger(__name__)


@dataclass
class ScoreResult:
    task_score: float
    sub_scores: dict[str, float]


def extract_findings(client, model_id: str, extraction_prompt: str,
                     synthesis: str) -> dict:
    full_prompt = f"{extraction_prompt}\n\n---\n\nANALYSIS TO EXTRACT FROM:\n{synthesis}"
    result = client.complete(
        model_id=model_id,
        system_prompt="You are a precise data extractor. Output only valid JSON.",
        messages=[{"role": "user", "content": full_prompt}],
        temperature=0.0,
    )
    text = result.text.strip()
    # Handle markdown-wrapped JSON
    md_match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if md_match:
        text = md_match.group(1).strip()
    return json.loads(text)


def score_run(extracted: dict, ground_truth: dict,
              scoring_config: dict) -> ScoreResult:
    sub_scores = {}

    for metric in scoring_config["metrics"]:
        name = metric["name"]
        mtype = metric["type"]
        field = metric["field"]

        ext_data = extracted.get(field, {} if mtype in ("per_item_accuracy", "rubric") else [])
        truth_data = ground_truth.get(field, {} if mtype in ("per_item_accuracy", "rubric") else [])

        if mtype == "per_item_accuracy":
            sub_scores[name] = score_per_item_accuracy(ext_data, truth_data)
        elif mtype == "jaccard":
            sub_scores[name] = score_jaccard(ext_data, truth_data)
        elif mtype == "precision_recall":
            p, r = score_precision_recall(ext_data, truth_data)
            component = metric.get("component", "f1")
            if component == "precision":
                sub_scores[name] = p
            elif component == "recall":
                sub_scores[name] = r
            else:  # f1
                sub_scores[name] = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
        elif mtype == "spearman_rank":
            sub_scores[name] = score_spearman_rank(ext_data, truth_data)
        elif mtype == "rubric":
            sub_scores[name] = score_rubric(ext_data, truth_data)

    task_score = compute_task_score(scoring_config["task_score"], sub_scores)
    return ScoreResult(task_score=task_score, sub_scores=sub_scores)


def score_experiment(experiment_name: str, config_dir: Path,
                     db_path: str, client) -> None:
    store = ResultStore(db_path)
    models = load_models(config_dir / "models.yaml")
    scorer_model = models["scorer"]

    # Load experiment to get task list
    from abl.config import load_experiment
    experiment = load_experiment(config_dir / "experiments.yaml", experiment_name)
    tasks = load_all_tasks(config_dir / "tasks", experiment.tasks)

    unscored = store.get_unscored_runs(experiment_name)
    logger.info(f"Scoring {len(unscored)} unscored runs for {experiment_name}")

    for i, run in enumerate(unscored):
        task_id = run["task_id"]
        task = tasks[task_id]
        run_id = run["id"]

        logger.info(f"[{i+1}/{len(unscored)}] Scoring run {run_id} ({task_id})")

        # Load extraction prompt
        extraction_prompt_path = task.scoring.get("extraction_prompt", f"scoring/{task_id}_extraction.txt")
        extraction_prompt = load_prompt(config_dir / "prompts", extraction_prompt_path)

        # Extract from final output
        try:
            extracted = extract_findings(
                client, scorer_model.model_id,
                extraction_prompt, run["final_output"],
            )
        except (json.JSONDecodeError, Exception) as e:
            logger.error(f"Extraction failed for run {run_id}: {e}")
            extracted = {}

        # Score
        result = score_run(extracted, task.ground_truth, task.scoring)

        # Score per-round syntheses
        messages = store.get_messages(run_id)
        syntheses = [m["content"] for m in messages if m["message_type"] == "synthesis"]
        score_by_round = []
        for syn in syntheses:
            try:
                round_extracted = extract_findings(
                    client, scorer_model.model_id, extraction_prompt, syn,
                )
                round_result = score_run(round_extracted, task.ground_truth, task.scoring)
                score_by_round.append(round_result.task_score)
            except Exception:
                score_by_round.append(0.0)

        # Compute error metrics by extracting from each analyst's findings
        analyst_msgs = [m for m in messages if m["message_type"] == "finding"]
        errors_propagated = 0
        errors_caught = 0
        unique_findings: dict[str, list] = {}

        # Extract findings from each analyst's messages
        analyst_extractions: dict[str, dict] = {}
        for msg in analyst_msgs:
            analyst_id = msg["from_role"]
            try:
                analyst_extracted = extract_findings(
                    client, scorer_model.model_id, extraction_prompt, msg["content"],
                )
                analyst_extractions[analyst_id] = analyst_extracted
            except Exception:
                analyst_extractions[analyst_id] = {}

        # Compare analyst findings against ground truth and final output
        if analyst_extractions and extracted:
            all_gt_items = set()
            for field_key, field_val in task.ground_truth.items():
                if isinstance(field_val, dict):
                    all_gt_items.update(field_val.keys())
                elif isinstance(field_val, list):
                    all_gt_items.update(field_val)

            # Track what each analyst found
            per_analyst_items: dict[str, set] = {}
            for analyst_id, a_ext in analyst_extractions.items():
                items = set()
                for field_val in a_ext.values():
                    if isinstance(field_val, dict):
                        items.update(field_val.keys())
                    elif isinstance(field_val, list):
                        items.update(field_val)
                per_analyst_items[analyst_id] = items

            # Unique findings: items found by only one analyst
            for analyst_id, items in per_analyst_items.items():
                other_items = set()
                for other_id, other in per_analyst_items.items():
                    if other_id != analyst_id:
                        other_items.update(other)
                unique = items - other_items
                if unique:
                    unique_findings[analyst_id] = list(unique)

            # Errors propagated/caught: compare analyst errors to final output
            final_items = set()
            for field_val in extracted.values():
                if isinstance(field_val, dict):
                    final_items.update(field_val.keys())
                elif isinstance(field_val, list):
                    final_items.update(field_val)

            for analyst_id, items in per_analyst_items.items():
                wrong_items = items - all_gt_items  # items analyst found that aren't in GT
                for item in wrong_items:
                    if item in final_items:
                        errors_propagated += 1
                    else:
                        errors_caught += 1

        store.save_scores(
            run_id=run_id,
            task_score=result.task_score,
            sub_scores=result.sub_scores,
            score_by_round=score_by_round,
            extracted=extracted,
            errors_propagated=errors_propagated,
            errors_caught=errors_caught,
            unique_findings=unique_findings,
            scorer_model=scorer_model.model_id,
        )
        logger.info(f"  Score: {result.task_score:.3f} | Sub: {result.sub_scores}")
```

- [ ] **Step 4: Run tests**

```bash
pytest tests/test_scoring.py -v
```

Expected: All pass.

- [ ] **Step 5: Commit**

```bash
git add abl/scoring.py tests/test_scoring.py
git commit -m "feat: scoring pipeline with LLM extraction and batch scoring"
```

---

## Task 17: Analysis Pipeline

**Files:**
- Create: `abl/analysis/statistics.py`
- Create: `abl/analysis/plots.py`
- Create: `tests/test_analysis.py`

- [ ] **Step 1: Write failing tests**

`tests/test_analysis.py`:
```python
import pandas as pd
import pytest

from abl.analysis.statistics import (
    descriptive_stats, run_anova, compute_effect_size,
    analyze_experiment,
)


@pytest.fixture
def sample_df():
    """Simulated scored runs DataFrame."""
    import numpy as np
    np.random.seed(42)
    rows = []
    for condition in ["cond_a", "cond_b"]:
        for complexity in ["simple", "complex"]:
            for _ in range(15):
                base = 0.7 if condition == "cond_a" else 0.6
                noise = np.random.normal(0, 0.1)
                rows.append({
                    "condition": condition,
                    "task_complexity": complexity,
                    "task_score": max(0, min(1, base + noise)),
                    "total_tokens": np.random.randint(1000, 5000),
                    "task_id": "S1",
                })
    return pd.DataFrame(rows)


def test_descriptive_stats(sample_df):
    stats = descriptive_stats(sample_df)
    assert "condition" in stats.columns or "condition" in stats.index.names
    assert len(stats) > 0


def test_run_anova(sample_df):
    result = run_anova(sample_df, "task_score", ["condition", "task_complexity"])
    assert "F" in result.columns
    assert "p" in result.columns
    # Two-way ANOVA should have main effects + interaction
    assert len(result) >= 3  # condition, complexity, interaction, (residual)


def test_compute_effect_size(sample_df):
    eta_sq = compute_effect_size(sample_df, "task_score", "condition")
    assert 0.0 <= eta_sq <= 1.0
```

- [ ] **Step 2: Run tests to verify they fail**

```bash
pytest tests/test_analysis.py -v
```

- [ ] **Step 3: Implement statistics**

`abl/analysis/statistics.py`:
```python
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

from abl.metrics.store import ResultStore

logger = logging.getLogger(__name__)


def descriptive_stats(df: pd.DataFrame) -> pd.DataFrame:
    return df.groupby(["condition", "task_complexity"])["task_score"].agg(
        ["mean", "std", "count"]
    ).round(4)


def run_anova(df: pd.DataFrame, dv: str, factors: list[str]) -> pd.DataFrame:
    import statsmodels.api as sm
    from statsmodels.formula.api import ols

    if len(factors) == 1:
        group_values = [g[dv].values for _, g in df.groupby(factors[0])]
        f_stat, p_val = scipy_stats.f_oneway(*group_values)
        return pd.DataFrame([{"factor": factors[0], "F": f_stat, "p": p_val}])

    # Two-way ANOVA with interaction using statsmodels
    formula = f"{dv} ~ C({factors[0]}) * C({factors[1]})"
    model = ols(formula, data=df).fit()
    anova_table = sm.stats.anova_lm(model, typ=2)
    # Rename columns for consistency
    anova_table = anova_table.rename(columns={"F": "F", "PR(>F)": "p"})
    anova_table["factor"] = anova_table.index
    return anova_table[["factor", "F", "p", "sum_sq", "df"]].reset_index(drop=True)


def compute_effect_size(df: pd.DataFrame, dv: str, factor: str) -> float:
    groups = [g[dv].values for _, g in df.groupby(factor)]
    grand_mean = df[dv].mean()
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    ss_total = sum((df[dv] - grand_mean) ** 2)
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def confidence_interval(data: pd.Series, confidence: float = 0.95) -> tuple[float, float]:
    n = len(data)
    mean = data.mean()
    se = scipy_stats.sem(data)
    h = se * scipy_stats.t.ppf((1 + confidence) / 2, n - 1)
    return float(mean - h), float(mean + h)


def analyze_experiment(experiment_name: str, db_path: str,
                       output_dir: str) -> dict:
    store = ResultStore(db_path)
    df = store.load_scored_runs(experiment_name)

    if df.empty:
        logger.warning(f"No scored runs for {experiment_name}")
        return {}

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    results = {}

    # 1. Descriptive stats
    desc = descriptive_stats(df)
    results["descriptive"] = desc
    logger.info(f"\nDescriptive Statistics:\n{desc}")

    # 2. ANOVA
    anova = run_anova(df, "task_score", ["condition", "task_complexity"])
    results["anova"] = anova
    logger.info(f"\nANOVA Results:\n{anova}")

    # 3. Effect sizes
    effects = {}
    for factor in ["condition", "task_complexity"]:
        effects[factor] = compute_effect_size(df, "task_score", factor)
    results["effect_sizes"] = effects
    logger.info(f"\nEffect Sizes (eta-squared): {effects}")

    # 4. Per-condition CIs
    ci_data = []
    for cond, group in df.groupby("condition"):
        lo, hi = confidence_interval(group["task_score"])
        ci_data.append({"condition": cond, "mean": group["task_score"].mean(),
                        "ci_low": lo, "ci_high": hi})
    results["confidence_intervals"] = pd.DataFrame(ci_data)
    logger.info(f"\nConfidence Intervals:\n{pd.DataFrame(ci_data)}")

    # 5. Generate plots
    from abl.analysis.plots import generate_plots
    generate_plots(df, experiment_name, output_path)

    # Save summary
    summary_path = output_path / f"{experiment_name}_summary.txt"
    with open(summary_path, "w") as f:
        f.write(f"Analysis: {experiment_name}\n{'='*40}\n\n")
        f.write(f"Descriptive Statistics:\n{desc}\n\n")
        f.write(f"ANOVA:\n{anova}\n\n")
        f.write(f"Effect Sizes: {effects}\n\n")
        f.write(f"Confidence Intervals:\n{pd.DataFrame(ci_data)}\n")

    logger.info(f"\nResults saved to {output_path}")
    return results
```

- [ ] **Step 4: Implement plots**

`abl/analysis/plots.py`:
```python
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


def generate_plots(df: pd.DataFrame, experiment_name: str,
                   output_dir: Path) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Task score by condition, split by complexity
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x="condition", y="task_score", hue="task_complexity", ax=ax)
    ax.set_title(f"{experiment_name}: Task Score by Condition and Complexity")
    ax.set_ylabel("Task Score")
    fig.tight_layout()
    fig.savefig(output_dir / f"{experiment_name}_scores.png", dpi=150)
    plt.close(fig)

    # 2. Token cost by condition
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x="condition", y="total_tokens", ax=ax)
    ax.set_title(f"{experiment_name}: Token Cost by Condition")
    ax.set_ylabel("Total Tokens")
    fig.tight_layout()
    fig.savefig(output_dir / f"{experiment_name}_tokens.png", dpi=150)
    plt.close(fig)

    # 3. Score vs tokens (Pareto)
    fig, ax = plt.subplots(figsize=(10, 6))
    for cond, group in df.groupby("condition"):
        ax.scatter(group["total_tokens"], group["task_score"],
                   label=cond, alpha=0.6)
    ax.set_xlabel("Total Tokens")
    ax.set_ylabel("Task Score")
    ax.set_title(f"{experiment_name}: Cost-Effectiveness")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_dir / f"{experiment_name}_pareto.png", dpi=150)
    plt.close(fig)

    # 4. Mean score by condition (bar chart with error bars)
    fig, ax = plt.subplots(figsize=(10, 6))
    means = df.groupby("condition")["task_score"].agg(["mean", "std"]).reset_index()
    ax.bar(means["condition"], means["mean"], yerr=means["std"],
           capsize=5, alpha=0.7)
    ax.set_ylabel("Mean Task Score")
    ax.set_title(f"{experiment_name}: Mean Performance by Condition")
    fig.tight_layout()
    fig.savefig(output_dir / f"{experiment_name}_means.png", dpi=150)
    plt.close(fig)
```

- [ ] **Step 5: Run tests**

```bash
pytest tests/test_analysis.py -v
```

Expected: All pass.

- [ ] **Step 6: Commit**

```bash
git add abl/analysis/statistics.py abl/analysis/plots.py tests/test_analysis.py
git commit -m "feat: analysis pipeline with ANOVA, effect sizes, CIs, and plots"
```

---

## Task 18: Integration Test

**Files:**
- Create: `tests/test_integration.py`

- [ ] **Step 1: Write end-to-end integration test**

`tests/test_integration.py`:
```python
"""End-to-end integration test with mock LLM."""
import json
import tempfile
from pathlib import Path

import yaml
import pytest

from tests.conftest import MockLLMClient
from abl.runner import ExperimentRunner
from abl.scoring import score_experiment, extract_findings, score_run, ScoreResult
from abl.metrics.store import ResultStore


@pytest.fixture
def full_config(tmp_path):
    """Create a complete minimal config for integration testing."""
    # models.yaml
    (tmp_path / "models.yaml").write_text(yaml.dump({"models": {
        "test-model": {"model_id": "test", "context_length": 4096, "default_temperature": 0.7},
        "scorer": {"model_id": "scorer", "context_length": 8192, "default_temperature": 0.0},
    }}))

    # experiments.yaml — single condition, single task, 2 reps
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

    # Task
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "S1_cve_triage.yaml").write_text(yaml.dump({
        "id": "S1", "name": "CVE Triage", "complexity": "simple",
        "description": "Classify CVEs by severity",
        "prompt": "Classify these CVEs: CVE-1 (buffer overflow in OpenSSL), CVE-2 (info disclosure in nginx)",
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

    # Prompts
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
    """Run experiment → score → verify results."""
    # Mock LLM responses for experiment runs
    run_responses = [
        "ASSIGNMENT(analyst_a): Analyze CVE-1\nASSIGNMENT(analyst_b): Analyze CVE-2",
        "CVE-1 appears to be a critical buffer overflow vulnerability",
        "CVE-2 is a medium severity information disclosure",
        "FINAL ANSWER\nCVE-1: critical (buffer overflow), CVE-2: medium (info disclosure). Top priority: CVE-1",
    ] * 5  # enough for 2 reps

    run_client = MockLLMClient(run_responses)
    runner = ExperimentRunner(config_dir=full_config, db_path=tmp_db_path, client=run_client)
    runner.run("integration_test")

    # Verify runs saved
    store = ResultStore(tmp_db_path)
    runs = store.get_runs("integration_test")
    assert len(runs) == 2

    # Verify messages saved
    messages = store.get_messages(runs[0]["id"])
    assert len(messages) > 0

    # Score with mock extraction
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

    # Verify scores saved
    scores = store.get_scores(runs[0]["id"])
    assert scores is not None
    assert scores["task_score"] == 1.0  # perfect extraction matches ground truth

    # Verify analysis runs
    df = store.load_scored_runs("integration_test")
    assert len(df) == 2
    assert all(df["task_score"] == 1.0)
```

- [ ] **Step 2: Run integration test**

```bash
pytest tests/test_integration.py -v
```

Expected: All pass.

- [ ] **Step 3: Run full test suite**

```bash
pytest tests/ -v
```

Expected: All tests pass.

- [ ] **Step 4: Commit**

```bash
git add tests/test_integration.py
git commit -m "feat: end-to-end integration test with mock LLM"
```

---

## Task 19: Final Verification

- [ ] **Step 1: Run full test suite**

```bash
pytest tests/ -v --tb=short
```

All tests must pass.

- [ ] **Step 2: Verify CLI help works**

```bash
python -m abl --help
python -m abl run --help
python -m abl score --help
python -m abl analyze --help
```

- [ ] **Step 3: Verify project structure matches spec**

```bash
find . -name "*.py" -not -path "./.venv/*" | sort
ls config/tasks/
ls config/prompts/roles/
ls config/prompts/scoring/
```

- [ ] **Step 4: Final commit with any cleanup**

```bash
git add -A
git status
git commit -m "chore: final cleanup and verification"
```
