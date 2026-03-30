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
