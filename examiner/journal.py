"""Журнал сессий для пилота и метрик: кто, когда, какой режим, счёт, время, вызовы и токены.

Пишется кодом (не моделью) в SQLite. Из него считает метрики eval/pilot_stats.py:
длительность сессии, время ответа агента, счёт «пробного допуска» до и после тренировок.
Текст ответов студента сюда не пишется — только оценки.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    thread_id TEXT NOT NULL,
    session_no INTEGER NOT NULL,
    user_id TEXT NOT NULL,
    mode TEXT NOT NULL,
    topic TEXT NOT NULL DEFAULT '',
    work TEXT,
    origin TEXT NOT NULL DEFAULT '',
    status TEXT NOT NULL,
    score REAL,
    total INTEGER,
    llm_calls INTEGER NOT NULL DEFAULT 0,
    tokens_in INTEGER NOT NULL DEFAULT 0,
    tokens_out INTEGER NOT NULL DEFAULT 0,
    started REAL NOT NULL,
    updated REAL NOT NULL,
    finished REAL,
    PRIMARY KEY (thread_id, session_no)
);
CREATE TABLE IF NOT EXISTS turns (
    thread_id TEXT NOT NULL,
    session_no INTEGER NOT NULL,
    ts REAL NOT NULL,
    kind TEXT NOT NULL,          -- start | answer
    status TEXT NOT NULL,        -- question | finished | refused | error
    verdict TEXT,                -- оценка ответа студента, если была
    elapsed_s REAL NOT NULL,     -- сколько думал агент
    llm_calls INTEGER NOT NULL   -- вызовов модели за этот ход
);
"""


class SessionJournal:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._lock = threading.Lock()
        with self._lock:
            self._db.executescript(SCHEMA)

    def _session_no(self, thread_id: str) -> int:
        row = self._db.execute("SELECT MAX(session_no) FROM sessions WHERE thread_id = ?", (thread_id,)).fetchone()
        return int(row[0] or 0)

    def log_turn(
        self,
        *,
        thread_id: str,
        user_id: str,
        kind: str,
        mode: str,
        status: str,
        elapsed_s: float,
        llm_calls_turn: int,
        verdict: str | None,
        topic: str,
        work: str | None,
        origin: str,
        score: float | None,
        total: int | None,
        llm_calls: int,
        tokens_in: int,
        tokens_out: int,
    ) -> None:
        now = time.time()
        with self._lock, self._db:
            no = self._session_no(thread_id) + (1 if kind == "start" else 0)
            if kind == "start":
                self._db.execute(
                    "INSERT INTO sessions (thread_id, session_no, user_id, mode, status, started, updated)"
                    " VALUES (?, ?, ?, ?, ?, ?, ?)",
                    (thread_id, no, user_id, mode, status, now - elapsed_s, now),
                )
            self._db.execute(
                "UPDATE sessions SET topic=?, work=?, origin=?, status=?, score=?, total=?, llm_calls=?,"
                " tokens_in=?, tokens_out=?, updated=?, finished=? WHERE thread_id=? AND session_no=?",
                (
                    topic, work, origin, status, score, total, llm_calls, tokens_in, tokens_out, now,
                    now if status != "question" else None, thread_id, no,
                ),
            )
            self._db.execute(
                "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (thread_id, no, now, kind, status, verdict, round(elapsed_s, 3), llm_calls_turn),
            )

    def sessions(self) -> list[dict]:
        cur = self._db.execute("SELECT * FROM sessions ORDER BY started")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def turns(self) -> list[dict]:
        cur = self._db.execute("SELECT * FROM turns ORDER BY ts")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]

    def close(self) -> None:
        self._db.close()


def make_checkpointer(path: Path | str):
    """Checkpointer LangGraph: SQLite-файл (сессия переживает перезапуск) или память для ':memory:'."""
    if str(path) == ":memory:":
        from langgraph.checkpoint.memory import InMemorySaver

        return InMemorySaver()
    from langgraph.checkpoint.sqlite import SqliteSaver

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    return SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))
