"""SQLite storage layer for users and model identification jobs."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.config import DATABASE_PATH


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class Database:
    """Thin, thread-safe SQLite repository for Vestigia Web."""

    def __init__(self, path: Path = DATABASE_PATH) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        return conn

    def init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
                    password_hash TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS identification_jobs (
                    id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    mode TEXT NOT NULL DEFAULT 'online',
                    status TEXT NOT NULL,
                    progress_current INTEGER NOT NULL DEFAULT 0,
                    progress_total INTEGER NOT NULL DEFAULT 0,
                    current_stage TEXT NOT NULL DEFAULT '',
                    base_url TEXT NOT NULL DEFAULT '',
                    provider TEXT NOT NULL DEFAULT 'openai_compatible',
                    model_name TEXT NOT NULL DEFAULT '',
                    request_param_preset TEXT NOT NULL DEFAULT 'standard_v1',
                    sample_count INTEGER NOT NULL DEFAULT 10,
                    distance_type TEXT NOT NULL DEFAULT 'total_variation',
                    softmax_temperature REAL NOT NULL DEFAULT 0.1,
                    prompt_ids_json TEXT NOT NULL DEFAULT '[]',
                    probe_distributions_json TEXT NOT NULL DEFAULT '{}',
                    result_json TEXT NULL,
                    error_message TEXT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT NULL,
                    finished_at TEXT NULL,
                    FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS ix_jobs_user_created
                    ON identification_jobs (user_id, created_at DESC);
                """
            )

    def create_user(self, *, username: str, email: str, password_hash: str) -> dict[str, Any]:
        created_at = utc_now_iso()
        with self._connect() as conn:
            cursor = conn.execute(
                """
                INSERT INTO users (username, email, password_hash, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (username, email, password_hash, created_at),
            )
            user_id = int(cursor.lastrowid)
        return {
            "id": user_id,
            "username": username,
            "email": email,
            "created_at": created_at,
        }

    def get_user_by_identifier(self, identifier: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, username, email, password_hash, created_at
                FROM users
                WHERE username = ? OR email = ?
                LIMIT 1
                """,
                (identifier, identifier),
            ).fetchone()
        return dict(row) if row is not None else None

    def get_user_by_id(self, user_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT id, username, email, created_at
                FROM users
                WHERE id = ?
                LIMIT 1
                """,
                (user_id,),
            ).fetchone()
        return dict(row) if row is not None else None

    def create_job(
        self,
        *,
        job_id: str,
        user_id: int,
        mode: str,
        status: str,
        progress_total: int,
        current_stage: str,
        base_url: str,
        provider: str,
        model_name: str,
        request_param_preset: str,
        sample_count: int,
        distance_type: str,
        softmax_temperature: float,
        prompt_ids: list[str],
    ) -> dict[str, Any]:
        created_at = utc_now_iso()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO identification_jobs (
                    id, user_id, mode, status, progress_current, progress_total,
                    current_stage, base_url, provider, model_name,
                    request_param_preset, sample_count, distance_type,
                    softmax_temperature, prompt_ids_json, created_at
                )
                VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    job_id,
                    user_id,
                    mode,
                    status,
                    progress_total,
                    current_stage,
                    base_url,
                    provider,
                    model_name,
                    request_param_preset,
                    sample_count,
                    distance_type,
                    softmax_temperature,
                    json.dumps(prompt_ids, ensure_ascii=False),
                    created_at,
                ),
            )
        job = self.get_job(job_id=job_id, user_id=user_id)
        assert job is not None
        return job

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        columns = []
        values: list[Any] = []
        for key, value in fields.items():
            if key in {"probe_distributions", "result", "prompt_ids"}:
                col_name = f"{key}_json"
                columns.append(f"{col_name} = ?")
                values.append(
                    json.dumps(value, ensure_ascii=False) if value is not None else None
                )
            else:
                columns.append(f"{key} = ?")
                values.append(value)
        values.append(job_id)
        sql = f"UPDATE identification_jobs SET {', '.join(columns)} WHERE id = ?"
        with self._connect() as conn:
            conn.execute(sql, values)

    def get_job(self, *, job_id: str, user_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """
                SELECT * FROM identification_jobs
                WHERE id = ? AND user_id = ?
                LIMIT 1
                """,
                (job_id, user_id),
            ).fetchone()
        return _deserialize_job(dict(row)) if row is not None else None

    def list_user_jobs(self, *, user_id: int, limit: int = 30) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM identification_jobs
                WHERE user_id = ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [_deserialize_job(dict(row)) for row in rows]

    def delete_user_job(self, *, job_id: str, user_id: int) -> bool:
        with self._connect() as conn:
            cursor = conn.execute(
                "DELETE FROM identification_jobs WHERE id = ? AND user_id = ?",
                (job_id, user_id),
            )
        return cursor.rowcount > 0


def _deserialize_job(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": row["id"],
        "user_id": row["user_id"],
        "mode": row["mode"],
        "status": row["status"],
        "progress_current": row["progress_current"],
        "progress_total": row["progress_total"],
        "current_stage": row["current_stage"],
        "base_url": row["base_url"],
        "provider": row["provider"],
        "model_name": row["model_name"],
        "request_param_preset": row["request_param_preset"],
        "sample_count": row["sample_count"],
        "distance_type": row["distance_type"],
        "softmax_temperature": row["softmax_temperature"],
        "prompt_ids": json.loads(row["prompt_ids_json"] or "[]"),
        "probe_distributions": json.loads(row["probe_distributions_json"] or "{}"),
        "result": json.loads(row["result_json"]) if row["result_json"] else None,
        "error_message": row["error_message"],
        "created_at": row["created_at"],
        "started_at": row["started_at"],
        "finished_at": row["finished_at"],
    }
