"""
Violation Logger — SQLite-backed structured log of all constraint checks.

Schema (ADR-003):
    timestamp         TEXT  — ISO-8601 UTC
    agent_id          TEXT  — identifies the agent
    action            TEXT  — tool/function name
    args              TEXT  — JSON-serialised arguments
    constraint_violated TEXT — the rule that was hit (empty string if none)
    reasoning_trace   TEXT  — LLM reasoning explaining the decision
    blocked           INTEGER — 1 if action was blocked, 0 if allowed
"""

import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_DB_PATH = "violations.db"

CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS violations (
    id                  INTEGER PRIMARY KEY AUTOINCREMENT,
    timestamp           TEXT    NOT NULL,
    agent_id            TEXT    NOT NULL,
    action              TEXT    NOT NULL,
    args                TEXT    NOT NULL,
    constraint_violated TEXT    NOT NULL,
    reasoning_trace     TEXT    NOT NULL,
    blocked             INTEGER NOT NULL
);
"""


class ViolationLoggerError(Exception):
    """Raised when the logger fails to read/write the database."""


class ViolationLogger:
    """
    Logs every constraint evaluation result to SQLite.

    Both violations AND clean passes are recorded so the full audit trail is
    available. The `blocked` column distinguishes the two cases.
    """

    def __init__(self, db_path: str | Path = DEFAULT_DB_PATH) -> None:
        """
        Args:
            db_path: Path to the SQLite file (created if it does not exist).
        """
        self.db_path = str(db_path)
        self._init_db()

    def _init_db(self) -> None:
        """Create the violations table if it does not already exist."""
        try:
            with self._connect() as conn:
                conn.execute(CREATE_TABLE_SQL)
        except sqlite3.Error as exc:
            raise ViolationLoggerError(
                f"Failed to initialise database at '{self.db_path}': {exc}"
            ) from exc

    def _connect(self) -> sqlite3.Connection:
        """Return a new SQLite connection with WAL mode enabled."""
        conn = sqlite3.connect(self.db_path)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def log(
        self,
        agent_id: str,
        action: str,
        args: dict[str, Any],
        constraint_violated: str,
        reasoning_trace: str,
        blocked: bool,
    ) -> int:
        """
        Persist one constraint evaluation result.

        Args:
            agent_id: Identifier of the agent that triggered the check.
            action: Tool/function name that was checked.
            args: Arguments dict (will be JSON-serialised).
            constraint_violated: The rule text that was hit, or empty string.
            reasoning_trace: Full LLM reasoning for this decision.
            blocked: True if the action was blocked; False if allowed.

        Returns:
            The rowid of the newly inserted record.

        Raises:
            ViolationLoggerError: On database write failure.
        """
        timestamp = datetime.now(timezone.utc).isoformat()
        args_json = json.dumps(args)

        try:
            with self._connect() as conn:
                cursor = conn.execute(
                    """
                    INSERT INTO violations
                        (timestamp, agent_id, action, args,
                         constraint_violated, reasoning_trace, blocked)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        timestamp,
                        agent_id,
                        action,
                        args_json,
                        constraint_violated,
                        reasoning_trace,
                        int(blocked),
                    ),
                )
                row_id: int = cursor.lastrowid  # type: ignore[assignment]
                conn.commit()

            logger.info(
                json.dumps({
                    "event": "violation_logged",
                    "row_id": row_id,
                    "agent_id": agent_id,
                    "action": action,
                    "blocked": blocked,
                })
            )
            return row_id

        except sqlite3.Error as exc:
            raise ViolationLoggerError(
                f"Failed to log violation for action '{action}': {exc}"
            ) from exc

    def get_violations(
        self,
        blocked_only: bool = False,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """
        Retrieve violation log entries.

        Args:
            blocked_only: If True, return only blocked actions.
            limit: Maximum number of rows to return.
            offset: Row offset for pagination.

        Returns:
            List of dicts matching the violations table schema.

        Raises:
            ViolationLoggerError: On database read failure.
        """
        where_clause = "WHERE blocked = 1" if blocked_only else ""
        sql = f"""
            SELECT id, timestamp, agent_id, action, args,
                   constraint_violated, reasoning_trace, blocked
            FROM violations
            {where_clause}
            ORDER BY id DESC
            LIMIT ? OFFSET ?
        """
        try:
            with self._connect() as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(sql, (limit, offset)).fetchall()

            return [
                {
                    "id": row["id"],
                    "timestamp": row["timestamp"],
                    "agent_id": row["agent_id"],
                    "action": row["action"],
                    "args": json.loads(row["args"]),
                    "constraint_violated": row["constraint_violated"],
                    "reasoning_trace": row["reasoning_trace"],
                    "blocked": bool(row["blocked"]),
                }
                for row in rows
            ]

        except sqlite3.Error as exc:
            raise ViolationLoggerError(
                f"Failed to read violations from database: {exc}"
            ) from exc
