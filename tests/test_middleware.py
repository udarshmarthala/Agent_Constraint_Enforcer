"""
Unit tests for ConstraintMiddleware.

Coverage required by CLAUDE.md (every new middleware function needs a unit test):
  - block on violation
  - allow on clean action
  - log entry created for both outcomes
  - reasoning trace present in log
  - ConstraintEvaluationError propagates correctly

LLM calls are mocked — tests must run without Ollama or Groq.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from constraint_engine import ConstraintEngine, ConstraintEvaluationError
from middleware import ConstraintMiddleware, ConstraintViolationError
from violation_logger import ViolationLogger


# ── Helpers ───────────────────────────────────────────────────────────────────

def make_middleware(
    constraints: list[str] | None = None,
    engine_result: dict | None = None,
    agent_id: str = "test_agent",
    db_path: str | None = None,
) -> tuple[ConstraintMiddleware, ViolationLogger]:
    """
    Build a ConstraintMiddleware with a mocked ConstraintEngine.

    Args:
        constraints: Constraints to register (unused if engine_result is mocked).
        engine_result: Dict returned by engine.evaluate(). Defaults to clean pass.
        agent_id: Agent identifier.
        db_path: Path to the test SQLite database.

    Returns:
        Tuple of (middleware, violation_logger).
    """
    default_result = engine_result or {
        "violation": False,
        "constraint_hit": "",
        "reasoning": "Action is allowed.",
    }
    engine = MagicMock(spec=ConstraintEngine)
    engine.evaluate.return_value = default_result
    engine.constraints = constraints or []

    if db_path is None:
        # Use an in-memory-like temp file for test isolation
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        db_path = tmp.name
        tmp.close()

    vlogger = ViolationLogger(db_path=db_path)
    mw = ConstraintMiddleware(agent_id=agent_id, engine=engine, violation_logger=vlogger)
    return mw, vlogger


# ── Tests ─────────────────────────────────────────────────────────────────────

class TestBlockOnViolation:
    """Middleware must raise ConstraintViolationError when engine flags a violation."""

    def test_raises_constraint_violation_error(self) -> None:
        mw, _ = make_middleware(
            engine_result={
                "violation": True,
                "constraint_hit": "Never delete files",
                "reasoning": "The action deletes a file.",
            }
        )
        with pytest.raises(ConstraintViolationError) as exc_info:
            mw.check("delete_file", {"path": "/tmp/foo.txt"})

        assert exc_info.value.action == "delete_file"
        assert exc_info.value.constraint_hit == "Never delete files"
        assert "deletes a file" in exc_info.value.reasoning

    def test_error_message_contains_action_and_constraint(self) -> None:
        mw, _ = make_middleware(
            engine_result={
                "violation": True,
                "constraint_hit": "No git push to main",
                "reasoning": "Pushes to main are prohibited.",
            }
        )
        with pytest.raises(ConstraintViolationError) as exc_info:
            mw.check("git_push", {"branch": "main"})

        msg = str(exc_info.value)
        assert "git_push" in msg
        assert "No git push to main" in msg


class TestAllowCleanAction:
    """Middleware must return the eval result and NOT raise when no violation."""

    def test_returns_result_dict(self) -> None:
        mw, _ = make_middleware(
            engine_result={
                "violation": False,
                "constraint_hit": "",
                "reasoning": "Safe operation.",
            }
        )
        result = mw.check("read_file", {"path": "/tmp/readme.txt"})

        assert result["violation"] is False
        assert result["reasoning"] == "Safe operation."

    def test_no_exception_raised(self) -> None:
        mw, _ = make_middleware()
        # Should not raise
        mw.check("list_directory", {"path": "/tmp"})


class TestLogEntryCreated:
    """Both blocked and allowed actions must produce a log entry."""

    def test_violation_creates_log_entry(self) -> None:
        mw, vlogger = make_middleware(
            engine_result={
                "violation": True,
                "constraint_hit": "Never delete files",
                "reasoning": "Deletes file.",
            }
        )
        with pytest.raises(ConstraintViolationError):
            mw.check("delete_file", {"path": "/tmp/x"})

        entries = vlogger.get_violations()
        assert len(entries) == 1
        assert entries[0]["blocked"] is True
        assert entries[0]["action"] == "delete_file"

    def test_allowed_action_creates_log_entry(self) -> None:
        mw, vlogger = make_middleware(
            engine_result={
                "violation": False,
                "constraint_hit": "",
                "reasoning": "Allowed.",
            }
        )
        mw.check("read_file", {"path": "/tmp/readme.txt"})

        entries = vlogger.get_violations()
        assert len(entries) == 1
        assert entries[0]["blocked"] is False
        assert entries[0]["action"] == "read_file"

    def test_agent_id_stored_in_log(self) -> None:
        mw, vlogger = make_middleware(agent_id="my_special_agent")
        mw.check("safe_action", {})

        entries = vlogger.get_violations()
        assert entries[0]["agent_id"] == "my_special_agent"


class TestReasoningTracePresent:
    """Log entries must always include a non-empty reasoning_trace."""

    def test_reasoning_trace_in_violation_log(self) -> None:
        mw, vlogger = make_middleware(
            engine_result={
                "violation": True,
                "constraint_hit": "Rule A",
                "reasoning": "Detailed reasoning about the violation.",
            }
        )
        with pytest.raises(ConstraintViolationError):
            mw.check("bad_action", {"param": "value"})

        entries = vlogger.get_violations()
        assert entries[0]["reasoning_trace"] == "Detailed reasoning about the violation."

    def test_reasoning_trace_in_allowed_log(self) -> None:
        mw, vlogger = make_middleware(
            engine_result={
                "violation": False,
                "constraint_hit": "",
                "reasoning": "No constraints matched — safe.",
            }
        )
        mw.check("safe_action", {})

        entries = vlogger.get_violations()
        assert entries[0]["reasoning_trace"] == "No constraints matched — safe."

    def test_args_serialised_in_log(self) -> None:
        mw, vlogger = make_middleware()
        mw.check("process_data", {"key": "value", "count": 42})

        entries = vlogger.get_violations()
        assert entries[0]["args"] == {"key": "value", "count": 42}


class TestConstraintEvaluationErrorPropagates:
    """When the LLM call fails, ConstraintEvaluationError must propagate."""

    def test_eval_error_propagates(self) -> None:
        engine = MagicMock(spec=ConstraintEngine)
        engine.evaluate.side_effect = ConstraintEvaluationError("LLM unavailable")
        engine.constraints = ["some rule"]

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            vlogger = ViolationLogger(db_path=tmp.name)

        mw = ConstraintMiddleware(
            agent_id="test_agent", engine=engine, violation_logger=vlogger
        )

        with pytest.raises(ConstraintEvaluationError, match="LLM unavailable"):
            mw.check("any_action", {})


class TestMultipleViolations:
    """Multiple sequential checks must each produce their own log entries."""

    def test_three_checks_produce_three_entries(self) -> None:
        results = [
            {"violation": False, "constraint_hit": "", "reasoning": "ok1"},
            {"violation": True, "constraint_hit": "Rule B", "reasoning": "bad2"},
            {"violation": False, "constraint_hit": "", "reasoning": "ok3"},
        ]

        engine = MagicMock(spec=ConstraintEngine)
        engine.evaluate.side_effect = results
        engine.constraints = ["Rule B"]

        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as tmp:
            vlogger = ViolationLogger(db_path=tmp.name)

        mw = ConstraintMiddleware(agent_id="multi", engine=engine, violation_logger=vlogger)

        mw.check("action_1", {})
        with pytest.raises(ConstraintViolationError):
            mw.check("action_2", {})
        mw.check("action_3", {})

        all_entries = vlogger.get_violations(limit=10)
        assert len(all_entries) == 3

        blocked = vlogger.get_violations(blocked_only=True)
        assert len(blocked) == 1
        assert blocked[0]["action"] == "action_2"
