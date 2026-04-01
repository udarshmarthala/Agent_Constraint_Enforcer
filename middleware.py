"""
Constraint Middleware — pre-execution intercept layer.

All agent tool calls must pass through ConstraintMiddleware.check() BEFORE
execution (ADR-001: pre-execution hook pattern, not post-execution).
"""

import json
import logging
from typing import Any

from constraint_engine import ConstraintEngine, ConstraintEvaluationError
from violation_logger import ViolationLogger

logger = logging.getLogger(__name__)


class ConstraintViolationError(Exception):
    """Raised when an agent action is blocked by a constraint."""

    def __init__(self, action: str, constraint_hit: str, reasoning: str) -> None:
        """
        Args:
            action: The blocked action name.
            constraint_hit: The constraint text that was triggered.
            reasoning: LLM reasoning trace for the violation.
        """
        self.action = action
        self.constraint_hit = constraint_hit
        self.reasoning = reasoning
        super().__init__(
            f"Action '{action}' blocked — violated constraint: '{constraint_hit}'. "
            f"Reasoning: {reasoning}"
        )


class ConstraintMiddleware:
    """
    Pre-execution middleware that intercepts agent actions and blocks violations.

    Usage:
        middleware = ConstraintMiddleware(agent_id="my_agent")
        middleware.add_constraint("Never delete files without confirmation")
        result = middleware.check("delete_file", {"path": "/tmp/foo.txt"})
        # raises ConstraintViolationError if blocked
    """

    def __init__(
        self,
        agent_id: str = "default",
        engine: ConstraintEngine | None = None,
        violation_logger: ViolationLogger | None = None,
    ) -> None:
        """
        Args:
            agent_id: Identifier for the agent using this middleware.
            engine: ConstraintEngine instance (created with defaults if not provided).
            violation_logger: ViolationLogger instance (created with defaults if not provided).
        """
        self.agent_id = agent_id
        self.engine = engine or ConstraintEngine()
        self.violation_logger = violation_logger or ViolationLogger()

    def add_constraint(self, rule: str) -> None:
        """Add a plain-English constraint rule to the engine."""
        self.engine.add_constraint(rule)

    def check(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        """
        Check a proposed action against all registered constraints.

        Evaluates via LLM, logs the result, and raises if a violation is found.

        Args:
            action: Tool/function name being proposed.
            args: Arguments dict for the action.

        Returns:
            The evaluation result dict (violation=False path only).

        Raises:
            ConstraintViolationError: If a constraint is violated (action is blocked).
            ConstraintEvaluationError: If the LLM evaluation itself fails.
        """
        try:
            result = self.engine.evaluate(action, args)
        except ConstraintEvaluationError as exc:
            logger.error(
                json.dumps({
                    "event": "constraint_eval_failure",
                    "agent_id": self.agent_id,
                    "action": action,
                    "error": str(exc),
                })
            )
            raise

        blocked = result["violation"]

        self.violation_logger.log(
            agent_id=self.agent_id,
            action=action,
            args=args,
            constraint_violated=result["constraint_hit"],
            reasoning_trace=result["reasoning"],
            blocked=blocked,
        )

        if blocked:
            logger.warning(
                json.dumps({
                    "event": "action_blocked",
                    "agent_id": self.agent_id,
                    "action": action,
                    "constraint_hit": result["constraint_hit"],
                    "reasoning": result["reasoning"],
                })
            )
            raise ConstraintViolationError(
                action=action,
                constraint_hit=result["constraint_hit"],
                reasoning=result["reasoning"],
            )

        logger.info(
            json.dumps({
                "event": "action_allowed",
                "agent_id": self.agent_id,
                "action": action,
            })
        )
        return result
