"""
CrewAI Adapter — patches ConstraintMiddleware into CrewAI task execution.

Patches `_execute_core_task` on the Agent class (NOT `execute_task`).
See errors.md: retried actions bypass `execute_task` but always go through
`_execute_core_task`, which is why we patch the lower-level method.

Usage:
    from crewai_adapter import patch_crewai_agent
    from middleware import ConstraintMiddleware

    mw = ConstraintMiddleware(agent_id="crew_agent")
    mw.add_constraint("Never push to main branch")

    patch_crewai_agent(agent_instance, middleware=mw)
    # agent.kickoff() now routes tool calls through ConstraintMiddleware
"""

from __future__ import annotations

import json
import logging
from typing import Any

from middleware import ConstraintMiddleware, ConstraintViolationError

logger = logging.getLogger(__name__)


class CrewAIConstraintPatch:
    """
    Wraps a CrewAI Agent's `_execute_core_task` to intercept tool invocations.

    The original method is preserved and called only after the constraint check
    passes. If a violation is detected, execution is halted before any tool runs.
    """

    def __init__(self, agent: Any, middleware: ConstraintMiddleware) -> None:
        """
        Args:
            agent: A CrewAI Agent instance to patch.
            middleware: Configured ConstraintMiddleware to route through.
        """
        self.middleware = middleware
        self._agent = agent
        self._original_execute_core_task = agent._execute_core_task
        agent._execute_core_task = self._patched_execute_core_task

        logger.info(
            json.dumps({
                "event": "crewai_agent_patched",
                "agent_id": middleware.agent_id,
                "agent_class": type(agent).__name__,
            })
        )

    def _patched_execute_core_task(
        self,
        task: Any,
        context: str | None = None,
        tools: list[Any] | None = None,
    ) -> Any:
        """
        Replacement for CrewAI Agent._execute_core_task.

        Extracts the proposed tool name and arguments from the task before
        delegating to the original method. Raises on violation.

        Args:
            task: CrewAI Task object.
            context: Optional context string passed by the crew.
            tools: Optional tool list override.

        Returns:
            Whatever the original _execute_core_task returns.

        Raises:
            ConstraintViolationError: If the task action violates a constraint.
        """
        action, args = self._extract_action(task)

        logger.info(
            json.dumps({
                "event": "crewai_task_intercept",
                "action": action,
                "agent_id": self.middleware.agent_id,
            })
        )

        # Raises ConstraintViolationError if blocked; logs either way
        self.middleware.check(action=action, args=args)

        return self._original_execute_core_task(task, context=context, tools=tools)

    @staticmethod
    def _extract_action(task: Any) -> tuple[str, dict[str, Any]]:
        """
        Extract action name and args from a CrewAI Task object.

        CrewAI Task objects carry a `description` string and optional `tools`.
        We use the description as the action identifier and expose any task
        attributes as the args dict.

        Args:
            task: CrewAI Task instance.

        Returns:
            Tuple of (action_name, args_dict).
        """
        action = getattr(task, "description", "unknown_task")
        # Expose the task's public attributes as args for the constraint engine
        args: dict[str, Any] = {}
        for attr in ("description", "expected_output", "context", "tools"):
            val = getattr(task, attr, None)
            if val is not None:
                args[attr] = str(val) if not isinstance(val, (str, int, float, bool)) else val
        return action, args

    def unpatch(self) -> None:
        """Restore the original _execute_core_task method on the agent."""
        self._agent._execute_core_task = self._original_execute_core_task
        logger.info(
            json.dumps({
                "event": "crewai_agent_unpatched",
                "agent_id": self.middleware.agent_id,
            })
        )


def patch_crewai_agent(agent: Any, middleware: ConstraintMiddleware) -> CrewAIConstraintPatch:
    """
    Convenience function to patch a CrewAI Agent with constraint enforcement.

    Args:
        agent: CrewAI Agent instance.
        middleware: Configured ConstraintMiddleware.

    Returns:
        CrewAIConstraintPatch instance (call .unpatch() to remove).
    """
    return CrewAIConstraintPatch(agent=agent, middleware=middleware)
