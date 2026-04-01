"""
LangChain Adapter — hooks ConstraintMiddleware into LangChain tool calls.

Uses the `on_tool_start` callback (NOT `on_action`). See errors.md:
LangChain has two callback systems; the tool-level one fires reliably.
Wrap your agent with ConstraintCallbackHandler to activate enforcement.

Usage:
    from langchain_adapter import ConstraintCallbackHandler
    from middleware import ConstraintMiddleware

    mw = ConstraintMiddleware(agent_id="lc_agent")
    mw.add_constraint("Never delete files without confirmation")

    handler = ConstraintCallbackHandler(middleware=mw)
    agent.run("...", callbacks=[handler])
"""

from __future__ import annotations

import json
import logging
from typing import Any, Union
from uuid import UUID

from langchain_core.callbacks.base import BaseCallbackHandler

from middleware import ConstraintMiddleware, ConstraintViolationError

logger = logging.getLogger(__name__)


class ConstraintCallbackHandler(BaseCallbackHandler):
    """
    LangChain callback that routes every tool invocation through ConstraintMiddleware.

    Registered via the `callbacks` argument on an agent run. The handler fires
    `on_tool_start` before the tool executes, allowing the middleware to block
    violations before any side-effects occur.
    """

    raise_error = True  # re-raise ConstraintViolationError by default

    def __init__(self, middleware: ConstraintMiddleware) -> None:
        """
        Args:
            middleware: Configured ConstraintMiddleware instance to route through.
        """
        super().__init__()
        self.middleware = middleware

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        inputs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Intercept tool start — evaluate constraints before execution.

        Args:
            serialized: LangChain tool descriptor dict (contains 'name').
            input_str: Raw string input to the tool.
            inputs: Parsed keyword arguments (may be None for older LangChain).

        Raises:
            ConstraintViolationError: If the action violates a constraint.
        """
        tool_name: str = serialized.get("name", "unknown_tool")

        # Normalise args: prefer the parsed dict; fall back to raw string
        if inputs:
            args = inputs
        else:
            try:
                args = json.loads(input_str)
                if not isinstance(args, dict):
                    args = {"input": args}
            except (json.JSONDecodeError, TypeError):
                args = {"input": input_str}

        logger.info(
            json.dumps({
                "event": "langchain_tool_intercept",
                "tool": tool_name,
                "agent_id": self.middleware.agent_id,
            })
        )

        # This raises ConstraintViolationError if blocked; logs either way
        self.middleware.check(action=tool_name, args=args)

    def on_tool_error(
        self,
        error: Union[Exception, KeyboardInterrupt],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        """Log tool errors (constraint violations appear here in some LangChain versions)."""
        if isinstance(error, ConstraintViolationError):
            logger.warning(
                json.dumps({
                    "event": "langchain_tool_blocked",
                    "action": error.action,
                    "constraint_hit": error.constraint_hit,
                })
            )
