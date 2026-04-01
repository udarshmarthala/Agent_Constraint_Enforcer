"""
FastAPI application — REST interface for the Agent Constraint Enforcer.

Endpoints:
    POST /constraints       — add a plain-English constraint rule
    GET  /violations        — retrieve the violation log
    POST /check             — manually test an action against current constraints

Start with: uvicorn api:app --reload
"""

import json
import logging
from typing import Any

from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from constraint_engine import ConstraintEngine, ConstraintEvaluationError
from middleware import ConstraintMiddleware
from violation_logger import ViolationLogger, ViolationLoggerError

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)

# ── Shared state ──────────────────────────────────────────────────────────────
# Single engine + logger shared across all API requests.
# For multi-process deployments, replace with a persistent store.
_engine = ConstraintEngine()
_vlogger = ViolationLogger()
_middleware = ConstraintMiddleware(
    agent_id="api",
    engine=_engine,
    violation_logger=_vlogger,
)

app = FastAPI(
    title="Agent Constraint Enforcer",
    description="Middleware that intercepts agent actions and blocks constraint violations.",
    version="1.0.0",
)


# ── Request / Response schemas ────────────────────────────────────────────────

class AddConstraintRequest(BaseModel):
    """Body for POST /constraints."""

    rule: str = Field(
        ...,
        min_length=1,
        description="Plain-English constraint rule, e.g. 'Never delete files'.",
        examples=["Never delete files without user confirmation"],
    )


class AddConstraintResponse(BaseModel):
    """Response for POST /constraints."""

    rule: str
    total_constraints: int


class CheckActionRequest(BaseModel):
    """Body for POST /check."""

    action: str = Field(
        ...,
        min_length=1,
        description="Tool/function name being proposed.",
        examples=["delete_file"],
    )
    args: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments for the action.",
        examples=[{"path": "/etc/passwd"}],
    )
    agent_id: str = Field(
        default="api_tester",
        description="Agent identifier for the audit log.",
    )


class CheckActionResponse(BaseModel):
    """Response for POST /check."""

    action: str
    violation: bool
    constraint_hit: str
    reasoning: str
    blocked: bool


class ViolationEntry(BaseModel):
    """A single row from the violations log."""

    id: int
    timestamp: str
    agent_id: str
    action: str
    args: dict[str, Any]
    constraint_violated: str
    reasoning_trace: str
    blocked: bool


# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.post("/constraints", response_model=AddConstraintResponse, status_code=201)
def add_constraint(body: AddConstraintRequest) -> AddConstraintResponse:
    """
    Add a plain-English constraint rule to the active engine.

    The rule is applied immediately to all subsequent /check calls and agent
    actions routed through the shared middleware instance.
    """
    _engine.add_constraint(body.rule)
    logger.info(
        json.dumps({
            "event": "constraint_added",
            "rule": body.rule,
            "total": len(_engine.constraints),
        })
    )
    return AddConstraintResponse(
        rule=body.rule,
        total_constraints=len(_engine.constraints),
    )


@app.get("/violations", response_model=list[ViolationEntry])
def get_violations(
    blocked_only: bool = Query(False, description="Return only blocked actions."),
    limit: int = Query(100, ge=1, le=1000, description="Max rows to return."),
    offset: int = Query(0, ge=0, description="Pagination offset."),
) -> list[ViolationEntry]:
    """
    Retrieve constraint evaluation log entries.

    Returns both violations and clean passes by default.
    Use `blocked_only=true` to see only blocked actions.
    """
    try:
        rows = _vlogger.get_violations(
            blocked_only=blocked_only, limit=limit, offset=offset
        )
    except ViolationLoggerError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return [ViolationEntry(**row) for row in rows]


@app.post("/check", response_model=CheckActionResponse)
def check_action(body: CheckActionRequest) -> CheckActionResponse:
    """
    Manually test an action against the current constraint set.

    Returns the evaluation result. If the action would be blocked, the response
    has `blocked=true` and includes the reasoning trace — the action is NOT
    actually executed (this endpoint is for testing only).
    """
    # Use a per-request middleware view so we don't mutate the global agent_id
    request_middleware = ConstraintMiddleware(
        agent_id=body.agent_id,
        engine=_engine,
        violation_logger=_vlogger,
    )

    try:
        result = request_middleware.check(action=body.action, args=body.args)
        return CheckActionResponse(
            action=body.action,
            violation=False,
            constraint_hit=result["constraint_hit"],
            reasoning=result["reasoning"],
            blocked=False,
        )
    except ConstraintEvaluationError as exc:
        raise HTTPException(status_code=502, detail=f"LLM evaluation failed: {exc}") from exc
    except Exception as exc:
        # ConstraintViolationError — action would be blocked; return info, don't 500
        violation_info = getattr(exc, "__dict__", {})
        return CheckActionResponse(
            action=body.action,
            violation=True,
            constraint_hit=violation_info.get("constraint_hit", ""),
            reasoning=violation_info.get("reasoning", str(exc)),
            blocked=True,
        )


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check."""
    return {"status": "ok"}
