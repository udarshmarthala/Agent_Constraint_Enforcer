# Architecture Decisions Log

## ADR-001: Middleware Intercept Pattern
**Decision**: Use pre-execution hook pattern, not post-execution.
**Reason**: Must BLOCK before execution, not log after damage is done.
**Impact**: All agent tool calls pass through `ConstraintMiddleware.check()` first.

## ADR-002: Plain-English Constraints
**Decision**: Constraints stored as natural language strings, evaluated by LLM.
**Reason**: Technical rules (regex, AST) miss semantic violations.
**Trade-off**: Adds one LLM call per agent action (~100ms latency).

## ADR-003: Violation Trace Schema
**Decision**: Log (timestamp, agent_id, action, constraint_violated,
              reasoning_trace, blocked=True/False)
**Reason**: Need pinpoint failure step, not just "violation occurred".

## ADR-004: Ollama-first, Groq-fallback in ConstraintEngine
**Decision**: Try Ollama locally first; fall back to Groq if Ollama unreachable.
**Reason**: Groq free tier = 30 req/min; loops with multiple agents cause 429s.
**Impact**: `constraint_engine.py` calls `_call_ollama` then `_call_groq`.

## ADR-005: All log entries (violations AND allows) persisted
**Decision**: Both blocked and clean passes are written to SQLite.
**Reason**: Full audit trail needed; `blocked_only` query param filters if needed.

## ADR-006: LangChain adapter uses on_tool_start, not on_action
**Decision**: ConstraintCallbackHandler overrides `on_tool_start`.
**Reason**: per errors.md — `on_action` does not fire reliably for all tool types.

## ADR-007: CrewAI adapter patches _execute_core_task, not execute_task
**Decision**: CrewAIConstraintPatch wraps the lower-level method.
**Reason**: per errors.md — retried actions skip `execute_task`.