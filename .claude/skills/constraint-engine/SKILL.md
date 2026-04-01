---
name: constraint-engine
description: "Use when implementing or modifying the core constraint checking pipeline, middleware layer, or violation logging system."
---

# Constraint Engine Skill

## When to use this skill
When implementing or modifying the core constraint checking pipeline,
middleware layer, or violation logging system.

## Architecture
```
Agent Action → ConstraintMiddleware.check() → LLM Eval → Block/Allow
                                                        ↓
                                              ViolationLogger.log()
```

## Key Files
- `middleware.py` — intercept layer, entry point
- `constraint_engine.py` — LLM-based rule evaluator
- `violation_logger.py` — SQLite structured logging
- `api.py` — FastAPI endpoints

## Gotchas (Claude's Known Failure Points)
- DO NOT use `agent.run()` directly — always go through `ConstraintMiddleware`
- CrewAI's `Task` object needs patching at `_execute_core_task`, not `execute_task`
- LangChain callbacks: use `on_tool_start` hook, not `on_action` 
- Violation log must include `reasoning_trace` field — never log just the outcome
- Groq free tier = 30 req/min — use Ollama for constraint eval in loops

## Scripts
Run tests: `pytest tests/ -v`
Start API: `uvicorn api:app --reload`
Test constraint: `python test_constraint.py --action "delete file" --rule "never delete files"`

---

