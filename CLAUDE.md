# Agent Constraint Enforcer — Project Rules

## What This Project Does
Middleware that intercepts LangChain/CrewAI agent actions and blocks
constraint violations before execution. Logs full reasoning traces.

## Stack
- Python 3.11+, FastAPI, LangChain, CrewAI
- LLM: Groq (free tier) or Ollama (local)
- Storage: SQLite for violation logs, ChromaDB for memory

## Hard Rules (ENFORCED — do not override)
- Never delete files without explicit user confirmation
- Never run pip install without showing the package and version first
- Never commit to main/master — always use feature branches
- All constraint violations must be logged with full reasoning trace
- Every new middleware function needs a unit test

## Code Style
- Type hints on all functions
- Docstrings required for all public methods
- Error handling: always raise custom exceptions, never silent fails
- Log format: JSON structured logging only

## Architecture Decisions
See `.claude/memory/decisions.md` before touching core files.

## Recurring Errors
See `.claude/memory/errors.md` before debugging.

## When Compacting
Always preserve: list of modified files, current failing tests,
active constraint rules, and the violation log schema.