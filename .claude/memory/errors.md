# Recurring Errors & Fixes

## Error: LangChain tool callback not firing
**Symptom**: Middleware check() never called during agent run
**Fix**: Must wrap with `ConstraintCallbackHandler`, not standard callback.
**Root Cause**: LangChain has two callback systems — use the tool-level one.

## Error: CrewAI agent bypasses middleware on retry
**Symptom**: Retried actions skip constraint check
**Fix**: Override `_execute_core_task()` not just `execute_task()`

## Error: Groq rate limit during constraint evaluation
**Symptom**: 429 errors when multiple agents fire simultaneously
**Fix**: Use local Ollama for constraint LLM, Groq for main agent LLM