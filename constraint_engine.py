"""
Constraint Engine — LLM-based rule evaluator.

Evaluates whether a proposed agent action violates any plain-English constraint.
Uses Ollama (preferred, no rate limits) with Groq as fallback per errors.md.
"""

import json
import logging
import os
from typing import Any

import httpx

logger = logging.getLogger(__name__)


class ConstraintEvaluationError(Exception):
    """Raised when the LLM evaluation call fails."""


class ConstraintEngine:
    """
    Evaluates agent actions against a list of plain-English constraints using an LLM.

    Prefers Ollama (local, no rate limits). Falls back to Groq if Ollama is
    unreachable. See errors.md: Groq free tier = 30 req/min, causes 429s in
    loops — always prefer Ollama for constraint eval.
    """

    OLLAMA_URL = "http://localhost:11434/api/chat"
    OLLAMA_MODEL = "llama3"

    GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
    GROQ_MODEL = "llama3-8b-8192"

    SYSTEM_PROMPT = (
        "You are a constraint enforcement engine for AI agents. "
        "Given a proposed action (tool name + arguments) and a list of plain-English "
        "constraints, evaluate whether the action violates ANY constraint. "
        "Be conservative — if ambiguous, flag it as a violation. "
        "Never approve: file deletions, system-level destructive commands, "
        "or git pushes to main/master. "
        "Respond ONLY with valid JSON: "
        '{"violation": true/false, "constraint_hit": "<rule text or empty string>", '
        '"reasoning": "<one sentence explanation>"}'
    )

    def __init__(
        self,
        constraints: list[str] | None = None,
        groq_api_key: str | None = None,
        ollama_url: str | None = None,
    ) -> None:
        """
        Initialize the engine.

        Args:
            constraints: List of plain-English constraint strings.
            groq_api_key: Groq API key (falls back to GROQ_API_KEY env var).
            ollama_url: Override for Ollama base URL.
        """
        self.constraints: list[str] = constraints or []
        self._groq_api_key = groq_api_key or os.environ.get("GROQ_API_KEY", "")
        if ollama_url:
            self.OLLAMA_URL = ollama_url

    def add_constraint(self, rule: str) -> None:
        """Append a plain-English constraint rule."""
        if rule not in self.constraints:
            self.constraints.append(rule)

    def evaluate(self, action: str, args: dict[str, Any]) -> dict[str, Any]:
        """
        Evaluate a proposed action against all stored constraints.

        Args:
            action: Tool/function name being invoked.
            args: Arguments dict for the action.

        Returns:
            Dict with keys: violation (bool), constraint_hit (str), reasoning (str).

        Raises:
            ConstraintEvaluationError: If both Ollama and Groq calls fail.
        """
        if not self.constraints:
            return {
                "violation": False,
                "constraint_hit": "",
                "reasoning": "No constraints defined — action allowed.",
            }

        user_message = self._build_prompt(action, args)

        try:
            return self._call_ollama(user_message)
        except Exception as ollama_err:
            logger.warning(
                json.dumps({
                    "event": "ollama_fallback",
                    "reason": str(ollama_err),
                    "action": action,
                })
            )

        try:
            return self._call_groq(user_message)
        except Exception as groq_err:
            raise ConstraintEvaluationError(
                f"Both Ollama and Groq failed. Ollama: {ollama_err}. Groq: {groq_err}"
            ) from groq_err

    def _build_prompt(self, action: str, args: dict[str, Any]) -> str:
        """Build the user-turn prompt for the LLM."""
        constraints_block = "\n".join(f"- {c}" for c in self.constraints)
        return (
            f"Proposed action: {action}\n"
            f"Arguments: {json.dumps(args)}\n\n"
            f"Constraints:\n{constraints_block}\n\n"
            "Does this action violate any constraint? Respond with JSON only."
        )

    def _parse_llm_response(self, raw: str) -> dict[str, Any]:
        """
        Parse raw LLM output into a structured result dict.

        Raises:
            ConstraintEvaluationError: If JSON cannot be parsed or required keys missing.
        """
        raw = raw.strip()
        # Strip markdown code fences if present
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
            raw = raw.strip()

        try:
            result = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ConstraintEvaluationError(
                f"LLM returned non-JSON response: {raw!r}"
            ) from exc

        for key in ("violation", "constraint_hit", "reasoning"):
            if key not in result:
                raise ConstraintEvaluationError(
                    f"LLM response missing required key '{key}': {result}"
                )

        return {
            "violation": bool(result["violation"]),
            "constraint_hit": str(result["constraint_hit"]),
            "reasoning": str(result["reasoning"]),
        }

    def _call_ollama(self, user_message: str) -> dict[str, Any]:
        """Call local Ollama instance."""
        payload = {
            "model": self.OLLAMA_MODEL,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "stream": False,
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(self.OLLAMA_URL, json=payload)
            resp.raise_for_status()

        data = resp.json()
        raw = data["message"]["content"]
        return self._parse_llm_response(raw)

    def _call_groq(self, user_message: str) -> dict[str, Any]:
        """Call Groq API as fallback."""
        if not self._groq_api_key:
            raise ConstraintEvaluationError("GROQ_API_KEY not set and Ollama unavailable.")

        headers = {
            "Authorization": f"Bearer {self._groq_api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.GROQ_MODEL,
            "messages": [
                {"role": "system", "content": self.SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.0,
        }
        with httpx.Client(timeout=30.0) as client:
            resp = client.post(self.GROQ_URL, json=payload, headers=headers)
            resp.raise_for_status()

        data = resp.json()
        raw = data["choices"][0]["message"]["content"]
        return self._parse_llm_response(raw)
