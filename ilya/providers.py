from __future__ import annotations

import logging
from typing import Optional

try:
    import requests
except Exception:  # pragma: no cover - optional dependency
    requests = None

from .config import AppConfig

LOGGER = logging.getLogger(__name__)


class GroundedLLMClient:
    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def enabled(self) -> bool:
        if requests is None:
            return False
        if self.config.llm_provider == "groq" and self.config.groq_api_key:
            return True
        if self.config.llm_provider == "openai" and self.config.openai_api_key:
            return True
        return False

    def generate(self, *, query: str, language: str, profile_text: str, grounded_facts: str) -> Optional[str]:
        if not self.enabled():
            return None

        system_message = (
            "You are Ilya, a student assistant for Al-Quds University. "
            "Answer only from the grounded university facts that were provided. "
            "Do not invent policies, thresholds, documents, dates, or program rules. "
            "If something is unclear in the facts, say that clearly. "
            "Be concise, student-friendly, and answer in the user's language."
        )
        user_message = (
            f"Language: {language}\n\n"
            f"Student context:\n{profile_text or '(none)'}\n\n"
            f"Grounded university facts:\n{grounded_facts}\n\n"
            f"Question:\n{query}\n\n"
            "Write a short answer. Keep it grounded."
        )

        headers = {"Content-Type": "application/json"}
        if self.config.llm_provider == "groq":
            headers["Authorization"] = f"Bearer {self.config.groq_api_key}"
            url = f"{self.config.groq_base_url.rstrip('/')}/chat/completions"
        else:
            headers["Authorization"] = f"Bearer {self.config.openai_api_key}"
            url = f"{self.config.openai_base_url.rstrip('/')}/chat/completions"

        payload = {
            "model": self.config.llm_model,
            "messages": [
                {"role": "system", "content": system_message},
                {"role": "user", "content": user_message},
            ],
            "temperature": 0.1,
            "max_tokens": 350,
        }

        try:
            response = requests.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.config.llm_timeout_seconds,
            )
            response.raise_for_status()
            data = response.json()
            content = data["choices"][0]["message"]["content"].strip()
            return content or None
        except Exception as exc:
            LOGGER.warning("Grounded LLM request failed for provider=%s model=%s: %s", self.config.llm_provider, self.config.llm_model, exc)
            return None
