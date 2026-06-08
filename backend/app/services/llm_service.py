"""
Phase 4: LLM Service using OpenAI-compatible 9Router client.
"""

from __future__ import annotations

import openai
from app.core.config import settings


class LLMService:
    def __init__(self) -> None:
        """
        Initialize the OpenAI-compatible client.
        Raises ValueError if NINEROUTER_API_KEY is missing.
        """
        if not settings.NINEROUTER_API_KEY:
            raise ValueError(
                "NINEROUTER_API_KEY is missing or empty. Please set it in your environment or .env file."
            )
        
        self.client = openai.OpenAI(
            base_url=settings.NINEROUTER_BASE_URL,
            api_key=settings.NINEROUTER_API_KEY,
        )

    def generate(self, prompt: str) -> str:
        """
        Generate a text response given a prompt using 9Router / OpenAI-compatible endpoint.
        """
        response = self.client.chat.completions.create(
            model=settings.NINEROUTER_MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=settings.LLM_TEMPERATURE,
        )
        if not response.choices:
            return ""
        return response.choices[0].message.content or ""