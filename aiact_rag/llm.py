"""
llm.py — Call the chat model on the vLLM server.

Uses the OpenAI-compatible /v1/chat/completions endpoint. Qwen "thinking"
output is switched off via the chat template (configurable), and any
<think>...</think> block that still comes through is removed.
"""

from __future__ import annotations

import re

from openai import OpenAI

from .config import Settings

_THINK_BLOCK = re.compile(r"<think>.*?</think>", re.DOTALL)


class LLMClient:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key,
            timeout=settings.request_timeout,
        )

    def chat(self, system_prompt: str, user_prompt: str) -> str:
        """Send one system + user message and return the answer text."""
        response = self.client.chat.completions.create(
            model=self.settings.llm_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=self.settings.llm_temperature,
            max_tokens=self.settings.llm_max_tokens,
            # vLLM-specific: passed to the Qwen chat template.
            extra_body={"chat_template_kwargs": {"enable_thinking": self.settings.llm_enable_thinking}},
        )
        text = response.choices[0].message.content or ""
        return _THINK_BLOCK.sub("", text).strip()
