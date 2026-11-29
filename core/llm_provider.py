"""Configurable LLM provider abstraction with transparent Offline Mode."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from config import AppConfig


@dataclass
class LLMCallResult:
    content: str
    mode: str  # "live_llm" | "offline_simulated"
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    error: Optional[str] = None


def estimate_cost_usd(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Rough transparent cost estimate (USD) based on common model pricing tiers."""
    m = (model or "").lower()
    if "4o-mini" in m or "mini" in m or "flash" in m:
        in_rate, out_rate = 0.15 / 1_000_000, 0.60 / 1_000_000
    elif "4o" in m or "pro" in m:
        in_rate, out_rate = 2.50 / 1_000_000, 10.00 / 1_000_000
    else:
        in_rate, out_rate = 0.50 / 1_000_000, 1.50 / 1_000_000
    return round(prompt_tokens * in_rate + completion_tokens * out_rate, 6)


class LLMProvider:
    """OpenAI-compatible LLM wrapper with safe fallback to explicit Offline Mode."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._client = None

    @property
    def is_offline(self) -> bool:
        return self.config.is_offline

    def _get_client(self):
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.base_url,
                timeout=30.0,
            )
        return self._client

    def chat(
        self,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 1000,
        json_mode: bool = False,
        model_override: Optional[str] = None,
    ) -> LLMCallResult:
        """Execute a live LLM chat completion when configured, or return explicit offline signal."""
        target_model = model_override or self.config.model
        if self.is_offline:
            return LLMCallResult(
                content="",
                mode="offline_simulated",
                model=f"offline-deterministic ({target_model})",
                error="Offline mode active (no API key configured or forced offline).",
            )

        start = time.perf_counter()
        try:
            client = self._get_client()
            kwargs: Dict[str, Any] = {
                "model": target_model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if json_mode:
                kwargs["response_format"] = {"type": "object"}
            resp = client.chat.completions.create(**kwargs)
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            text = resp.choices[0].message.content or ""
            usage = getattr(resp, "usage", None)
            p_tok = getattr(usage, "prompt_tokens", 0) or 0
            c_tok = getattr(usage, "completion_tokens", 0) or 0
            return LLMCallResult(
                content=text,
                mode="live_llm",
                model=target_model,
                prompt_tokens=p_tok,
                completion_tokens=c_tok,
                latency_ms=latency_ms,
                estimated_cost_usd=estimate_cost_usd(target_model, p_tok, c_tok),
            )
        except Exception as exc:
            latency_ms = round((time.perf_counter() - start) * 1000, 2)
            return LLMCallResult(
                content="",
                mode="offline_simulated",
                model=target_model,
                latency_ms=latency_ms,
                error=f"Live LLM call failed ({type(exc).__name__}): {exc}",
            )

    @staticmethod
    def parse_json_safely(raw_text: str) -> Optional[Dict[str, Any]]:
        """Extract a JSON object from an LLM response safely."""
        if not raw_text:
            return None
        cleaned = raw_text.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)
        try:
            parsed = json.loads(cleaned)
            return parsed if isinstance(parsed, dict) else None
        except json.JSONDecodeError:
            brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
            if brace_match:
                try:
                    parsed = json.loads(brace_match.group(1))
                    return parsed if isinstance(parsed, dict) else None
                except json.JSONDecodeError:
                    return None
            return None
