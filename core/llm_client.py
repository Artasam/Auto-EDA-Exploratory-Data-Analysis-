"""
Groq LLM Client — wraps Groq API with retry, fallback model, and structured output helpers.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Dict, List, Optional

try:
    import httpx as _httpx
    _HAS_HTTPX = True
except ImportError:
    import urllib.request as _urllib_req
    import urllib.error as _urllib_err
    _HAS_HTTPX = False
from dotenv import load_dotenv

load_dotenv()

from core.logger import AgentLogger

logger = AgentLogger("LLMClient")

GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "openai/gpt-oss-120b",
        fallback_model: str = "llama-3.3-70b-versatile",
        temperature: float = 0.1,
        max_tokens: int = 4096,
        timeout: int = 60,
        max_retries: int = 3,
    ):
        self.api_key = api_key or os.getenv("GROQ_API_KEY", "")
        self.model = model
        self.fallback_model = fallback_model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout
        self.max_retries = max_retries

        if not self.api_key:
            logger.warning("GROQ_API_KEY not set — LLM calls will be skipped / mocked")

    # ------------------------------------------------------------------
    # Core completion
    # ------------------------------------------------------------------

    def complete(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
        model_override: Optional[str] = None,
        json_mode: bool = False,
    ) -> str:
        if not self.api_key:
            return self._mock_response(messages)

        # Try primary model first, then immediately fall back on 429 or after exhausting retries
        models_to_try = [model_override or self.model]
        if (model_override or self.model) != self.fallback_model:
            models_to_try.append(self.fallback_model)

        for model_idx, current_model in enumerate(models_to_try):
            payload = self._build_payload(messages, system_prompt, current_model, json_mode)
            retries = self.max_retries if model_idx == 0 else 2  # fewer retries on fallback

            for attempt in range(retries):
                try:
                    response = self._post(payload)
                    if model_idx > 0 and attempt == 0:
                        logger.info(f"Using fallback model: {current_model}")
                    return response["choices"][0]["message"]["content"]
                except Exception as exc:
                    exc_str = str(exc)
                    is_rate_limit = "429" in exc_str
                    is_last_attempt = attempt == retries - 1

                    logger.warning(f"LLM attempt {attempt+1} failed ({current_model}): {exc_str[:120]}")

                    if is_rate_limit and model_idx == 0:
                        # On 429 from primary model, switch to fallback immediately after first fail
                        if attempt >= 1:
                            logger.info(f"Rate limit on primary — switching to fallback: {self.fallback_model}")
                            break  # break inner loop, outer loop tries fallback

                    if not is_last_attempt:
                        wait = min(2 ** attempt, 8)  # cap at 8s
                        time.sleep(wait)

        return ""

    def complete_json(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str] = None,
    ) -> Dict[str, Any]:
        raw = self.complete(messages, system_prompt=system_prompt, json_mode=True)
        return self._safe_parse_json(raw)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_payload(
        self,
        messages: List[Dict[str, str]],
        system_prompt: Optional[str],
        model: str,
        json_mode: bool,
    ) -> Dict[str, Any]:
        full_messages = []
        if system_prompt:
            full_messages.append({"role": "system", "content": system_prompt})
        full_messages.extend(messages)

        payload: Dict[str, Any] = {
            "model": model,
            "messages": full_messages,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        return payload

    def _post(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        if _HAS_HTTPX:
            with _httpx.Client(timeout=self.timeout) as client:
                resp = client.post(
                    GROQ_API_URL,
                    headers={
                        "Authorization": f"Bearer {self.api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                )
                resp.raise_for_status()
                return resp.json()
        else:
            data = json.dumps(payload).encode("utf-8")
            req = _urllib_req.Request(
                GROQ_API_URL,
                data=data,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                method="POST",
            )
            with _urllib_req.urlopen(req, timeout=self.timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

    @staticmethod
    def _safe_parse_json(text: str) -> Dict[str, Any]:
        # Strip markdown fences
        text = re.sub(r"```(?:json)?", "", text).strip().rstrip("`").strip()
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            # Try to extract first JSON object
            match = re.search(r"\{.*\}", text, re.DOTALL)
            if match:
                try:
                    return json.loads(match.group())
                except Exception:
                    pass
        return {"raw_response": text}

    @staticmethod
    def _mock_response(messages: List[Dict[str, str]]) -> str:
        return json.dumps({
            "note": "Mock response — GROQ_API_KEY not configured",
            "last_user_message": messages[-1]["content"][:200] if messages else "",
        })