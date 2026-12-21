"""Unified LLM client supporting Gemini Flash (primary) and Groq (backup) with rate-limit retries."""

from __future__ import annotations

import json
import re
import time
from typing import Any, Protocol

from src.config import Settings

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*([\s\S]*?)\s*```", re.IGNORECASE)
_RETRY_AFTER_RE = re.compile(r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)", re.IGNORECASE)


class LLMClient(Protocol):
    """Protocol for JSON-returning LLM calls (simplifies unit testing)."""

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]: ...


def parse_json_response(raw_text: str) -> dict[str, Any]:
    """Extract and parse a JSON object from an LLM text response."""
    cleaned = raw_text.strip()
    fence_match = _JSON_FENCE_RE.search(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    try:
        data = json.loads(cleaned)
        return data if isinstance(data, dict) else {"items": data}
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            return json.loads(cleaned[start : end + 1])
        raise


class GeminiAndGroqClient:
    """Calls Gemini via `google-genai`, with automatic retry and fallback to Groq."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._gemini_client = None
        self._groq_client = None
        self._gemini_daily_exhausted = False
        self._gemini_unavailable: set[str] = set()
        self._groq_tpd_exhausted: set[str] = set()

    def _call_gemini(self, system_prompt: str, user_prompt: str, *, model_name: str | None = None) -> str:
        if not self.settings.gemini_api_key:
            raise ValueError("GEMINI_API_KEY is not set in .env or environment.")
        if self._gemini_client is None:
            from google import genai

            self._gemini_client = genai.Client(api_key=self.settings.gemini_api_key)

        from google.genai import types

        thinking_lvl = self.settings.gemini_thinking_level.strip().upper()
        config_kwargs: dict[str, Any] = {
            "system_instruction": system_prompt,
            "response_mime_type": "application/json",
            "temperature": 0.0,
        }
        if thinking_lvl in {"MINIMAL", "LOW", "MEDIUM", "HIGH"}:
            config_kwargs["thinking_config"] = types.ThinkingConfig(thinking_level=thinking_lvl)

        response = self._gemini_client.models.generate_content(
            model=model_name or self.settings.gemini_model,
            contents=user_prompt,
            config=types.GenerateContentConfig(**config_kwargs),
        )
        return response.text or "{}"

    def _call_groq(self, system_prompt: str, user_prompt: str) -> str:
        if not self.settings.groq_api_key:
            raise ValueError("GROQ_API_KEY is not set in .env or environment.")
        from groq import Groq

        if self._groq_client is None:
            self._groq_client = Groq(api_key=self.settings.groq_api_key, timeout=45.0, max_retries=0)

        models_to_try = [self.settings.groq_model]
        for backup in ("openai/gpt-oss-20b", "openai/gpt-oss-safeguard-20b", "qwen/qwen3.8-27b"):
            if backup not in models_to_try:
                models_to_try.append(backup)
        models_to_try = [m for m in models_to_try if m not in self._groq_tpd_exhausted] or models_to_try

        last_groq_err: Exception | None = None
        for groq_model in models_to_try:
            use_json_mode = True
            for attempt in range(4):
                try:
                    kwargs: dict[str, Any] = {
                        "model": groq_model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.0,
                    }
                    if use_json_mode:
                        kwargs["response_format"] = {"type": "json_object"}
                    if "qwen3.8" in groq_model.lower():
                        kwargs["max_tokens"] = 900
                    completion = self._groq_client.chat.completions.create(**kwargs)
                    finish_reason = getattr(completion.choices[0], "finish_reason", None)
                    content = completion.choices[0].message.content or "{}"
                    if finish_reason == "length":
                        raise ValueError(f"Truncated JSON response (finish_reason=length) from {groq_model}")
                    # Validate parseability before accepting so empty/malformed triggers retry/fallback
                    parse_json_response(content)
                    return content
                except Exception as exc:
                    last_groq_err = exc
                    msg = str(exc).lower()
                    if (
                        "json_validate_failed" in msg
                        or "jsondecodeerror" in type(exc).__name__.lower()
                        or "truncated json" in msg
                    ):
                        if use_json_mode and "truncated json" not in msg:
                            use_json_mode = False
                            continue
                        print(f"[LLM rotated] {groq_model} failed/truncated JSON; trying backup model.", flush=True)
                        break
                    if "tokens per day" in msg or "tpd" in msg or "model_not_found" in msg or "404" in msg:
                        self._groq_tpd_exhausted.add(groq_model)
                        print(f"[LLM rotated] {groq_model} unavailable/TPD exhausted; trying backup model.", flush=True)
                        break
                    if "413" in msg or "request too large" in msg or "reduce max_tokens" in msg:
                        print(f"[LLM rotated] {groq_model} request-size limit hit; trying backup model.", flush=True)
                        break
                    if "429" in msg or "rate_limit" in msg:
                        m = _RETRY_AFTER_RE.search(str(exc))
                        if m:
                            val = float(m.group(1))
                            wait_s = (val / 1000.0 if m.group(2).lower() == "ms" else val) + 1.5
                        else:
                            wait_s = 12 * (attempt + 1)
                        capped = min(wait_s, 48.0)
                        if attempt < 3:
                            print(f"[LLM backoff] {groq_model} rate-limited; sleeping {capped:.1f}s (attempt {attempt + 1}/3)", flush=True)
                            time.sleep(capped)
                            continue
                        print(f"[LLM rotated] {groq_model} rate-limited after retries; trying backup model.", flush=True)
                        break
                    if (
                        "connection" in msg
                        or "timeout" in msg
                        or "timed out" in msg
                        or "10054" in msg
                        or "apiconnectionerror" in type(exc).__name__.lower()
                    ):
                        if attempt < 3:
                            print(f"[LLM retry] {groq_model} transient connection error; retrying in 2s ({attempt + 1}/3)", flush=True)
                            self._groq_client = Groq(api_key=self.settings.groq_api_key, timeout=45.0, max_retries=0)
                            time.sleep(2.0)
                            continue
                    raise
        if last_groq_err is not None:
            raise last_groq_err
        return "{}"

    def generate_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any]:
        provider = self.settings.llm_provider.lower()
        if provider == "groq":
            return parse_json_response(self._call_groq(system_prompt, user_prompt))

        last_err: Exception | None = None
        if not self._gemini_daily_exhausted:
            gem_models = [self.settings.gemini_model]
            for backup in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-flash-latest"):
                if backup not in gem_models:
                    gem_models.append(backup)
            gem_models = [m for m in gem_models if m not in self._gemini_unavailable]
            if not gem_models:
                self._gemini_daily_exhausted = True

            for gem_model in gem_models:
                for attempt in range(2):
                    try:
                        return parse_json_response(
                            self._call_gemini(system_prompt, user_prompt, model_name=gem_model)
                        )
                    except Exception as exc:
                        last_err = exc
                        msg = str(exc).lower()
                        if "requestsperday" in msg or "perday" in msg or "404" in msg or "not_found" in msg:
                            self._gemini_unavailable.add(gem_model)
                            print(f"[LLM rotated] {gem_model} unavailable/quota exhausted; trying next Gemini model.", flush=True)
                            break
                        if "503" in msg or "unavailable" in msg:
                            if attempt == 0:
                                time.sleep(4)
                                continue
                            print(f"[LLM rotated] {gem_model} 503 spike; trying next Gemini model.", flush=True)
                            break
                        if "429" in msg or "resource_exhausted" in msg:
                            time.sleep(5 * (attempt + 1))
                            continue
                        break

        if self.settings.groq_api_key:
            if last_err is not None:
                print(
                    f"[LLM fallback -> Groq] Gemini error: {type(last_err).__name__}: {str(last_err)[:120]}",
                    flush=True,
                )
            return parse_json_response(self._call_groq(system_prompt, user_prompt))
        raise last_err  # type: ignore[misc]
