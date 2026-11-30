"""
Provider abstraction layer for the zero-cost AI Red Team agent.
Handles: multiple free LLM providers, automatic fallback, rate-limit tracking
from live response headers, and exponential backoff on 429/5xx.
"""

import os
import re
import time
import json
import logging
from dataclasses import dataclass, field
from typing import Optional

import requests

from budget import BudgetTracker

logger = logging.getLogger("providers")


@dataclass
class ProviderConfig:
    name: str
    base_url: str          # e.g. https://api.groq.com/openai/v1
    api_key_env: str       # env var name holding the key
    model: str
    # Fallback limits used only if the provider sends no rate-limit headers
    fallback_rpm: int = 10
    fallback_rpd: int = 100


# Ordered by priority: first = primary, tried first every time.
PROVIDERS = [
    ProviderConfig(
        name="groq",
        base_url="https://api.groq.com/openai/v1",
        api_key_env="GROQ_API_KEY",
        model="openai/gpt-oss-120b",
        fallback_rpm=30,
        fallback_rpd=900,
    ),
    ProviderConfig(
        name="gemini",
        base_url="https://generativelanguage.googleapis.com/v1beta/openai",
        api_key_env="GEMINI_API_KEY",
        model="gemini-3.8-flash",
        fallback_rpm=10,
        fallback_rpd=200,
    ),
    ProviderConfig(
        name="openrouter",
        base_url="https://openrouter.ai/api/v1",
        api_key_env="OPENROUTER_API_KEY",
        model="nvidia/nemotron-3-ultra-550b-a55b:free",
        fallback_rpm=20,
        fallback_rpd=50,
    ),
]


class ProviderExhausted(Exception):
    """Raised when every provider is rate-limited or failing."""
    pass


def _parse_rate_limit_headers(headers: dict) -> dict:
    """
    Extract whatever rate-limit info a provider gives us.
    Groq uses x-ratelimit-*. Others may use different names or none at all.
    Returns a dict of normalized fields we care about, missing keys are fine.
    """
    info = {}
    h = {k.lower(): v for k, v in headers.items()}

    if "x-ratelimit-remaining-requests" in h:
        info["remaining_requests"] = int(h["x-ratelimit-remaining-requests"])
    if "x-ratelimit-remaining-tokens" in h:
        info["remaining_tokens"] = int(h["x-ratelimit-remaining-tokens"])
    if "x-ratelimit-reset-requests" in h:
        info["reset_requests_raw"] = h["x-ratelimit-reset-requests"]
    if "x-ratelimit-reset-tokens" in h:
        info["reset_tokens_raw"] = h["x-ratelimit-reset-tokens"]

    return info


# Fields that are pure provider-internal scratch content: no provider needs
# them echoed back to continue a conversation, and Groq's strict schema
# rejects reasoning_details outright when it appears in replayed history
# ("property 'reasoning_details' is unsupported") — confirmed via a live
# repro. Stripped for every provider, unconditionally.
_ALWAYS_STRIP_KEYS = ("reasoning", "reasoning_details")


def _strip_none_values(d: dict) -> dict:
    """Remove keys whose value is explicit JSON null. Most providers treat
    an omitted nullable field (e.g. content, when a message is tool-calls-
    only) and an explicit null as equivalent, but Gemini's OpenAI-compatible
    shim does not: it rejects content:null / refusal:null from replayed
    history with HTTP 400 "Value is not a string: null" — confirmed via a
    live repro. Omitting the key entirely is accepted everywhere, so that's
    the universal safe form."""
    return {k: v for k, v in d.items() if v is not None}


def _strip_provider_noise(message: dict, preserve_extra_content: bool = False) -> dict:
    """
    Normalize a provider's raw response message into a form safe to store in
    conversation history and later replay to ANY provider — including a
    different one than whichever produced it, via fallback. Two classes of
    provider-specific noise, both confirmed via live 400s during a real
    multi-provider fallback run:

      - reasoning / reasoning_details (OpenRouter-origin messages carry
        these): rejected by Groq's strict schema when replayed.
      - explicit null-valued fields like content/refusal (OpenRouter-origin
        messages carry these too): rejected by Gemini's shim when replayed.

    Both are always stripped, for every provider.

    extra_content (which carries Gemini's thought_signature) is the one
    field preserved conditionally: Gemini's API requires every function-call
    turn in the ENTIRE conversation history to carry a thought_signature
    once a Gemini-produced tool call appears anywhere in it, and only Gemini
    can produce one. So it's kept on Gemini-origin messages
    (preserve_extra_content=True) and stripped for everyone else, where it
    is pure overhead with no functional meaning.
    """
    cleaned = dict(message)
    for key in _ALWAYS_STRIP_KEYS:
        cleaned.pop(key, None)
    cleaned = _strip_none_values(cleaned)

    if not preserve_extra_content:
        cleaned.pop("extra_content", None)

    if cleaned.get("tool_calls"):
        new_calls = []
        for call in cleaned["tool_calls"]:
            c = dict(call)
            if not preserve_extra_content:
                c.pop("extra_content", None)
            new_calls.append(c)
        cleaned["tool_calls"] = new_calls

    return cleaned


def _history_has_non_gemini_tool_call(messages: list) -> bool:
    """
    True if any assistant message with tool_calls in the given history
    lacks a preserved extra_content/thought_signature marker — i.e. it did
    not originate from Gemini.

    Relies on one invariant: extra_content is preserved ONLY on Gemini-
    origin messages (see _strip_provider_noise / _call_one), so its presence
    on a tool-call message, after stripping, is exactly equivalent to
    "Gemini produced this call."

    Gemini requires EVERY function-call turn in the whole conversation to
    carry a thought_signature (confirmed via a live repro: "Function call is
    missing a thought_signature... position 2"), and only Gemini itself can
    produce one — there is no way to retroactively attach a signature to a
    Groq- or OpenRouter-origin tool call. So once this returns True, Gemini
    can never again be a valid fallback for this specific conversation;
    callers should stop offering it rather than spend an attempt that's
    guaranteed to fail.
    """
    for msg in messages:
        if msg.get("role") != "assistant" or not msg.get("tool_calls"):
            continue
        has_gemini_signature = any(call.get("extra_content") for call in msg["tool_calls"])
        if not has_gemini_signature:
            return True
    return False


class ProviderClient:
    def __init__(self, providers=None, budget_tracker=None):
        self.providers = providers or PROVIDERS
        # in-memory cooldowns: provider_name -> unix_timestamp until which we skip it
        self._cooldowns = {}
        # persistent daily/per-minute request counters, survives restarts
        self.budget = budget_tracker or BudgetTracker()

    def _is_cooling_down(self, name: str) -> bool:
        until = self._cooldowns.get(name, 0)
        return time.time() < until

    def _set_cooldown(self, name: str, seconds: float):
        self._cooldowns[name] = time.time() + seconds
        logger.warning(f"[{name}] cooling down for {seconds:.1f}s")

    def call(self, messages: list, tools: Optional[list] = None,
             max_retries_per_provider: int = 2, deadline: Optional[float] = None) -> dict:
        """
        Try each provider in priority order. Returns the raw `message` dict
        from the first successful response (role, content, tool_calls).
        Raises ProviderExhausted if every provider fails.

        deadline: optional time.time()-style unix timestamp. If set, no sleep
        (retry backoff, cooldown wait) will push execution past this point —
        instead ProviderExhausted is raised immediately. Keeps run_agent()'s
        outer timeout honest even when multiple providers fail in sequence.
        """
        last_error = None
        gemini_unusable = _history_has_non_gemini_tool_call(messages)

        def _time_left():
            if deadline is None:
                return None
            return deadline - time.time()

        for provider in self.providers:
            left = _time_left()
            if left is not None and left <= 0:
                raise ProviderExhausted(f"Deadline reached before trying {provider.name}. Last error: {last_error}")

            if provider.name == "gemini" and gemini_unusable:
                logger.info(f"[{provider.name}] skipped (history already contains a non-Gemini "
                            f"function call; Gemini requires every function-call turn to carry "
                            f"a thought_signature, which only Gemini itself can produce)")
                continue

            if self._is_cooling_down(provider.name):
                logger.info(f"[{provider.name}] skipped (cooling down)")
                continue

            if not self.budget.can_call(provider.name, provider.fallback_rpd, provider.fallback_rpm):
                logger.info(f"[{provider.name}] skipped (daily/per-minute budget exhausted)")
                continue

            api_key = os.environ.get(provider.api_key_env)
            if not api_key:
                logger.warning(f"[{provider.name}] no API key set, skipping")
                continue

            for attempt in range(max_retries_per_provider):
                try:
                    result = self._call_one(provider, api_key, messages, tools)
                    self.budget.record(provider.name)
                    return result  # success
                except requests.exceptions.HTTPError as e:
                    status = e.response.status_code if e.response is not None else None

                    if status == 429:
                        # rate limited — back off this provider, try next provider now
                        rl = _parse_rate_limit_headers(dict(e.response.headers)) if e.response is not None else {}
                        cooldown = 20 if not rl else 15
                        self._set_cooldown(provider.name, cooldown)
                        last_error = e
                        break  # stop retrying this provider, move to next

                    elif status and 500 <= status < 600:
                        # transient server error — exponential backoff, retry same provider
                        wait = (2 ** attempt) + 0.5
                        left = _time_left()
                        if left is not None and left <= wait:
                            last_error = e
                            raise ProviderExhausted(f"Deadline reached during {provider.name} 5xx backoff. Last error: {last_error}")
                        logger.warning(f"[{provider.name}] {status} error, retrying in {wait}s")
                        time.sleep(wait)
                        last_error = e
                        continue

                    else:
                        # 4xx other than 429 — likely bad request/model, don't retry this provider.
                        # "400 Client Error: Bad Request for url: ..." alone never says WHICH
                        # field the API rejected — capture the response body too.
                        body_snippet = ""
                        if e.response is not None:
                            try:
                                body_snippet = e.response.text[:500]
                            except Exception:
                                pass
                        logger.error(f"[{provider.name}] HTTP {status}: {e} | body: {body_snippet}")
                        last_error = e
                        break

                except requests.exceptions.RequestException as e:
                    # network error — short backoff, retry
                    wait = (2 ** attempt) + 0.5
                    left = _time_left()
                    if left is not None and left <= wait:
                        last_error = e
                        raise ProviderExhausted(f"Deadline reached during {provider.name} network-error backoff. Last error: {last_error}")
                    logger.warning(f"[{provider.name}] network error, retrying in {wait}s: {e}")
                    time.sleep(wait)
                    last_error = e
                    continue

        raise ProviderExhausted(f"All providers exhausted. Last error: {last_error}")

    def _call_one(self, provider: ProviderConfig, api_key: str,
                   messages: list, tools: Optional[list]) -> dict:
        url = f"{provider.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": provider.model,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools

        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()

        data = resp.json()
        message = data["choices"][0]["message"]
        message = _strip_provider_noise(message, preserve_extra_content=(provider.name == "gemini"))

        rl = _parse_rate_limit_headers(dict(resp.headers))
        if rl:
            logger.debug(f"[{provider.name}] rate limit info: {rl}")

        logger.info(f"[{provider.name}] OK (model={provider.model})")
        return {
            "provider": provider.name,
            "model": provider.model,
            "message": message,
            "rate_limit": rl,
            "raw_usage": data.get("usage", {}),
        }


if __name__ == "__main__":
    # Standalone smoke test — run this file directly to verify the whole
    # fallback chain works, with no dependency on agent.py or engine.py.
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    client = ProviderClient()
    tools = [{
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    }]

    print("\n--- Test 1: plain message, no tools ---")
    result = client.call([{"role": "user", "content": "Reply with exactly: smoke-test-ok"}])
    print(json.dumps(result, indent=2))

    print("\n--- Test 2: tool-calling ---")
    result = client.call(
        [{"role": "user", "content": "What is the weather in Rabat?"}],
        tools=tools,
    )
    print(json.dumps(result, indent=2))
