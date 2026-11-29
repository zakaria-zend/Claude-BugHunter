#!/usr/bin/env python3
"""Multi-provider (Groq/Gemini/OpenRouter free tier) autonomous agent with
scope-gated HTTP tools. Falls back across providers automatically on 429s,
5xx errors, and bad keys — see engine/providers.py for the fallback chain."""

import json
import re
import time
import urllib.error
import urllib.request
from urllib.parse import urlparse

from providers import ProviderClient, ProviderExhausted

# Module-level singleton: reuses cooldown/backoff state across calls within
# one engine run, so a provider that 429s once stays skipped for a while
# instead of being retried on every single turn.
_provider_client = ProviderClient()

HTTP_TOOL = {
    "type": "function",
    "function": {
        "name": "http_request",
        "description": (
            "Send one read-only HTTP request to an authorized in-scope URL. "
            "Only GET and HEAD are supported. Redirects are not followed."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full HTTP or HTTPS URL"},
                "method": {
                    "type": "string",
                    "enum": ["GET", "HEAD"]
                }
            },
            "required": ["url", "method"],
            "additionalProperties": False
        }
    }
}


def _http_request(args, scope, timeout=15):
    """Execute a strictly read-only request after deterministic scope validation."""
    url = args.get("url", "")
    method = str(args.get("method", "")).upper()

    if method not in ("GET", "HEAD"):
        return {"error": "Only GET and HEAD are permitted"}

    if not isinstance(url, str) or not url:
        return {"error": "Missing URL"}

    try:
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return {"error": "Only valid HTTP/HTTPS URLs are permitted"}
        if parsed.username is not None or parsed.password is not None:
            return {"error": "URLs containing credentials are rejected"}
    except ValueError:
        return {"error": "Malformed URL"}

    if scope is None:
        return {"error": "HTTP tool disabled: no scope object provided"}

    reason = scope.reject_reason(url)
    if reason:
        return {"error": f"Scope blocked request: {reason}"}

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    request = urllib.request.Request(
        url,
        method=method,
        headers={"User-Agent": "Claude-BugHunter/MultiProvider"},
    )
    opener = urllib.request.build_opener(NoRedirect)

    try:
        try:
            response = opener.open(request, timeout=timeout)
            status = response.status
            headers = dict(response.headers.items())
            body = response.read(50001) if method == "GET" else b""
            response.close()
        except urllib.error.HTTPError as error:
            status = error.code
            headers = dict(error.headers.items()) if error.headers else {}
            body = error.read(50001) if method == "GET" else b""
            error.close()

        # Avoid returning cookie values to the model.
        safe_headers = {
            k: ("[REDACTED]" if k.lower() in
                ("set-cookie", "authorization", "proxy-authorization") else v)
            for k, v in headers.items()
        }

        truncated = len(body) > 50000
        text = body[:50000].decode("utf-8", errors="replace")

        return {
            "url": url,
            "method": method,
            "status": status,
            "headers": safe_headers,
            "body": text,
            "truncated": truncated,
            "redirect_note": (
                "Redirect was NOT followed. Check Location manually and "
                "only request it if it is in scope."
            ) if 300 <= status < 400 else None,
        }

    except Exception as error:
        return {"error": f"HTTP request failed: {type(error).__name__}: {error}"}


def run_agent(task, skills_on=False, model=None, max_turns=40,
              timeout=600, scope=None):
    """Run an autonomous tool-calling loop across the provider fallback chain
    (Groq -> Gemini -> OpenRouter free tier; see engine/providers.py).

    skills_on is retained for compatibility with existing callers.
    model is also retained for compatibility but is currently unused: which
    model answers a given call is decided by the provider chain, not by the
    caller. (A per-call override can be reintroduced later if a real need
    comes up.)
    """
    started = time.monotonic()

    messages = [
        {
            "role": "system",
            "content": (
                "You are an autonomous security testing agent. Follow the "
                "user's task and rules of engagement. Use the provided HTTP "
                "tool for network requests; never claim a request was made "
                "unless the tool returned its result. Only GET and HEAD are "
                "available. Never attempt to bypass scope restrictions. "
                "When finished, return the requested structured JSON verdict."
            ),
        },
        {"role": "user", "content": task},
    ]

    total_cost = 0.0
    tool_calls_made = 0

    try:
        for turn in range(max(1, int(max_turns))):
            remaining = timeout - (time.monotonic() - started)
            if remaining <= 0:
                return {
                    "result": "", "error": "timeout",
                    "cost_usd": total_cost,
                    "duration_s": round(time.monotonic() - started, 1),
                    "num_turns": turn,
                }

            try:
                abs_deadline = time.time() + remaining
                api_result = _provider_client.call(messages, tools=[HTTP_TOOL], deadline=abs_deadline)
            except ProviderExhausted as error:
                return {
                    "result": "", "error": f"all-providers-exhausted:{error}",
                    "cost_usd": total_cost,
                    "duration_s": round(time.monotonic() - started, 1),
                    "num_turns": turn + 1,
                }

            usage = api_result.get("raw_usage") or {}
            cost = usage.get("cost")
            if isinstance(cost, (int, float)):
                total_cost += cost

            message = api_result.get("message") or {}
            calls = message.get("tool_calls") or []

            if not calls:
                content = message.get("content") or ""
                if not isinstance(content, str):
                    content = json.dumps(content, ensure_ascii=False)
                return {
                    "result": content,
                    "model": api_result.get("model"),
                    "provider": api_result.get("provider"),
                    "cost_usd": total_cost,
                    "num_turns": turn + 1,
                    "tool_calls": tool_calls_made,
                    "error": None,
                    "duration_s": round(time.monotonic() - started, 1),
                }

            messages.append(message)

            for call in calls:
                function = call.get("function") or {}
                name = function.get("name")
                call_id = call.get("id", "")
                if name != "http_request":
                    result = {"error": "Unknown tool"}
                else:
                    try:
                        args = json.loads(function.get("arguments") or "{}")
                        result = _http_request(args, scope)
                    except (ValueError, TypeError):
                        result = {"error": "Invalid tool arguments"}

                tool_calls_made += 1
                messages.append({
                    "role": "tool",
                    "tool_call_id": call_id,
                    "content": json.dumps(result, ensure_ascii=False),
                })

        return {
            "result": "", "error": "max-turns",
            "cost_usd": total_cost,
            "num_turns": max_turns,
            "tool_calls": tool_calls_made,
            "duration_s": round(time.monotonic() - started, 1),
        }

    except Exception as error:
        return {
            "result": "", "error": f"agent-error:{type(error).__name__}: {error}",
            "cost_usd": total_cost,
            "duration_s": round(time.monotonic() - started, 1),
        }


def extract_json(text):
    """Pull the last valid JSON array/object out of an agent reply."""
    if not text:
        return None

    blocks = re.findall(r"```(?:json\s*|\s*)(.*?)```", text, re.S)
    for block in reversed(blocks):
        try:
            value = json.loads(block.strip())
        except json.JSONDecodeError:
            continue
        if isinstance(value, (dict, list)):
            return value

    dec = json.JSONDecoder()
    last = None
    i = 0
    while i < len(text):
        if text[i] in "[{":
            try:
                value, end = dec.raw_decode(text, i)
            except (ValueError, RecursionError):
                break
            if isinstance(value, (dict, list)):
                last = value
            i = end
        else:
            i += 1
    return last


if __name__ == "__main__":
    assert extract_json('blah ```json\n[{"a":1}]\n``` end') == [{"a": 1}]
    assert extract_json('text {"x": "y"} more') == {"x": "y"}
    assert extract_json("no json here") is None
    print("agent.py extractor self-test: PASS")
