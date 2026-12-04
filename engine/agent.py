#!/usr/bin/env python3
"""Multi-provider (Groq/Gemini/OpenRouter free tier) autonomous agent with
scope-gated HTTP tools. Falls back across providers automatically on 429s,
5xx errors, and bad keys — see engine/providers.py for the fallback chain.

Read-only by default (GET/HEAD). Under allow_intrusive=True, POST/PUT/PATCH
are also exposed — needed for auth-bypass, IDOR-write, CSRF-token, and
GraphQL-mutation testing, which cannot be proven with GET alone. DELETE is
NEVER exposed through this tool, in either mode: a destructive PoC requires
explicit human approval outside the autonomous loop, not a single CLI flag
set once at launch.
"""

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

READ_METHODS = ("GET", "HEAD")
INTRUSIVE_METHODS = ("POST", "PUT", "PATCH")
MAX_BODY_BYTES = 100_000
ALLOWED_CONTENT_TYPES = ("application/json", "application/x-www-form-urlencoded")

# Separate from MAX_BODY_BYTES (the outgoing request-body cap above) and from
# the 50000-byte network-read cap below (which only bounds socket reads).
# This caps how much of an HTTP RESPONSE body gets embedded in the
# tool-result message added to conversation history. Confirmed live: a
# single Juice Shop endpoint returned 69KB in one response -- roughly
# 17000+ tokens once decoded, more than double Groq's entire 8000 TPM
# budget from one tool result alone, triggering HTTP 413 on the next turn.
MAX_BODY_CHARS_FOR_LLM = 6000


# Reserved so the note appended below never pushes the total past
# MAX_BODY_CHARS_FOR_LLM. ~75 chars covers the note text plus up to
# 11-digit numbers on both sides; _http_request only ever feeds this
# text already capped at 50000 chars by its own network-read cap, so
# this margin is generous in practice.
_TRUNCATION_NOTE_BUDGET = 100


def _truncate_body_for_llm(text):
    """Cap response-body text before it enters conversation history. The
    total output (kept text + note) never exceeds MAX_BODY_CHARS_FOR_LLM --
    an earlier version appended the note on top of a full-length cap, which
    could make a barely-over-the-cap input's \"truncated\" output longer than
    the input itself. Returns (possibly-truncated text, whether truncation
    happened)."""
    if len(text) <= MAX_BODY_CHARS_FOR_LLM:
        return text, False
    keep = max(0, MAX_BODY_CHARS_FOR_LLM - _TRUNCATION_NOTE_BUDGET)
    note = (f"\n... [truncated for context budget: showing first {keep} of "
            f"{len(text)} chars]")
    return text[:keep] + note, True


# Separate from MAX_BODY_CHARS_FOR_LLM (caps ONE response body at creation
# time). This caps the TOTAL size of the conversation sent on each API
# call. Confirmed live: several per-turn-capped tool results, plus the
# system prompt, _roe() text, task text, and tool schema, can still sum
# past Groq's entire 8000 TPM budget by turn 2-3 of a conversation, even
# though no single message exceeds its own cap. ~4 chars/token (same
# heuristic used throughout this project, e.g. _roe()'s ~174-token
# estimate). 20000 chars leaves headroom under 8000 tokens for the tool
# schema and the model's own completion. Tuned for Groq specifically (the
# tightest of the three budgets); shrinking the payload never hurts Gemini
# or OpenRouter even if their own limits differ.
MAX_CONVERSATION_CHARS_FOR_BUDGET = 20_000
KEEP_RECENT_TOOL_RESULTS_FULL = 1
MIN_COMPACTABLE_CONTENT_CHARS = 300


def _message_size(message):
    """Approximate serialized size of one message, for budget accounting."""
    return len(json.dumps(message, ensure_ascii=False))


def _compact_tool_result_content(content):
    """Shrink one tool-result message's content to a short summary,
    preserving url/method/status if present so the model isn\'t flying
    completely blind about what that turn did."""
    try:
        parsed = json.loads(content)
    except (TypeError, ValueError):
        parsed = None
    note = {"note": f"[compacted for context budget -- original was {len(content)} chars]"}
    if isinstance(parsed, dict):
        for key in ("url", "method", "status"):
            if key in parsed:
                note[key] = parsed[key]
    return json.dumps(note, ensure_ascii=False)


def _compact_conversation_for_budget(messages, max_chars=MAX_CONVERSATION_CHARS_FOR_BUDGET):
    """
    Keep the conversation\'s total serialized size under max_chars by
    shrinking OLDER tool-result messages\' content, oldest first, stopping
    as soon as the budget is met. Never touches system/user/assistant
    messages, and never touches the content of the most recent
    KEEP_RECENT_TOOL_RESULTS_FULL tool results -- those are what the model
    is actively reasoning about right now. Best-effort: if nothing left is
    legitimately compactable, the result can still exceed max_chars.

    Returns a NEW list (does not mutate the input or the caller\'s own
    growing history) -- only the outgoing API payload is shrunk; run_agent
    still keeps the full, uncompacted conversation for its own bookkeeping.
    """
    total = sum(_message_size(m) for m in messages)
    if total <= max_chars:
        return messages

    tool_indices = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    compactable = (tool_indices[:-KEEP_RECENT_TOOL_RESULTS_FULL]
                   if KEEP_RECENT_TOOL_RESULTS_FULL else tool_indices)

    result = list(messages)
    for i in compactable:
        if total <= max_chars:
            break
        original = result[i]
        content = original.get("content", "")
        if not isinstance(content, str) or len(content) <= MIN_COMPACTABLE_CONTENT_CHARS:
            continue
        new_message = dict(original)
        new_message["content"] = _compact_tool_result_content(content)
        total -= (_message_size(original) - _message_size(new_message))
        result[i] = new_message

    return result


def _build_http_tool(allow_intrusive):
    """Build the http_request tool schema. The LLM only ever sees the methods
    actually available this run — it can't attempt or waste a turn on a
    method that isn't offered."""
    methods = list(READ_METHODS) + (list(INTRUSIVE_METHODS) if allow_intrusive else [])

    description = (
        "Send one HTTP request to an authorized in-scope URL. "
        f"Allowed methods this run: {', '.join(methods)}. "
        "DELETE is never available through this tool, regardless of mode — "
        "a destructive proof-of-concept requires explicit human approval "
        "outside this autonomous loop. Redirects are not followed."
    )

    properties = {
        "url": {"type": "string", "description": "Full HTTP or HTTPS URL"},
        "method": {"type": "string", "enum": methods},
    }

    if allow_intrusive:
        properties["body"] = {
            "type": "string",
            "description": (
                "Request body for POST/PUT/PATCH, as a raw string (e.g. a JSON "
                "object or a urlencoded form string). Omit for requests with no "
                f"body. Capped at {MAX_BODY_BYTES} bytes."
            ),
        }
        properties["content_type"] = {
            "type": "string",
            "enum": list(ALLOWED_CONTENT_TYPES),
            "description": "Content-Type for body. Defaults to application/json if body is set.",
        }

    return {
        "type": "function",
        "function": {
            "name": "http_request",
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": ["url", "method"],
                "additionalProperties": False,
            },
        },
    }


# Backward-compatible default: read-only tool schema, for anything that
# might still import HTTP_TOOL directly instead of building one per-run.
HTTP_TOOL = _build_http_tool(allow_intrusive=False)


def _http_request(args, scope, allow_intrusive=False, timeout=15):
    """Execute an HTTP request after deterministic scope validation.

    GET/HEAD are always available. POST/PUT/PATCH are available only when
    allow_intrusive=True. DELETE is rejected unconditionally — see module
    docstring."""
    url = args.get("url", "")
    method = str(args.get("method", "")).upper()

    if method == "DELETE":
        return {
            "error": "DELETE is never permitted through this tool, in any mode. "
                     "A destructive proof-of-concept requires explicit human "
                     "approval outside this autonomous loop."
        }

    allowed_methods = set(READ_METHODS) | (set(INTRUSIVE_METHODS) if allow_intrusive else set())
    if method not in allowed_methods:
        if method in INTRUSIVE_METHODS and not allow_intrusive:
            return {"error": f"{method} requires intrusive mode, which is not enabled for "
                              f"this run. Only {', '.join(READ_METHODS)} are permitted."}
        return {"error": f"Unsupported or unknown method: {method}"}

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

    # The model is only ever offered url/method/body/content_type (see
    # _build_http_tool) -- but a model can still emit extra arguments
    # outside the declared schema (observed live: a fabricated "headers"
    # key, apparently an attempt to forge an Authorization header to probe
    # around a 401/403). Reject that explicitly rather than silently
    # ignoring or accepting it: this tool never sends caller-supplied
    # headers, full stop.
    unexpected = set(args) - {"url", "method", "body", "content_type"}
    if unexpected:
        return {"error": f"Unsupported argument(s): {', '.join(sorted(unexpected))}. "
                          f"This tool only accepts url, method, body, and content_type -- "
                          f"it never sends caller-supplied headers."}

    body_bytes = None
    content_type = None
    if method in INTRUSIVE_METHODS:
        raw_body = args.get("body")
        # A model can emit body:null explicitly (observed live) instead of
        # omitting the key entirely -- Groq's strict schema validator
        # rejects that before it even reaches us, so this null check is
        # for defense in depth / other callers, not something we've seen
        # pass through from Groq itself.
        if raw_body is not None:
            if not isinstance(raw_body, str):
                return {"error": "body must be a string"}
            body_bytes = raw_body.encode("utf-8")
            if len(body_bytes) > MAX_BODY_BYTES:
                return {"error": f"Request body exceeds the {MAX_BODY_BYTES}-byte cap"}
            content_type = args.get("content_type") or "application/json"
            if content_type not in ALLOWED_CONTENT_TYPES:
                return {"error": f"Unsupported content_type: {content_type}. "
                                  f"Allowed: {', '.join(ALLOWED_CONTENT_TYPES)}"}

    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    req_headers = {"User-Agent": "Claude-BugHunter/MultiProvider"}
    if body_bytes is not None:
        req_headers["Content-Type"] = content_type

    request = urllib.request.Request(
        url,
        data=body_bytes,
        method=method,
        headers=req_headers,
    )
    opener = urllib.request.build_opener(NoRedirect)

    try:
        try:
            response = opener.open(request, timeout=timeout)
            status = response.status
            headers = dict(response.headers.items())
            body = response.read(50001) if method in ("GET", "POST", "PUT", "PATCH") else b""
            response.close()
        except urllib.error.HTTPError as error:
            status = error.code
            headers = dict(error.headers.items()) if error.headers else {}
            body = error.read(50001) if method in ("GET", "POST", "PUT", "PATCH") else b""
            error.close()

        # Avoid returning cookie values to the model.
        safe_headers = {
            k: ("[REDACTED]" if k.lower() in
                ("set-cookie", "authorization", "proxy-authorization") else v)
            for k, v in headers.items()
        }

        network_truncated = len(body) > 50000
        text = body[:50000].decode("utf-8", errors="replace")
        text, llm_truncated = _truncate_body_for_llm(text)

        return {
            "url": url,
            "method": method,
            "status": status,
            "headers": safe_headers,
            "body": text,
            "truncated": network_truncated or llm_truncated,
            "redirect_note": (
                "Redirect was NOT followed. Check Location manually and "
                "only request it if it is in scope."
            ) if 300 <= status < 400 else None,
        }

    except Exception as error:
        return {"error": f"HTTP request failed: {type(error).__name__}: {error}"}


def run_agent(task, skills_on=False, model=None, max_turns=40,
              timeout=600, scope=None, allow_intrusive=False):
    """Run an autonomous tool-calling loop across the provider fallback chain
    (Groq -> Gemini -> OpenRouter free tier; see engine/providers.py).

    skills_on is retained for compatibility with existing callers.
    model is also retained for compatibility but is currently unused: which
    model answers a given call is decided by the provider chain, not by the
    caller.
    allow_intrusive: when True, exposes POST/PUT/PATCH in addition to GET/HEAD
    (needed for auth-bypass, IDOR-write, CSRF-token, and mutation testing).
    DELETE is never exposed, in either mode.
    """
    started = time.monotonic()

    http_tool = _build_http_tool(allow_intrusive)

    intrusive_note = (
        "POST, PUT, and PATCH are also available for this authorized "
        "engagement, in addition to GET and HEAD. Use them only to demonstrate "
        "the specific finding the task asks about, with the minimal payload "
        "needed to prove it — never to explore destructively. DELETE is never "
        "available under any circumstances; a destructive proof-of-concept "
        "requires explicit human approval outside this tool."
        if allow_intrusive else
        "Only GET and HEAD are available this run (read-only mode)."
    )

    messages = [
        {
            "role": "system",
            "content": (
                "You are an autonomous security testing agent. Follow the "
                "user's task and rules of engagement. Use the provided HTTP "
                "tool for network requests; never claim a request was made "
                "unless the tool returned its result. http_request is the "
                "ONLY tool available -- never call a tool by any other name "
                "(including a tool literally named 'json' or similar), even "
                "to format your final answer; write your final answer as "
                "plain text content instead. "
                f"{intrusive_note} "
                "Never attempt to bypass scope restrictions. "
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
                outgoing_messages = _compact_conversation_for_budget(messages)
                api_result = _provider_client.call(outgoing_messages, tools=[http_tool], deadline=abs_deadline)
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
                        result = _http_request(args, scope, allow_intrusive=allow_intrusive)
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
