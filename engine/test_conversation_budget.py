import sys
import json
import unittest

sys.path.insert(0, "engine")

from agent import (
    _compact_conversation_for_budget,
    _compact_tool_result_content,
    _message_size,
    MAX_CONVERSATION_CHARS_FOR_BUDGET,
    KEEP_RECENT_TOOL_RESULTS_FULL,
    MIN_COMPACTABLE_CONTENT_CHARS,
)


def _tool_msg(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def _assistant_tool_call(call_id, url="http://example.com"):
    return {
        "role": "assistant",
        "tool_calls": [{
            "id": call_id, "type": "function",
            "function": {"name": "http_request", "arguments": json.dumps({"url": url, "method": "GET"})},
        }],
    }


class CompactConversationForBudgetTests(unittest.TestCase):
    """
    Confirmed live: several per-turn-capped tool results plus the system
    prompt, _roe(), task text, and tool schema can still sum past Groq's
    8000 TPM budget. _compact_conversation_for_budget mitigates this by
    shrinking older tool results -- oldest first, most recent always
    protected -- before each outgoing API call.
    """

    def test_under_budget_conversation_is_unchanged(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            _assistant_tool_call("1"),
            _tool_msg("1", json.dumps({"url": "http://example.com", "status": 200, "body": "short"})),
        ]
        result = _compact_conversation_for_budget(messages)
        self.assertEqual(result, messages)

    def test_over_budget_compacts_oldest_tool_result(self):
        big = "x" * (MAX_CONVERSATION_CHARS_FOR_BUDGET + 5000)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            _assistant_tool_call("1"),
            _tool_msg("1", json.dumps({"url": "http://a.com", "status": 200, "body": big})),
            _assistant_tool_call("2"),
            _tool_msg("2", json.dumps({"url": "http://b.com", "status": 200, "body": "short recent"})),
        ]
        result = _compact_conversation_for_budget(messages)
        self.assertLess(_message_size(result[3]), _message_size(messages[3]))
        self.assertIn("compacted", result[3]["content"])

    def test_most_recent_tool_result_is_never_compacted(self):
        big = "x" * (MAX_CONVERSATION_CHARS_FOR_BUDGET + 5000)
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "task"},
            _assistant_tool_call("1"),
            _tool_msg("1", json.dumps({"url": "http://a.com", "status": 200, "body": "short"})),
            _assistant_tool_call("2"),
            _tool_msg("2", json.dumps({"url": "http://b.com", "status": 200, "body": big})),
        ]
        result = _compact_conversation_for_budget(messages)
        # protects the MOST RECENT result even though it's the oversized one here --
        # recency is what's protected, not "whichever happens to be smallest"
        self.assertEqual(result[5], messages[5])

    def test_non_tool_messages_are_never_touched(self):
        big_system = {"role": "system", "content": "x" * (MAX_CONVERSATION_CHARS_FOR_BUDGET + 5000)}
        messages = [
            big_system,
            {"role": "user", "content": "task"},
            _assistant_tool_call("1"),
            _tool_msg("1", json.dumps({"url": "http://a.com", "status": 200})),
        ]
        result = _compact_conversation_for_budget(messages)
        self.assertEqual(result[0], big_system)

    def test_small_tool_results_are_left_alone_even_when_over_budget(self):
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
        small_content = json.dumps({"url": "http://x.com", "status": 200})
        self.assertLessEqual(len(small_content), MIN_COMPACTABLE_CONTENT_CHARS)
        for i in range(200):
            messages.append(_assistant_tool_call(str(i)))
            messages.append(_tool_msg(str(i), small_content))
        result = _compact_conversation_for_budget(messages)
        tool_messages = [m for m in result if m.get("role") == "tool"]
        self.assertTrue(all("compacted" not in m["content"] for m in tool_messages))

    def test_compaction_preserves_url_status_when_present(self):
        original = json.dumps({"url": "http://a.com/path", "method": "GET", "status": 403, "body": "x" * 5000})
        compacted = _compact_tool_result_content(original)
        parsed = json.loads(compacted)
        self.assertEqual(parsed["url"], "http://a.com/path")
        self.assertEqual(parsed["status"], 403)
        self.assertIn("compacted", parsed["note"])

    def test_non_json_tool_content_does_not_crash(self):
        compacted = _compact_tool_result_content("not valid json" * 50)
        parsed = json.loads(compacted)
        self.assertIn("compacted", parsed["note"])

    def test_compacts_multiple_older_results_if_one_is_not_enough(self):
        chunk = "x" * 10000
        messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "task"}]
        for i in range(4):
            messages.append(_assistant_tool_call(str(i)))
            messages.append(_tool_msg(str(i), json.dumps({"url": f"http://{i}.com", "status": 200, "body": chunk})))
        result = _compact_conversation_for_budget(messages)
        self.assertLessEqual(sum(_message_size(m) for m in result), MAX_CONVERSATION_CHARS_FOR_BUDGET)
        tool_messages = [m for m in result if m.get("role") == "tool"]
        compacted_count = sum(1 for m in tool_messages if "compacted" in m["content"])
        self.assertGreater(compacted_count, 1)


if __name__ == "__main__":
    unittest.main()
