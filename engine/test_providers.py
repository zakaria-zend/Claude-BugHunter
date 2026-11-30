import sys
import unittest

sys.path.insert(0, "engine")

from providers import _strip_provider_noise, _history_has_non_gemini_tool_call


class StripProviderNoiseTests(unittest.TestCase):
    """
    Provider-origin fields that must never be replayed verbatim as history to
    a DIFFERENT provider, each confirmed via a live 400 during a real
    multi-provider fallback run:

      - reasoning / reasoning_details (OpenRouter-origin): Groq's strict
        schema rejects these outright.
      - explicit null-valued fields like content/refusal (OpenRouter-origin):
        Gemini's shim rejects these.
      - extra_content / thought_signature (Gemini-origin): the one field
        that must be PRESERVED, but only when the message came from Gemini
        itself.
    """

    def setUp(self):
        self.tool_call_message = {
            "role": "assistant",
            "tool_calls": [
                {
                    "id": "call_123",
                    "type": "function",
                    "function": {
                        "name": "http_request",
                        "arguments": '{"url":"http://example.com","method":"GET"}',
                    },
                    "extra_content": {"google": {"thought_signature": "abc123=="}},
                }
            ],
        }
        self.plain_message = {
            "role": "assistant",
            "content": "hi",
            "extra_content": {"google": {"thought_signature": "xyz=="}},
        }
        self.openrouter_shaped_message = {
            "role": "assistant",
            "content": None,
            "refusal": None,
            "reasoning": "thinking about it",
            "reasoning_details": [{"type": "reasoning.text", "text": "thinking about it"}],
            "tool_calls": [
                {
                    "id": "call_456",
                    "type": "function",
                    "function": {
                        "name": "http_request",
                        "arguments": '{"url":"http://example.com","method":"GET"}',
                    },
                }
            ],
        }

    def test_tool_call_extra_content_stripped_by_default(self):
        stripped = _strip_provider_noise(self.tool_call_message, preserve_extra_content=False)
        self.assertNotIn("extra_content", stripped["tool_calls"][0])

    def test_tool_call_extra_content_preserved_for_gemini(self):
        preserved = _strip_provider_noise(self.tool_call_message, preserve_extra_content=True)
        self.assertEqual(
            preserved["tool_calls"][0]["extra_content"]["google"]["thought_signature"],
            "abc123==",
        )

    def test_message_level_extra_content_stripped_by_default(self):
        stripped = _strip_provider_noise(self.plain_message, preserve_extra_content=False)
        self.assertNotIn("extra_content", stripped)

    def test_message_level_extra_content_preserved_for_gemini(self):
        preserved = _strip_provider_noise(self.plain_message, preserve_extra_content=True)
        self.assertEqual(
            preserved["extra_content"]["google"]["thought_signature"], "xyz=="
        )

    def test_default_preserve_extra_content_is_false(self):
        stripped = _strip_provider_noise(self.tool_call_message)
        self.assertNotIn("extra_content", stripped["tool_calls"][0])

    def test_reasoning_details_always_stripped(self):
        stripped = _strip_provider_noise(self.openrouter_shaped_message, preserve_extra_content=False)
        self.assertNotIn("reasoning", stripped)
        self.assertNotIn("reasoning_details", stripped)

    def test_reasoning_details_stripped_even_when_preserving_extra_content(self):
        """preserve_extra_content is specifically about extra_content/
        thought_signature — it must not let reasoning_details through too."""
        stripped = _strip_provider_noise(self.openrouter_shaped_message, preserve_extra_content=True)
        self.assertNotIn("reasoning", stripped)
        self.assertNotIn("reasoning_details", stripped)

    def test_null_valued_fields_stripped(self):
        stripped = _strip_provider_noise(self.openrouter_shaped_message, preserve_extra_content=False)
        self.assertNotIn("content", stripped)
        self.assertNotIn("refusal", stripped)

    def test_non_null_content_is_preserved(self):
        """Only explicit None is stripped — a real, even falsy-looking,
        value must survive."""
        msg = {"role": "assistant", "content": ""}
        stripped = _strip_provider_noise(msg, preserve_extra_content=False)
        self.assertIn("content", stripped)
        self.assertEqual(stripped["content"], "")


class HistoryHasNonGeminiToolCallTests(unittest.TestCase):
    """
    Gemini requires EVERY function-call turn in the whole conversation to
    carry a thought_signature, and only Gemini can produce one. Once a
    non-Gemini tool call appears anywhere in history, Gemini can never
    again be offered as a fallback for that conversation.
    """

    def test_empty_history_is_fine(self):
        self.assertFalse(_history_has_non_gemini_tool_call([]))

    def test_user_only_history_is_fine(self):
        messages = [{"role": "user", "content": "hello"}]
        self.assertFalse(_history_has_non_gemini_tool_call(messages))

    def test_gemini_only_tool_call_is_fine(self):
        messages = [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "1", "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                    "extra_content": {"google": {"thought_signature": "sig"}},
                }],
            },
        ]
        self.assertFalse(_history_has_non_gemini_tool_call(messages))

    def test_non_gemini_tool_call_flags_history(self):
        messages = [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "1", "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }],
            },
        ]
        self.assertTrue(_history_has_non_gemini_tool_call(messages))

    def test_mixed_history_gemini_first_then_other_still_flags(self):
        """Gemini answering turn 1 doesn't help if a later turn came from
        somewhere else — EVERY turn needs the signature."""
        messages = [
            {"role": "user", "content": "hello"},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "1", "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                    "extra_content": {"google": {"thought_signature": "sig"}},
                }],
            },
            {"role": "tool", "tool_call_id": "1", "content": "{}"},
            {
                "role": "assistant",
                "tool_calls": [{
                    "id": "2", "type": "function",
                    "function": {"name": "f", "arguments": "{}"},
                }],
            },
        ]
        self.assertTrue(_history_has_non_gemini_tool_call(messages))

    def test_plain_text_assistant_messages_are_ignored(self):
        messages = [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "just chatting, no tools"},
        ]
        self.assertFalse(_history_has_non_gemini_tool_call(messages))


if __name__ == "__main__":
    unittest.main()
