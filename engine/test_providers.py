import sys
import unittest

sys.path.insert(0, "engine")

from providers import _strip_provider_noise


class StripProviderNoiseTests(unittest.TestCase):
    """
    Gemini attaches an opaque thought_signature inside extra_content on its
    function-call responses. This is required if that same message is later
    sent BACK to Gemini as conversation history — Gemini's API rejects a
    function call it doesn't recognize with HTTP 400 "Function call is
    missing a thought_signature in functionCall parts" (confirmed via a live
    repro against the real API). So extra_content must be preserved on
    Gemini-origin messages and stripped for every other provider, where it is
    pure overhead with no functional meaning.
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
        """Calling without the kwarg at all must strip — the safe default."""
        stripped = _strip_provider_noise(self.tool_call_message)
        self.assertNotIn("extra_content", stripped["tool_calls"][0])


if __name__ == "__main__":
    unittest.main()
