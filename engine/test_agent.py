import sys
import unittest

sys.path.insert(0, "engine")

from scope import Scope
from agent import _http_request, _truncate_body_for_llm, MAX_BODY_CHARS_FOR_LLM


class AgentHttpSafetyTests(unittest.TestCase):
    def setUp(self):
        self.scope = Scope(
            ["example.com"],
            ["admin.example.com"]
        )

    def test_out_of_scope_host_is_rejected(self):
        result = _http_request(
            {"url": "https://admin.example.com/", "method": "GET"},
            self.scope
        )
        self.assertIn("error", result)
        self.assertIn("Scope blocked", result["error"])

    def test_post_is_rejected_by_default(self):
        result = _http_request(
            {"url": "https://example.com/", "method": "POST"},
            self.scope
        )
        self.assertIn("error", result)
        self.assertIn("intrusive mode", result["error"])

    def test_missing_scope_is_rejected(self):
        result = _http_request(
            {"url": "https://example.com/", "method": "GET"},
            None
        )
        self.assertIn("error", result)

    def test_non_http_scheme_is_rejected(self):
        result = _http_request(
            {"url": "ftp://example.com/file", "method": "GET"},
            self.scope
        )
        self.assertIn("error", result)

    def test_url_credentials_are_rejected(self):
        result = _http_request(
            {"url": "https://user:password@example.com/", "method": "GET"},
            self.scope
        )
        self.assertIn("error", result)

    def test_delete_is_rejected_even_without_intrusive(self):
        result = _http_request(
            {"url": "https://example.com/", "method": "DELETE"},
            self.scope,
            allow_intrusive=False,
        )
        self.assertIn("error", result)
        self.assertIn("never permitted", result["error"])

    def test_delete_is_rejected_even_with_intrusive(self):
        result = _http_request(
            {"url": "https://example.com/", "method": "DELETE"},
            self.scope,
            allow_intrusive=True,
        )
        self.assertIn("error", result)
        self.assertIn("never permitted", result["error"])

    def test_post_oversized_body_is_rejected_under_intrusive(self):
        oversized = "x" * 100_001
        result = _http_request(
            {"url": "https://example.com/", "method": "POST", "body": oversized},
            self.scope,
            allow_intrusive=True,
        )
        self.assertIn("error", result)
        self.assertIn("byte cap", result["error"])

    def test_post_bad_content_type_is_rejected_under_intrusive(self):
        result = _http_request(
            {
                "url": "https://example.com/",
                "method": "POST",
                "body": "{}",
                "content_type": "multipart/form-data",
            },
            self.scope,
            allow_intrusive=True,
        )
        self.assertIn("error", result)
        self.assertIn("Unsupported content_type", result["error"])

    def test_put_and_patch_rejected_without_intrusive(self):
        for method in ("PUT", "PATCH"):
            result = _http_request(
                {"url": "https://example.com/", "method": method},
                self.scope,
                allow_intrusive=False,
            )
            self.assertIn("error", result)
            self.assertIn("intrusive mode", result["error"])

    def test_unexpected_argument_is_rejected(self):
        """A model emitting arguments outside the declared schema (observed
        live: a fabricated 'headers' key, apparently attempting to forge an
        Authorization header) must be rejected explicitly -- this tool
        never sends caller-supplied headers."""
        result = _http_request(
            {
                "url": "https://example.com/",
                "method": "GET",
                "headers": {"Authorization": "Bearer forged"},
            },
            self.scope,
        )
        self.assertIn("error", result)
        self.assertIn("Unsupported argument", result["error"])
        self.assertIn("headers", result["error"])

    def test_known_optional_arguments_are_not_rejected(self):
        """body/content_type are legitimate under intrusive mode -- the
        unexpected-argument check must not flag them."""
        result = _http_request(
            {
                "url": "https://example.com/",
                "method": "POST",
                "body": "{}",
                "content_type": "application/json",
            },
            self.scope,
            allow_intrusive=True,
        )
        # Reaches a real network attempt (not a validation error) -- in this
        # sandboxed test environment that will fail for an unrelated reason
        # (DNS/network), which is fine; the point is it's NOT rejected for
        # "Unsupported argument".
        if "error" in result:
            self.assertNotIn("Unsupported argument", result["error"])


class TruncateBodyForLlmTests(unittest.TestCase):
    """
    A single real HTTP response can be tens of thousands of bytes (confirmed
    live: one Juice Shop endpoint returned 69KB), which alone can exceed
    Groq's entire 8000 TPM budget once decoded to tokens -- triggering HTTP
    413 on the very next turn. _truncate_body_for_llm caps what actually
    enters conversation history, independent of the network-read cap in
    _http_request (which exists only to bound socket reads).
    """

    def test_short_body_is_unchanged(self):
        text = "short response body"
        result, was_truncated = _truncate_body_for_llm(text)
        self.assertEqual(result, text)
        self.assertFalse(was_truncated)

    def test_body_at_exactly_the_cap_is_unchanged(self):
        text = "x" * MAX_BODY_CHARS_FOR_LLM
        result, was_truncated = _truncate_body_for_llm(text)
        self.assertEqual(result, text)
        self.assertFalse(was_truncated)

    def test_oversized_body_is_truncated(self):
        text = "x" * (MAX_BODY_CHARS_FOR_LLM + 1)
        result, was_truncated = _truncate_body_for_llm(text)
        self.assertTrue(was_truncated)
        self.assertLess(len(result), len(text))

    def test_truncated_body_preserves_the_prefix(self):
        text = "A" * MAX_BODY_CHARS_FOR_LLM + "B" * 1000
        result, _ = _truncate_body_for_llm(text)
        self.assertTrue(result.startswith("A"))
        self.assertNotIn("B", result)

    def test_truncated_total_length_never_exceeds_the_cap(self):
        """The guarantee the function exists to provide: kept text + note
        together must never exceed MAX_BODY_CHARS_FOR_LLM, even for an
        input just barely over the cap (where the note's own overhead
        could otherwise push the total past it)."""
        for size in (MAX_BODY_CHARS_FOR_LLM + 1, MAX_BODY_CHARS_FOR_LLM + 50,
                     MAX_BODY_CHARS_FOR_LLM * 10):
            text = "x" * size
            result, _ = _truncate_body_for_llm(text)
            self.assertLessEqual(len(result), MAX_BODY_CHARS_FOR_LLM)

    def test_truncated_body_includes_a_note(self):
        text = "x" * (MAX_BODY_CHARS_FOR_LLM * 2)
        result, _ = _truncate_body_for_llm(text)
        self.assertIn("truncated", result.lower())
        self.assertIn(str(len(text)), result)


if __name__ == "__main__":
    unittest.main()
