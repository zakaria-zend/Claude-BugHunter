import sys
import unittest

sys.path.insert(0, "engine")

from scope import Scope
from agent import _http_request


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
        """Read-only mode (the default): POST is not available at all."""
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
        """DELETE must be blocked unconditionally — allow_intrusive does not unlock it."""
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


if __name__ == "__main__":
    unittest.main()
