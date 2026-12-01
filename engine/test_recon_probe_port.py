import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, "engine")

from scope import Scope
import recon


class ProbeScopeCheckTests(unittest.TestCase):
    """_probe() must check `allow` BEFORE making any request -- not just on
    redirect-following. Without this, the very first GET of a probe would
    fire regardless of scope: a real gap given scope.py's own design is
    'enforced in code, never trusted to the LLM, deny wins, default deny' --
    that applies to every probe, not just hops after the first."""

    @patch("recon._walk")
    def test_disallowed_url_short_circuits_before_walk(self, mock_walk):
        code, body = recon._probe("http://evil.example/", allow=lambda u: False)
        self.assertEqual((code, body), (0, ""))
        mock_walk.assert_not_called()

    @patch("recon._walk")
    def test_allowed_url_proceeds_to_walk(self, mock_walk):
        mock_walk.return_value = (200, "ok")
        result = recon._probe("http://good.example/", allow=lambda u: True)
        mock_walk.assert_called_once()
        self.assertEqual(result, (200, "ok"))

    @patch("recon._walk")
    def test_no_allow_predicate_proceeds_to_walk(self, mock_walk):
        """allow=None (the default) must not be mistaken for 'never allowed'."""
        mock_walk.return_value = (200, "ok")
        recon._probe("http://anything.example/", allow=None)
        mock_walk.assert_called_once()


class PlatformReconPortPreservationTests(unittest.TestCase):
    """platform_recon's base URL must preserve the port via u.netloc --
    u.hostname silently drops it, which previously made a seed like
    http://localhost:3000 probe http://localhost instead: the wrong host
    for anything not on the default port, including every local test
    target used in this project (Juice Shop on :3000)."""

    @patch("recon._probe")
    def test_port_is_preserved_in_probed_urls(self, mock_probe):
        mock_probe.return_value = (0, "")
        scope = Scope(in_scope=["localhost"], seeds=["http://localhost:3000"])
        recon.platform_recon(scope, log=lambda *a, **k: None)
        probed_urls = [call.args[0] for call in mock_probe.call_args_list]
        self.assertTrue(probed_urls, "platform_recon never called _probe")
        self.assertTrue(
            all(":3000" in u for u in probed_urls),
            f"port missing from probed URLs: {probed_urls}",
        )

    @patch("recon._probe")
    def test_no_port_seed_is_unaffected(self, mock_probe):
        """A seed with no explicit port must still work -- no stray ':None'
        or similar artifact introduced by the netloc change."""
        mock_probe.return_value = (0, "")
        scope = Scope(in_scope=["example.com"], seeds=["https://example.com"])
        recon.platform_recon(scope, log=lambda *a, **k: None)
        probed_urls = [call.args[0] for call in mock_probe.call_args_list]
        self.assertTrue(probed_urls)
        self.assertTrue(all(u.startswith("https://example.com") for u in probed_urls))
        self.assertFalse(any(":None" in u for u in probed_urls))


if __name__ == "__main__":
    unittest.main()
