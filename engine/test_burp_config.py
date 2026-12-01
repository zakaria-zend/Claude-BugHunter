import unittest


@unittest.skip(
    "Burp MCP integration is not planned for this project: Burp Suite's "
    "Collaborator/OOB tooling requires a paid license, which conflicts with "
    "the zero-cost constraint. Blind/OOB vulnerability classes (blind SSRF, "
    "blind XXE) are therefore a known, currently-unaddressed capability gap "
    "-- see engine/agent.py's http_request tool (GET/HEAD, plus POST/PUT/"
    "PATCH under allow_intrusive) for what IS available instead."
)
class BurpConfigTests(unittest.TestCase):
    def test_burp_mcp_integration_not_planned(self):
        pass


if __name__ == "__main__":
    unittest.main()
