import unittest

from who_wins.llm import LLMResponse, LLMTransport, ScriptedTransport


class TestScriptedTransport(unittest.TestCase):
    def test_satisfies_transport_protocol(self):
        self.assertIsInstance(ScriptedTransport([]), LLMTransport)

    def test_replays_responses_in_order(self):
        t = ScriptedTransport([
            LLMResponse(parsed={"action": "C"}),
            LLMResponse(parsed={"action": "D"}),
        ])
        a = t.decide(system_prompt="s", user_message="u1", schema={}, max_tokens=64)
        b = t.decide(system_prompt="s", user_message="u2", schema={}, max_tokens=64)
        self.assertEqual(a.parsed["action"], "C")
        self.assertEqual(b.parsed["action"], "D")
        self.assertEqual([c.user_message for c in t.calls], ["u1", "u2"])

    def test_raises_queued_exception(self):
        t = ScriptedTransport([RuntimeError("boom")])
        with self.assertRaises(RuntimeError):
            t.decide(system_prompt="", user_message="", schema={}, max_tokens=1)

    def test_raises_when_script_exhausted(self):
        t = ScriptedTransport([LLMResponse(parsed={"action": "C"})])
        t.decide(system_prompt="", user_message="", schema={}, max_tokens=1)
        with self.assertRaises(IndexError):
            t.decide(system_prompt="", user_message="", schema={}, max_tokens=1)


if __name__ == "__main__":
    unittest.main()
