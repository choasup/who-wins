"""LLMAgent tests — uses ScriptedTransport so the SDK is never touched."""
import unittest

from who_wins.agents.llm import LLMAgent
from who_wins.llm import LLMResponse, ScriptedTransport
from who_wins.types import Action, Observation, RoundResult, RuleSpec


class TestLLMAgent(unittest.TestCase):
    def setUp(self):
        self.rules = RuleSpec(continuation_prob=1.0, max_rounds=10)

    def test_parses_action_from_response(self):
        transport = ScriptedTransport([
            LLMResponse(parsed={"action": "D", "reason": "punishing"},
                        usage={"input": 12, "output": 4}),
        ])
        agent = LLMAgent(name="t", system_prompt="...", transport=transport)
        agent.setup({})

        obs = Observation(round=0, history=(), rules=self.rules)
        self.assertEqual(agent.act(obs), Action.D)
        self.assertEqual(agent.last_reason, "punishing")
        self.assertEqual(agent.violations, 0)
        self.assertEqual(agent.token_usage, {"input": 12, "output": 4})

    def test_passes_schema_and_max_tokens_to_transport(self):
        transport = ScriptedTransport([LLMResponse(parsed={"action": "C"})])
        agent = LLMAgent(name="t", system_prompt="be nice", transport=transport, max_tokens=128)
        agent.setup({})

        agent.act(Observation(round=0, history=(), rules=self.rules))

        call = transport.calls[0]
        self.assertEqual(call.max_tokens, 128)
        self.assertEqual(call.system_prompt, "be nice")
        self.assertEqual(call.schema["properties"]["action"]["enum"], ["C", "D"])
        self.assertEqual(call.schema["required"], ["action"])

    def test_renders_recent_history_into_user_message(self):
        transport = ScriptedTransport([LLMResponse(parsed={"action": "C"})])
        agent = LLMAgent(name="t", system_prompt="...", transport=transport)
        agent.setup({})

        history = (
            RoundResult(me=Action.C, opponent=Action.D),
            RoundResult(me=Action.D, opponent=Action.D),
        )
        agent.act(Observation(round=2, history=history, rules=self.rules))

        msg = transport.calls[0].user_message
        self.assertIn("round 1: you=C  opponent=D", msg)
        self.assertIn("round 2: you=D  opponent=D", msg)
        self.assertIn("Round 3", msg)

    def test_caps_history_tail_in_user_message(self):
        transport = ScriptedTransport([LLMResponse(parsed={"action": "C"})])
        agent = LLMAgent(name="t", system_prompt="...", transport=transport)
        agent.setup({})

        history = tuple(
            RoundResult(me=Action.C, opponent=Action.C) for _ in range(50)
        )
        agent.act(Observation(round=50, history=history, rules=self.rules))

        msg = transport.calls[0].user_message
        self.assertIn("earlier round(s) omitted", msg)
        # Only ~20 rounds shown, not 50.
        self.assertEqual(msg.count("you=C  opponent=C"), 20)

    def test_transport_exception_falls_back_to_default(self):
        transport = ScriptedTransport([RuntimeError("network down")])
        agent = LLMAgent(name="t", system_prompt="...", transport=transport,
                         on_failure=Action.D)
        agent.setup({})

        result = agent.act(Observation(round=0, history=(), rules=self.rules))
        self.assertEqual(result, Action.D)
        self.assertEqual(agent.violations, 1)
        self.assertEqual(agent.last_reason, "[transport error -> default action]")

    def test_setup_resets_state_per_match(self):
        transport = ScriptedTransport([
            LLMResponse(parsed={"action": "C"}, usage={"input": 5}),
            LLMResponse(parsed={"action": "C"}, usage={"input": 5}),
        ])
        agent = LLMAgent(name="t", system_prompt="...", transport=transport)
        agent.setup({})
        agent.act(Observation(round=0, history=(), rules=self.rules))
        agent.violations = 7

        agent.setup({})  # new match
        self.assertEqual(agent.violations, 0)
        self.assertEqual(agent.token_usage, {})
        self.assertEqual(agent.last_reason, "")

    def test_accumulates_usage_across_rounds(self):
        transport = ScriptedTransport([
            LLMResponse(parsed={"action": "C"}, usage={"input": 10, "output": 4}),
            LLMResponse(parsed={"action": "D"}, usage={"input": 12, "output": 5}),
        ])
        agent = LLMAgent(name="t", system_prompt="...", transport=transport)
        agent.setup({})
        agent.act(Observation(round=0, history=(), rules=self.rules))
        agent.act(Observation(round=1, history=(), rules=self.rules))
        self.assertEqual(agent.token_usage, {"input": 22, "output": 9})


if __name__ == "__main__":
    unittest.main()
