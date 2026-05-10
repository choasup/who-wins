import json
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from who_wins.agents.llm import LLMAgent
from who_wins.types import Action, Observation, RoundResult, RuleSpec


def _fake_response(action: str, reason: str = "", usage: dict | None = None):
    text_block = SimpleNamespace(type="text", text=json.dumps({"action": action, "reason": reason}))
    usage_obj = SimpleNamespace(
        input_tokens=(usage or {}).get("input_tokens", 12),
        output_tokens=(usage or {}).get("output_tokens", 4),
        cache_read_input_tokens=(usage or {}).get("cache_read_input_tokens", 0),
        cache_creation_input_tokens=(usage or {}).get("cache_creation_input_tokens", 0),
    )
    return SimpleNamespace(content=[text_block], usage=usage_obj)


def _client_returning(*responses):
    """Build a fake Claude client that yields the given responses in order."""
    client = MagicMock()
    client.messages.create.side_effect = list(responses)
    return client


class TestLLMAgent(unittest.TestCase):
    def setUp(self):
        self.rules = RuleSpec(continuation_prob=1.0, max_rounds=10)

    def test_parses_action_from_json(self):
        client = _client_returning(_fake_response("D", "punishing"))
        agent = LLMAgent(name="t", system_prompt="...", client=client)
        agent.setup({"rules": self.rules})

        obs = Observation(round=0, history=(), rules=self.rules)
        self.assertEqual(agent.act(obs), Action.D)
        self.assertEqual(agent.last_reason, "punishing")
        self.assertEqual(agent.violations, 0)
        self.assertEqual(agent.token_usage["input"], 12)
        self.assertEqual(agent.token_usage["output"], 4)

    def test_calls_messages_create_with_haiku_and_schema(self):
        client = _client_returning(_fake_response("C"))
        agent = LLMAgent(name="t", system_prompt="be nice", client=client)
        agent.setup({"rules": self.rules})

        agent.act(Observation(round=0, history=(), rules=self.rules))

        kwargs = client.messages.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "claude-haiku-4-5")
        self.assertEqual(kwargs["system"][0]["text"], "be nice")
        self.assertEqual(kwargs["system"][0]["cache_control"], {"type": "ephemeral"})
        schema = kwargs["output_config"]["format"]["schema"]
        self.assertEqual(schema["properties"]["action"]["enum"], ["C", "D"])

    def test_includes_recent_history_in_prompt(self):
        client = _client_returning(_fake_response("C"))
        agent = LLMAgent(name="t", system_prompt="...", client=client)
        agent.setup({"rules": self.rules})

        history = (
            RoundResult(me=Action.C, opponent=Action.D),
            RoundResult(me=Action.D, opponent=Action.D),
        )
        agent.act(Observation(round=2, history=history, rules=self.rules))

        user_msg = client.messages.create.call_args.kwargs["messages"][0]["content"]
        self.assertIn("round 1: you=C  opponent=D", user_msg)
        self.assertIn("round 2: you=D  opponent=D", user_msg)
        self.assertIn("Round 3", user_msg)

    def test_invalid_json_falls_back_to_default(self):
        bad = SimpleNamespace(content=[SimpleNamespace(type="text", text="not json")], usage=None)
        client = MagicMock()
        client.messages.create.side_effect = [bad]
        agent = LLMAgent(name="t", system_prompt="...", client=client, on_failure=Action.D)
        agent.setup({"rules": self.rules})

        result = agent.act(Observation(round=0, history=(), rules=self.rules))
        self.assertEqual(result, Action.D)
        self.assertEqual(agent.violations, 1)

    def test_api_exception_falls_back_to_default(self):
        client = MagicMock()
        client.messages.create.side_effect = RuntimeError("network down")
        agent = LLMAgent(name="t", system_prompt="...", client=client, on_failure=Action.C)
        agent.setup({"rules": self.rules})

        result = agent.act(Observation(round=0, history=(), rules=self.rules))
        self.assertEqual(result, Action.C)
        self.assertEqual(agent.violations, 1)

    def test_setup_resets_violations_and_usage(self):
        client = _client_returning(_fake_response("C"), _fake_response("C"))
        agent = LLMAgent(name="t", system_prompt="...", client=client)
        agent.setup({"rules": self.rules})
        agent.act(Observation(round=0, history=(), rules=self.rules))
        agent.violations = 3  # simulate prior match
        agent.setup({"rules": self.rules})
        self.assertEqual(agent.violations, 0)
        self.assertEqual(agent.token_usage["input"], 0)


if __name__ == "__main__":
    unittest.main()
