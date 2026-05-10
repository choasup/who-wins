"""SDK-shape tests for AnthropicTransport — verifies we wire prompt caching,
structured output, and usage extraction the way the Claude API expects."""
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock

from who_wins.llm import AnthropicTransport, LLMTransport


def _fake_anthropic_response(text: str, **usage_kwargs) -> SimpleNamespace:
    text_block = SimpleNamespace(type="text", text=text)
    usage = SimpleNamespace(
        input_tokens=usage_kwargs.get("input_tokens", 0),
        output_tokens=usage_kwargs.get("output_tokens", 0),
        cache_read_input_tokens=usage_kwargs.get("cache_read_input_tokens", 0),
        cache_creation_input_tokens=usage_kwargs.get("cache_creation_input_tokens", 0),
    )
    return SimpleNamespace(content=[text_block], usage=usage)


class TestAnthropicTransport(unittest.TestCase):
    def test_satisfies_transport_protocol(self):
        # Runtime-checkable Protocol — confirms the public surface matches.
        self.assertIsInstance(AnthropicTransport(), LLMTransport)

    def test_default_model_and_name(self):
        t = AnthropicTransport()
        self.assertEqual(t.model, "claude-haiku-4-5")
        self.assertEqual(t.name, "anthropic/claude-haiku-4-5")

    def test_passes_caching_and_schema_to_sdk(self):
        client = MagicMock()
        client.messages.create.return_value = _fake_anthropic_response(
            '{"action": "D", "reason": "x"}', input_tokens=20, output_tokens=4,
        )
        t = AnthropicTransport(client=client)
        schema = {"type": "object", "properties": {"action": {"type": "string"}}}

        response = t.decide(
            system_prompt="be nice",
            user_message="what now?",
            schema=schema,
            max_tokens=128,
        )

        kwargs = client.messages.create.call_args.kwargs
        self.assertEqual(kwargs["model"], "claude-haiku-4-5")
        self.assertEqual(kwargs["max_tokens"], 128)
        self.assertEqual(kwargs["system"][0]["text"], "be nice")
        self.assertEqual(kwargs["system"][0]["cache_control"], {"type": "ephemeral"})
        self.assertEqual(kwargs["output_config"]["format"]["schema"], schema)
        self.assertEqual(response.parsed, {"action": "D", "reason": "x"})
        self.assertEqual(response.usage["input"], 20)
        self.assertEqual(response.usage["output"], 4)

    def test_propagates_cache_metrics_when_present(self):
        client = MagicMock()
        client.messages.create.return_value = _fake_anthropic_response(
            '{"action": "C"}',
            input_tokens=2, output_tokens=2,
            cache_read_input_tokens=400, cache_creation_input_tokens=0,
        )
        t = AnthropicTransport(client=client)
        response = t.decide(
            system_prompt="...", user_message="...", schema={}, max_tokens=64,
        )
        self.assertEqual(response.usage["cache_read"], 400)
        self.assertEqual(response.usage["cache_creation"], 0)


if __name__ == "__main__":
    unittest.main()
