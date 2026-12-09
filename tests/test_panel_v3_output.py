import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from panel_v3_output import DecisionUnavailable, final_decision


def envelope(content="Keep the bell on the ferry.", finish="stop", **extra):
    return {"choices": [{"finish_reason": finish, "message": {
        "role": "assistant", "content": content, **extra,
    }}]}


class FinalDecisionTest(unittest.TestCase):
    def test_public_content_only_even_with_reasoning_fields(self):
        payload = envelope(reasoning="PRIVATE_SENTINEL",
                           reasoning_details=[{"text": "PRIVATE_SENTINEL"}])
        self.assertEqual(final_decision(payload), "Keep the bell on the ferry.")

    def test_exact_budget_and_overflow(self):
        self.assertEqual(len(final_decision(envelope("word " * 300)).split()), 300)
        with self.assertRaisesRegex(DecisionUnavailable, "word budget"):
            final_decision(envelope("word " * 301))

    def test_refusal_and_filter(self):
        for payload in (envelope(refusal="PRIVATE_SENTINEL"), envelope(finish="content_filter")):
            with self.subTest(payload=payload), self.assertRaisesRegex(DecisionUnavailable, "declined"):
                final_decision(payload)

    def test_does_not_promote_truncated_or_tool_output(self):
        for payload in (envelope(finish="length"), envelope(tool_calls=[{"id": "a"}])):
            with self.subTest(payload=payload), self.assertRaises(DecisionUnavailable):
                final_decision(payload)

    def test_rejects_explicit_reasoning_blocks(self):
        for tag in ("think", "thinking", "analysis", "reasoning", "scratchpad"):
            with self.subTest(tag=tag), self.assertRaisesRegex(DecisionUnavailable, "format"):
                final_decision(envelope(f"<{tag}>PRIVATE_SENTINEL</{tag}>Public"))

    def test_invalid_or_empty(self):
        for payload in (None, {}, {"choices": [None]}, envelope(" "), envelope([{"type": "text"}])):
            with self.subTest(payload=payload), self.assertRaises(DecisionUnavailable):
                final_decision(payload)

    def test_error_payload_is_not_echoed(self):
        with self.assertRaises(DecisionUnavailable) as caught:
            final_decision({"error": {"message": "PRIVATE_SENTINEL"}})
        self.assertNotIn("PRIVATE_SENTINEL", str(caught.exception))
