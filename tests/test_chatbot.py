import contextlib
import io
import json
import unittest
from unittest.mock import patch

import chatbot


class ChatbotTests(unittest.TestCase):
    def test_chat_removes_failed_user_message_from_history(self):
        history = [{"role": "user", "content": "Earlier question"}]
        with patch.object(chatbot, "call_llm", return_value=None):
            reply = chatbot.chat(history, "New question")

        self.assertIsNone(reply)
        self.assertEqual(history, [{"role": "user", "content": "Earlier question"}])

    def test_structured_analysis_retries_invalid_json_shape(self):
        valid = {
            "summary": "A concise summary.",
            "key_points": ["One", "Two", "Three"],
            "sentiment": "positive",
            "topics": ["learning"],
        }
        with patch.object(
            chatbot,
            "call_llm",
            side_effect=[
                json.dumps({**valid, "sentiment": []}),
                json.dumps(valid),
            ],
        ) as call:
            with contextlib.redirect_stdout(io.StringIO()):
                result = chatbot.structured_analysis("Input text")

        self.assertEqual(result, valid)
        self.assertEqual(call.call_count, 2)

    def test_structured_analysis_rejects_non_object_json(self):
        with patch.object(chatbot, "call_llm", return_value='["not", "an", "object"]'):
            with contextlib.redirect_stdout(io.StringIO()):
                result = chatbot.structured_analysis("Input text", attempts=1)

        self.assertIsNone(result)

    def test_extract_json_handles_markdown_fences(self):
        result = chatbot.extract_json('```json\n{"ok": true}\n```')
        self.assertEqual(result, {"ok": True})

    def test_demo_mode_uses_history_without_api(self):
        history = []
        with patch.object(chatbot, "DEMO_MODE", True):
            first = chatbot.chat(history, "My name is Ali.")
            second = chatbot.chat(history, "What is my name?")

        self.assertIn("Ali", first)
        self.assertEqual(second, "Your name is Ali.")

    def test_demo_json_is_valid_and_matches_required_shape(self):
        with patch.object(chatbot, "DEMO_MODE", True):
            result = chatbot.structured_analysis("This is a great example.")

        self.assertEqual(set(result), chatbot.JSON_REQUIRED_KEYS)
        self.assertEqual(len(result["key_points"]), 3)


if __name__ == "__main__":
    unittest.main()
