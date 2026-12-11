"""Tests for the vocabulary-free language boundary."""

import unittest

from vlm_language import normalize_request


class LanguageBoundaryTests(unittest.TestCase):
    def test_arbitrary_english_is_unchanged(self):
        text = "Find the strange violet widget behind the wrench."
        result = normalize_request(text)
        self.assertEqual(result.normalized, text)
        self.assertEqual(result.method, "english_direct")
        self.assertIsNone(result.canonical_object)
        self.assertEqual(result.visual_hint, "")

    def test_empty_request_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            normalize_request("   ")

    def test_hebrew_requires_a_general_translator(self):
        with self.assertRaisesRegex(ValueError, "translation is not enabled"):
            normalize_request("מצא את הכדור")


if __name__ == "__main__":
    unittest.main()
