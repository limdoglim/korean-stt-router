"""Offline tests using artificial signals and model doubles."""
import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from router import has_quantity, policy, vad
from transcribe import Pool, process


def fake_worker(conn, key, root):
    conn.send("ready")
    x = conn.recv()
    if x[0] == 0:
        time.sleep(5)
    conn.send(("ok", "ok"))
    conn.close()


class TestRouter(unittest.TestCase):
    def setUp(self):
        t = np.arange(6400) / 16000
        phase = 2 * np.pi * (170 * t + 300 * t**2)
        self.x = (0.04 * np.sin(phase) + 0.03 * np.sin(2 * phase)).astype("float32")

    def route(self, first, second="", **flags):
        def infer(model, x):
            return first if model == "cohere" else second
        return policy("select", self.x, flags, infer)

    def test_gate(self):
        self.assertTrue(vad(self.x)[0])
        for x in (np.zeros(0), np.zeros(8000), np.ones(150)):
            row = policy("select", x, {"name": True}, None)
            self.assertEqual(row["calls"], [])
            self.assertIn("expected_speech", row["review"])

    def test_short_clip(self):
        self.assertEqual(self.route("네")["calls"], ["cohere"])

    def test_recovery_only_for_empty_output(self):
        result = self.route("", "테스트", mixed=True)
        self.assertEqual(result["calls"], ["cohere", "whisper"])
        self.assertEqual(result["text"], "테스트")
        self.assertIn("empty_primary", result["review"])
        self.assertEqual(self.route("확인", "다른 답", name=True)["text"], "확인")

    def test_hints_are_boolean(self):
        for hints in ({"ref": "forbidden"}, {"mixed": "forbidden"}, {"name": 1}):
            with self.assertRaises(ValueError):
                self.route("답", **hints)

    def test_mixed_language(self):
        result = self.route("홈", "home", mixed=True)
        self.assertEqual(result["calls"], ["cohere", "team"])
        self.assertEqual(result["text"], "홈")
        self.assertIn("check_english_spelling", result["review"])

    def test_quantity_or_name_wins_ties(self):
        result = self.route("세 개", "네 개", name=True, quantity=True, mixed=True)
        self.assertEqual(result["calls"], ["cohere", "whisper"])
        for reason in ("check_number_unit", "check_name", "check_english_spelling"):
            self.assertIn(reason, result["review"])

    def test_number_context(self):
        self.assertFalse(has_quantity("이번 회의"))
        for text in ("십이번", "구십이번", "12번", "세 개"):
            self.assertEqual(self.route(text)["calls"], ["cohere", "whisper"])

    def test_signs_and_units(self):
        for a, b in (("-38분", "38분"), ("3.8분", "38분"), ("1~2명", "12명"), ("3개", "3번")):
            self.assertIn("check_number_unit", self.route(a, b)["review"])

    def test_secondary_failure_preserves_primary(self):
        row = self.route("5개", None)
        self.assertIn("whisper", row["errors"])
        self.assertEqual(row["text"], "5개")

    def test_input_isolation(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "example.wav"
            for rate in (8000, 16000):
                sf.write(path, self.x, rate)
                result = process({"file": str(path)}, "select", lambda model, x: "확인")
                self.assertEqual(bool(result["errors"]), rate != 16000)

    def test_timeout_then_restart(self):
        with Pool("cohere", Path("."), timeout=0.25, target=fake_worker) as pool:
            with self.assertRaises(TimeoutError):
                pool("cohere", np.zeros(8))
            self.assertFalse(pool.workers)
            self.assertEqual(pool("cohere", np.ones(8)), "ok")


if __name__ == "__main__":
    unittest.main()
