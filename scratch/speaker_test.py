import unittest
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import numpy as np
import os
from pathlib import Path

# Import the modules under test
from audio.speaker_recognition import extract_embedding, get_recognizer
from audio.speaker_profiles import (
    enroll,
    delete_profile,
    match_embedding,
    load_profiles,
    save_profiles,
)

# Helper to generate a 1‑second sine wave at 440 Hz, 16 kHz sample rate.
def generate_sine(freq=440, duration=1.0, sr=16000):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    wave = 0.5 * np.sin(2 * np.pi * freq * t).astype(np.float32)
    return wave

class TestSpeakerRecognition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Load recogniser once (may trigger download).
        cls.recogniser = get_recognizer()

    def test_extract_embedding_shape_and_norm(self):
        audio = generate_sine()
        emb = extract_embedding(audio, 16000)
        self.assertIsInstance(emb, np.ndarray)
        self.assertEqual(emb.shape, (192,))
        norm = np.linalg.norm(emb)
        self.assertAlmostEqual(norm, 1.0, places=4)

    def test_invalid_sample_rate(self):
        audio = generate_sine()
        with self.assertRaises(ValueError):
            extract_embedding(audio, 8000)

    def test_empty_audio(self):
        audio = np.array([], dtype=np.float32)
        with self.assertRaises(ValueError):
            extract_embedding(audio, 16000)

class TestSpeakerProfiles(unittest.TestCase):
    def setUp(self):
        # Ensure a clean profile store.
        self.store_path = Path(__file__).resolve().parents[1] / "speaker_profiles.pkl"
        if self.store_path.is_file():
            self.store_path.unlink()
        self.assertDictEqual(load_profiles(), {})

    def test_enroll_and_load(self):
        audio = generate_sine()
        emb = extract_embedding(audio, 16000)
        enroll("alice", [emb])
        profiles = load_profiles()
        self.assertIn("alice", profiles)
        np.testing.assert_allclose(profiles["alice"], emb, atol=1e-6)

    def test_enroll_overwrite_protection(self):
        audio = generate_sine()
        emb = extract_embedding(audio, 16000)
        enroll("bob", [emb])
        with self.assertRaises(ValueError):
            enroll("bob", [emb])  # without overwrite
        enroll("bob", [emb], overwrite=True)
        self.assertIn("bob", load_profiles())

    def test_match_embedding(self):
        emb_a = extract_embedding(generate_sine(freq=440), 16000)
        # Enroll a profile using the ECAPA model.
        enroll("alice", [emb_a])
        # Identical speaker should match even at a high threshold.
        is_match, speaker_id, score = match_embedding(emb_a, threshold=0.99)
        self.assertTrue(is_match)
        self.assertEqual(speaker_id, "alice")
        self.assertGreaterEqual(score, 0.99)

        # Create two deterministic, normalized random vectors that are clearly different.
        rng1 = np.random.RandomState(12345)
        rng2 = np.random.RandomState(54321)
        vec1 = rng1.randn(192).astype(np.float32)
        vec1 /= np.linalg.norm(vec1)
        vec2 = rng2.randn(192).astype(np.float32)
        vec2 /= np.linalg.norm(vec2)
        # Verify cosine similarity is below 0.9 (well under the 0.99 threshold).
        cosine = float(np.dot(vec1, vec2))
        self.assertLess(cosine, 0.9)
        # Enroll the different speaker.
        enroll("bob", [vec2])
        # Matching vec1 against profiles should fail at threshold 0.99.
        is_match, speaker_id, score = match_embedding(vec1, threshold=0.99)
        self.assertFalse(is_match)
        self.assertIsNone(speaker_id)
        self.assertLess(score, 0.99)

    def test_delete_profile(self):
        emb = extract_embedding(generate_sine(), 16000)
        enroll("charlie", [emb])
        self.assertTrue(delete_profile("charlie"))
        self.assertNotIn("charlie", load_profiles())
        self.assertFalse(delete_profile("nonexistent"))

if __name__ == "__main__":
    # Run from project root.
    os.chdir(Path(__file__).resolve().parents[2])
    unittest.main()
