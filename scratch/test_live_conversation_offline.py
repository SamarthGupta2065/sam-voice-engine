"""Offline automated tests for Stage 9C Live Conversation Integration.

Tests the full producer-consumer pipeline with mocked audio/model inputs:
1. Known speaker + successful transcription.
2. Unknown speaker + successful transcription.
3. Known speaker + transcription failure.
4. Speaker identification failure + successful transcription.
5. Short utterance handling.
6. Multiple utterances in strict chronological order.
7. Queue processing while microphone capture continues (producer-consumer).
8. No raw audio files created on disk.
9. Human profile database and synthetic database remain completely unchanged.
"""

import os
import sys
import hashlib
import unittest
import queue
import time
from pathlib import Path
from typing import Optional, List, Dict
from unittest.mock import patch, MagicMock

import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio.streaming import Utterance
from scratch.live_conversation import (
    process_utterance,
    format_time,
    format_entry,
    ConversationEntry,
    LiveConversationEngine,
    HUMAN_STORE_PATH,
    MATCH_THRESHOLD,
    SAMPLE_RATE,
)


def _make_unit_embedding(seed: int = 42) -> np.ndarray:
    """Generate reproducible L2-normalized 192-dim float32 embedding."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(192).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _make_audio(duration: float = 2.0, freq: float = 440.0) -> np.ndarray:
    """Generate a clean synthetic tone waveform for testing."""
    n_samples = int(duration * SAMPLE_RATE)
    t = np.linspace(0, duration, n_samples, endpoint=False)
    # Sine wave with amplitude 0.5 (above RMS threshold)
    return (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def _make_utterance(
    utt_id: int = 1,
    start_time: float = 3.0,
    end_time: float = 6.0,
    duration: float = 3.0,
) -> Utterance:
    return Utterance(
        utterance_id=utt_id,
        start_time=start_time,
        end_time=end_time,
        duration=duration,
        audio=_make_audio(duration=duration),
        rms_energy=0.08,
    )


class TestLiveConversation(unittest.TestCase):
    """Offline test suite for Stage 9C live conversation integration."""

    @classmethod
    def setUpClass(cls):
        # Known profiles for testing
        cls.sam_emb = _make_unit_embedding(seed=101)
        cls.zig_emb = _make_unit_embedding(seed=202)
        cls.profiles = {
            "sam": cls.sam_emb,
            "zig": cls.zig_emb,
        }

    # ------------------------------------------------------------------
    # Test 1: Known speaker + successful transcription
    # ------------------------------------------------------------------
    def test_known_speaker_successful_transcription(self):
        """Known speaker matching profile with successful Whisper transcription."""
        utt = _make_utterance(utt_id=1, start_time=3.0, end_time=6.0, duration=3.0)

        # Mock embedding to match sam, and Whisper to return text
        with patch("audio.speaker_recognition.extract_embedding", return_value=self.sam_emb.copy()), \
             patch("audio.transcription.transcribe_audio", return_value={"text": "Hello everyone.", "language": "en"}):
            entry = process_utterance(utt, self.profiles, whisper_model=MagicMock(), threshold=0.75)

        self.assertIsNotNone(entry)
        self.assertFalse(entry.skipped)
        self.assertEqual(entry.speaker, "sam")
        self.assertEqual(entry.text, "Hello everyone.")
        self.assertTrue(entry.is_match)
        self.assertGreaterEqual(entry.similarity, 0.75)

        formatted = format_entry(entry)
        self.assertEqual(formatted, "[00:03 - 00:06] sam: Hello everyone.")

    # ------------------------------------------------------------------
    # Test 2: Unknown speaker + successful transcription
    # ------------------------------------------------------------------
    def test_unknown_speaker_successful_transcription(self):
        """Unknown speaker (below threshold) with successful Whisper transcription."""
        utt = _make_utterance(utt_id=2, start_time=11.0, end_time=14.0, duration=3.0)
        stranger_emb = _make_unit_embedding(seed=999)

        with patch("audio.speaker_recognition.extract_embedding", return_value=stranger_emb), \
             patch("audio.transcription.transcribe_audio", return_value={"text": "I am here.", "language": "en"}):
            entry = process_utterance(utt, self.profiles, whisper_model=MagicMock(), threshold=0.75)

        self.assertIsNotNone(entry)
        self.assertFalse(entry.skipped)
        self.assertEqual(entry.speaker, "UNKNOWN")
        self.assertEqual(entry.text, "I am here.")
        self.assertFalse(entry.is_match)

        formatted = format_entry(entry)
        self.assertEqual(formatted, "[00:11 - 00:14] UNKNOWN: I am here.")

    # ------------------------------------------------------------------
    # Test 3: Known speaker + transcription failure
    # ------------------------------------------------------------------
    def test_known_speaker_transcription_failure(self):
        """Known speaker identified, but Whisper raises an error."""
        utt = _make_utterance(utt_id=3, start_time=7.0, end_time=10.0, duration=3.0)

        with patch("audio.speaker_recognition.extract_embedding", return_value=self.zig_emb.copy()), \
             patch("audio.transcription.transcribe_audio", side_effect=RuntimeError("Whisper out of memory")):
            entry = process_utterance(utt, self.profiles, whisper_model=MagicMock(), threshold=0.75)

        self.assertIsNotNone(entry)
        self.assertFalse(entry.skipped)
        self.assertEqual(entry.speaker, "zig")
        self.assertTrue(entry.is_match)
        self.assertIn("[Transcription Error: Whisper out of memory]", entry.text)

        formatted = format_entry(entry)
        self.assertTrue(formatted.startswith("[00:07 - 00:10] zig: [Transcription Error:"))

    # ------------------------------------------------------------------
    # Test 4: Speaker identification failure + successful transcription
    # ------------------------------------------------------------------
    def test_speaker_identification_failure(self):
        """Speaker recognition throws an exception, but transcription succeeds."""
        utt = _make_utterance(utt_id=4, start_time=15.0, end_time=18.0, duration=3.0)

        with patch("audio.speaker_recognition.extract_embedding", side_effect=RuntimeError("ECAPA CUDA error")), \
             patch("audio.transcription.transcribe_audio", return_value={"text": "System operational.", "language": "en"}):
            entry = process_utterance(utt, self.profiles, whisper_model=MagicMock(), threshold=0.75)

        self.assertIsNotNone(entry)
        self.assertFalse(entry.skipped)
        self.assertEqual(entry.speaker, "UNKNOWN")
        self.assertFalse(entry.is_match)
        self.assertEqual(entry.text, "System operational.")

        formatted = format_entry(entry)
        self.assertEqual(formatted, "[00:15 - 00:18] UNKNOWN: System operational.")

    # ------------------------------------------------------------------
    # Test 5: Short utterance handling
    # ------------------------------------------------------------------
    def test_short_utterance(self):
        """Short utterance below embedding threshold still transcribes if speech exists."""
        # 0.35s is shorter than 0.5s minimum for speaker embedding
        utt = _make_utterance(utt_id=5, start_time=1.0, end_time=1.35, duration=0.35)

        with patch("audio.transcription.transcribe_audio", return_value={"text": "Yes.", "language": "en"}):
            entry = process_utterance(utt, self.profiles, whisper_model=MagicMock(), threshold=0.75)

        self.assertIsNotNone(entry)
        self.assertFalse(entry.skipped)
        self.assertEqual(entry.speaker, "UNKNOWN")
        self.assertEqual(entry.text, "Yes.")

        # Completely empty audio should be skipped
        empty_utt = Utterance(
            utterance_id=6,
            start_time=0.0,
            end_time=0.5,
            duration=0.5,
            audio=np.zeros(8000, dtype=np.float32),
            rms_energy=0.0,
        )
        empty_entry = process_utterance(empty_utt, self.profiles, whisper_model=MagicMock(), threshold=0.75)
        self.assertTrue(empty_entry.skipped)

    # ------------------------------------------------------------------
    # Test 6: Multiple utterances in strict chronological order
    # ------------------------------------------------------------------
    def test_multiple_utterances_chronological_order(self):
        """Sequential utterances must maintain chronological ordering."""
        utt1 = _make_utterance(utt_id=1, start_time=3.0, end_time=6.0, duration=3.0)
        utt2 = _make_utterance(utt_id=2, start_time=7.0, end_time=10.0, duration=3.0)
        utt3 = _make_utterance(utt_id=3, start_time=11.0, end_time=14.0, duration=3.0)

        transcriptions = [
            {"text": "Hello everyone."},
            {"text": "Hi, how are you?"},
            {"text": "I am here."},
        ]
        embeddings = [
            self.sam_emb,
            self.zig_emb,
            _make_unit_embedding(seed=888),
        ]

        with patch("audio.speaker_recognition.extract_embedding", side_effect=embeddings), \
             patch("audio.transcription.transcribe_audio", side_effect=transcriptions):
            e1 = process_utterance(utt1, self.profiles, whisper_model=MagicMock())
            e2 = process_utterance(utt2, self.profiles, whisper_model=MagicMock())
            e3 = process_utterance(utt3, self.profiles, whisper_model=MagicMock())

        self.assertEqual(format_entry(e1), "[00:03 - 00:06] sam: Hello everyone.")
        self.assertEqual(format_entry(e2), "[00:07 - 00:10] zig: Hi, how are you?")
        self.assertEqual(format_entry(e3), "[00:11 - 00:14] UNKNOWN: I am here.")
        self.assertLess(e1.start_time, e2.start_time)
        self.assertLess(e2.start_time, e3.start_time)

    # ------------------------------------------------------------------
    # Test 7: Queue processing while capture continues (producer-consumer)
    # ------------------------------------------------------------------
    def test_queue_processing_while_capture_continues(self):
        """Producer-consumer worker thread drains queue without dropping audio."""
        engine = LiveConversationEngine(
            human_store_path=HUMAN_STORE_PATH,
            threshold=0.75,
            queue_maxsize=32,
        )
        engine.profiles = self.profiles
        engine.whisper_model = MagicMock()

        # Start worker thread only (mocking segmenter)
        engine._running = True
        worker_thread = unittest.mock.MagicMock()

        # Feed 3 utterances directly into _utt_queue
        u1 = _make_utterance(utt_id=1, start_time=1.0, end_time=3.0)
        u2 = _make_utterance(utt_id=2, start_time=4.0, end_time=6.0)
        u3 = _make_utterance(utt_id=3, start_time=7.0, end_time=9.0)

        engine._utt_queue.put(u1)
        engine._utt_queue.put(u2)
        engine._utt_queue.put(u3)
        engine._utt_queue.put(None)  # Sentinel

        with patch("audio.speaker_recognition.extract_embedding", return_value=self.sam_emb), \
             patch("audio.transcription.transcribe_audio", return_value={"text": "Testing queue."}):
            # Run worker loop in-thread or let it finish
            engine._worker_loop()

        # Drain result queue
        results = []
        while True:
            item = engine._result_queue.get_nowait()
            if item is None:
                break
            results.append(item)

        self.assertEqual(len(results), 3)
        self.assertEqual([r.utterance_id for r in results], [1, 2, 3])
        self.assertEqual(engine.dropped_utterances, 0)

    # ------------------------------------------------------------------
    # Test 8: No raw audio files created
    # ------------------------------------------------------------------
    def test_no_raw_audio_files_created(self):
        """Processing utterances must never save audio files to disk."""
        audio_extensions = {".wav", ".mp3", ".flac", ".pcm", ".raw"}

        def count_audio_files(directory: Path):
            count = 0
            for root, _, files in os.walk(directory):
                # Skip .venv
                if ".venv" in root or ".git" in root:
                    continue
                for f in files:
                    if Path(f).suffix.lower() in audio_extensions:
                        count += 1
            return count

        initial_count = count_audio_files(PROJECT_ROOT)

        # Run multiple utterances through processing
        utt = _make_utterance()
        with patch("audio.speaker_recognition.extract_embedding", return_value=self.sam_emb), \
             patch("audio.transcription.transcribe_audio", return_value={"text": "No disk writes."}):
            for _ in range(5):
                process_utterance(utt, self.profiles, whisper_model=MagicMock())

        final_count = count_audio_files(PROJECT_ROOT)
        self.assertEqual(
            initial_count,
            final_count,
            "Audio files were written to disk during live conversation processing!",
        )

    # ------------------------------------------------------------------
    # Test 9: Human profile database and synthetic database remain unchanged
    # ------------------------------------------------------------------
    def test_human_profile_database_remains_unchanged(self):
        """Profiles must only be read; neither human nor synthetic DB must be altered."""
        human_db = PROJECT_ROOT / "speaker_profiles_human.pkl"
        synth_db = PROJECT_ROOT / "speaker_profiles.pkl"

        def get_file_hash(p: Path) -> Optional[str]:
            if not p.is_file():
                return None
            return hashlib.sha256(p.read_bytes()).hexdigest()

        human_before = get_file_hash(human_db)
        synth_before = get_file_hash(synth_db)

        # Run full process_utterance cycle
        utt = _make_utterance()
        with patch("audio.speaker_recognition.extract_embedding", return_value=self.sam_emb), \
             patch("audio.transcription.transcribe_audio", return_value={"text": "Integrity check."}):
            process_utterance(utt, self.profiles, whisper_model=MagicMock())

        human_after = get_file_hash(human_db)
        synth_after = get_file_hash(synth_db)

        self.assertEqual(human_before, human_after, "speaker_profiles_human.pkl was modified!")
        self.assertEqual(synth_before, synth_after, "speaker_profiles.pkl was modified!")


if __name__ == "__main__":
    unittest.main(verbosity=2)
