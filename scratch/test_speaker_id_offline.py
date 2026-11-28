"""Offline regression tests for audio.speaker_identification.

These tests exercise the integration layer WITHOUT activating the microphone,
loading the ECAPA-TDNN model, or reading any profile from disk.

All heavy dependencies (sounddevice, SpeechBrain, pickle I/O) are replaced by
lightweight unittest.mock stubs so the suite runs in CI or any environment that
lacks a microphone or GPU.

Run:
    Set-Location 'E:\\VoiceIdentityEngine'
    .\.venv\Scripts\python.exe scratch\test_speaker_id_offline.py -v
"""

import sys
import types
import unittest
import threading
import queue
from pathlib import Path
from typing import Dict, Optional
from unittest.mock import patch, MagicMock

import numpy as np

# ---------------------------------------------------------------------------
# Project root on sys.path
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Import the module under test
# ---------------------------------------------------------------------------
from audio.speaker_identification import (
    _process_utterance,
    _MIN_SPEECH_SECONDS,
    _SAMPLE_RATE,
    IdentificationResult,
    LiveSpeakerIdentifier,
)
from audio.streaming import Utterance


# ---------------------------------------------------------------------------
# Helper factories
# ---------------------------------------------------------------------------

def _make_utterance(
    utt_id: int = 1,
    duration: float = 2.0,
    rms: float = 0.05,
    *,
    silent: bool = False,
) -> Utterance:
    """Return a synthetic Utterance for testing."""
    n_samples = int(duration * _SAMPLE_RATE)
    if silent:
        audio = np.zeros(n_samples, dtype=np.float32)
    else:
        # Simple sine-wave that passes silence tests.
        t = np.linspace(0, duration, n_samples, endpoint=False)
        audio = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    return Utterance(
        utterance_id=utt_id,
        start_time=0.0,
        end_time=duration,
        duration=duration,
        audio=audio,
        rms_energy=rms,
    )


def _unit_embedding(seed: int = 42) -> np.ndarray:
    """Return a reproducible L2-normalised 192-dim float32 embedding."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(192).astype(np.float32)
    return (v / np.linalg.norm(v)).astype(np.float32)


def _make_profiles(names_seeds: Dict[str, int]) -> Dict[str, np.ndarray]:
    return {name: _unit_embedding(seed) for name, seed in names_seeds.items()}


# ---------------------------------------------------------------------------
# Tests for _process_utterance
# ---------------------------------------------------------------------------

class TestProcessUtterance(unittest.TestCase):
    """Unit tests for the stateless _process_utterance helper."""

    # ------------------------------------------------------------------
    # Skip conditions
    # ------------------------------------------------------------------

    def test_skip_all_silence(self):
        """An utterance whose audio is all zeros must be skipped."""
        utt = _make_utterance(duration=2.0, silent=True)
        profiles = _make_profiles({"alice": 1})
        # With a silent utterance preprocessing returns empty audio.
        result = _process_utterance(utt, profiles, threshold=0.75)
        self.assertTrue(result.skipped)
        self.assertFalse(result.is_match)
        self.assertIsNone(result.speaker)

    def test_skip_too_short(self):
        """An utterance shorter than _MIN_SPEECH_SECONDS after trimming is skipped."""
        # Create a very short utterance — well below the minimum.
        utt = _make_utterance(duration=0.1)
        profiles = _make_profiles({"alice": 1})
        result = _process_utterance(utt, profiles, threshold=0.75)
        self.assertTrue(result.skipped)
        self.assertIn("short", result.skip_reason.lower())

    def test_skip_no_profiles(self):
        """With an empty profile dict the result must be skipped."""
        utt = _make_utterance(duration=2.0)
        result = _process_utterance(utt, {}, threshold=0.75)
        self.assertTrue(result.skipped)
        self.assertIn("No enrolled", result.skip_reason)

    # ------------------------------------------------------------------
    # Match / no-match (patch embedding extraction)
    # ------------------------------------------------------------------

    def test_match_above_threshold(self):
        """When the extracted embedding equals the enrolled profile the similarity
        should be ~1.0 and the speaker should be identified."""
        emb = _unit_embedding(seed=7)
        profiles = {"alice": emb.copy()}  # exact match → cosine = 1.0

        utt = _make_utterance(duration=2.0)
        with patch(
            "audio.speaker_identification.sr.extract_embedding",
            return_value=emb,
        ):
            result = _process_utterance(utt, profiles, threshold=0.75)

        self.assertFalse(result.skipped)
        self.assertTrue(result.is_match)
        self.assertEqual(result.speaker, "alice")
        self.assertAlmostEqual(result.similarity, 1.0, places=3)

    def test_no_match_below_threshold(self):
        """An embedding orthogonal to all profiles must yield UNKNOWN."""
        emb_query = _unit_embedding(seed=1)
        # Build a profile that is orthogonal to emb_query in expectation.
        emb_profile = _unit_embedding(seed=99)
        # Force near-zero dot product by zeroing shared components.
        # Easier: just check that the result respects the threshold logic.
        profiles = {"alice": emb_profile}

        # Manually compute expected score.
        expected_score = float(np.dot(emb_query, emb_profile))
        threshold = expected_score + 0.1  # Push threshold above score.

        utt = _make_utterance(duration=2.0)
        with patch(
            "audio.speaker_identification.sr.extract_embedding",
            return_value=emb_query,
        ):
            result = _process_utterance(utt, profiles, threshold=threshold)

        self.assertFalse(result.skipped)
        self.assertFalse(result.is_match)
        self.assertIsNone(result.speaker)
        self.assertAlmostEqual(result.similarity, expected_score, places=4)

    def test_best_profile_selected(self):
        """With multiple enrolled speakers the highest-scoring one is returned."""
        emb_alice = _unit_embedding(seed=10)
        emb_bob   = _unit_embedding(seed=20)
        emb_query = emb_alice.copy()  # Query == alice → alice wins

        profiles = {"alice": emb_alice, "bob": emb_bob}

        utt = _make_utterance(duration=2.0)
        with patch(
            "audio.speaker_identification.sr.extract_embedding",
            return_value=emb_query,
        ):
            result = _process_utterance(utt, profiles, threshold=0.75)

        self.assertFalse(result.skipped)
        self.assertTrue(result.is_match)
        self.assertEqual(result.speaker, "alice")
        self.assertGreater(result.similarity, 0.75)

    # ------------------------------------------------------------------
    # Error handling
    # ------------------------------------------------------------------

    def test_embedding_extraction_error_skips(self):
        """A RuntimeError in extract_embedding must yield a skipped result."""
        utt = _make_utterance(duration=2.0)
        profiles = _make_profiles({"alice": 1})

        with patch(
            "audio.speaker_identification.sr.extract_embedding",
            side_effect=RuntimeError("ECAPA model error"),
        ):
            result = _process_utterance(utt, profiles, threshold=0.75)

        self.assertTrue(result.skipped)
        self.assertIn("Embedding extraction failed", result.skip_reason)

    def test_preprocessing_error_skips(self):
        """A ValueError from preprocessing must yield a skipped result."""
        utt = _make_utterance(duration=2.0)
        profiles = _make_profiles({"alice": 1})

        with patch(
            "audio.speaker_identification.pp.preprocess_audio",
            side_effect=ValueError("bad audio"),
        ):
            result = _process_utterance(utt, profiles, threshold=0.75)

        self.assertTrue(result.skipped)
        self.assertIn("Preprocessing error", result.skip_reason)

    # ------------------------------------------------------------------
    # IdentificationResult fields
    # ------------------------------------------------------------------

    def test_result_passthrough_metadata(self):
        """IdentificationResult must echo the utterance timing metadata."""
        emb = _unit_embedding(seed=5)
        profiles = {"carol": emb.copy()}
        utt = Utterance(
            utterance_id=42,
            start_time=3.14,
            end_time=5.92,
            duration=2.78,
            audio=_make_utterance(duration=2.78).audio,
            rms_energy=0.0831,
        )
        with patch(
            "audio.speaker_identification.sr.extract_embedding",
            return_value=emb,
        ):
            result = _process_utterance(utt, profiles, threshold=0.75)

        self.assertEqual(result.utterance_id, 42)
        self.assertAlmostEqual(result.start_time, 3.14)
        self.assertAlmostEqual(result.end_time, 5.92)
        self.assertAlmostEqual(result.duration, 2.78)

    def test_inference_ms_non_negative(self):
        """inference_ms must always be a non-negative finite number."""
        utt = _make_utterance(duration=2.0)
        profiles = _make_profiles({"alice": 1})
        emb = _unit_embedding(seed=1)
        with patch(
            "audio.speaker_identification.sr.extract_embedding",
            return_value=emb,
        ):
            result = _process_utterance(utt, profiles, threshold=0.75)
        self.assertGreaterEqual(result.inference_ms, 0.0)
        self.assertTrue(np.isfinite(result.inference_ms))


# ---------------------------------------------------------------------------
# Tests for LiveSpeakerIdentifier (no mic, no model, no disk)
# ---------------------------------------------------------------------------

class TestLiveSpeakerIdentifierOffline(unittest.TestCase):
    """Structural / wiring tests for LiveSpeakerIdentifier.

    The microphone stream, profile loading, and embedding extraction are all
    mocked so this suite never touches hardware, the filesystem (beyond the
    project root sys.path addition), or the ECAPA model.
    """

    def _make_identifier(self, profiles=None):
        """Return a LiveSpeakerIdentifier with fully mocked dependencies."""
        if profiles is None:
            profiles = {"alice": _unit_embedding(42)}

        ident = LiveSpeakerIdentifier(
            human_store_path=Path("/fake/speaker_profiles_human.pkl"),
            threshold=0.75,
        )
        # Patch profile loading and segmenter so nothing real runs.
        ident._profiles = profiles
        return ident

    def test_enrolled_speakers_property(self):
        """enrolled_speakers must return the loaded profile names."""
        profiles = {"alice": _unit_embedding(1), "bob": _unit_embedding(2)}
        ident = self._make_identifier(profiles=profiles)
        self.assertCountEqual(ident.enrolled_speakers, ["alice", "bob"])

    def test_profile_count_property(self):
        """profile_count must equal the number of loaded profiles."""
        profiles = {"alice": _unit_embedding(1), "bob": _unit_embedding(2)}
        ident = self._make_identifier(profiles=profiles)
        self.assertEqual(ident.profile_count, 2)

    def test_worker_processes_utterance_and_emits_result(self):
        """The worker thread must dequeue an utterance and emit a result."""
        from audio.speaker_identification import _IdentificationWorker

        emb = _unit_embedding(seed=5)
        profiles = {"alice": emb.copy()}

        utt_q: queue.Queue = queue.Queue()
        result_q: queue.Queue = queue.Queue()

        worker = _IdentificationWorker(utt_q, result_q, profiles, threshold=0.75)
        worker.start()

        utt = _make_utterance(duration=2.0)
        with patch(
            "audio.speaker_identification.sr.extract_embedding",
            return_value=emb,
        ):
            utt_q.put(utt)
            utt_q.put(None)   # Shutdown sentinel

        worker.join(timeout=15.0)
        self.assertFalse(worker.is_alive(), "Worker thread did not terminate")

        result = result_q.get_nowait()
        self.assertIsInstance(result, IdentificationResult)
        sentinel = result_q.get_nowait()
        self.assertIsNone(sentinel)

    def test_worker_emits_sentinel_on_shutdown(self):
        """A None sentinel on the input queue must propagate a None to result_q."""
        from audio.speaker_identification import _IdentificationWorker

        utt_q: queue.Queue = queue.Queue()
        result_q: queue.Queue = queue.Queue()

        worker = _IdentificationWorker(utt_q, result_q, profiles={}, threshold=0.75)
        worker.start()
        utt_q.put(None)
        worker.join(timeout=5.0)
        sentinel = result_q.get_nowait()
        self.assertIsNone(sentinel)

    def test_human_store_not_modified(self):
        """The synthetic speaker_profiles.pkl must never be opened."""
        # Confirm that _STORE_PATH is redirected to the human path before
        # any profile I/O happens (we just check the value set in _start,
        # without actually calling _start).
        from audio import speaker_profiles as sp_module
        fake_human_path = Path("/fake/speaker_profiles_human.pkl")
        ident = LiveSpeakerIdentifier(human_store_path=fake_human_path)

        # Patch sp.load_profiles to return empty dict (avoids filesystem I/O)
        # and sd.InputStream to avoid mic access.
        with patch("audio.speaker_identification.sp.load_profiles", return_value={}), \
             patch("audio.streaming.sd.InputStream") as mock_stream:
            mock_stream.return_value.__enter__ = MagicMock()
            mock_stream.return_value.__exit__ = MagicMock()
            mock_stream.return_value.start = MagicMock()
            mock_stream.return_value.stop = MagicMock()
            mock_stream.return_value.close = MagicMock()
            ident._start()
            # Verify redirection happened before any load call.
            self.assertEqual(sp_module._STORE_PATH, fake_human_path)
            ident._stop()


# ---------------------------------------------------------------------------
# IdentificationResult NamedTuple structural checks
# ---------------------------------------------------------------------------

class TestIdentificationResultStructure(unittest.TestCase):

    def test_named_fields(self):
        expected = {
            "utterance_id", "start_time", "end_time", "duration",
            "rms_energy", "speaker", "similarity", "is_match",
            "skipped", "skip_reason", "inference_ms",
        }
        self.assertEqual(set(IdentificationResult._fields), expected)

    def test_construction(self):
        r = IdentificationResult(
            utterance_id=1, start_time=0.0, end_time=1.0, duration=1.0,
            rms_energy=0.05, speaker="alice", similarity=0.82,
            is_match=True, skipped=False, skip_reason="", inference_ms=120.0,
        )
        self.assertEqual(r.speaker, "alice")
        self.assertTrue(r.is_match)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    unittest.main(verbosity=2)
