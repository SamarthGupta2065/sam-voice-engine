"""Engine Adapter for SAM Voice Identity Engine Web Application.

Bridges the local web server to:
1. LiveConversationEngine (scratch.live_conversation)
2. Live Speaker Enrollment pipeline (audio.capture, audio.preprocessing, audio.speaker_recognition, audio.speaker_profiles)

Guarantees:
- Single-active-session safety (conversation and enrollment cannot run concurrently).
- Thread-safe transcript history and SSE event broadcasting.
- Asynchronous execution so HTTP handlers remain responsive while Whisper or ECAPA runs.
- Strictly in-memory audio processing; zero raw audio written to disk.
- Exclusively uses speaker_profiles_human.pkl.
"""

from __future__ import annotations

import sys
import time
import queue
import threading
from pathlib import Path
from typing import Dict, List, Any, Optional, Callable

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scratch.live_conversation import (
    LiveConversationEngine,
    ConversationEntry,
    format_time,
    format_entry,
    HUMAN_STORE_PATH,
    WHISPER_MODELS_DIR,
    MATCH_THRESHOLD,
    SAMPLE_RATE,
)
from audio import (
    capture,
    preprocessing as pp,
    speaker_recognition as sr,
    speaker_profiles as sp,
)


class EngineAdapter:
    """Thread-safe adapter managing LiveConversationEngine and Speaker Enrollment."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state: str = "idle"  # "idle" | "starting" | "listening" | "stopping" | "enrolling" | "error"
        self._error_message: Optional[str] = None

        # Live conversation components
        self._engine: Optional[LiveConversationEngine] = None
        self._consumer_thread: Optional[threading.Thread] = None
        self._transcript_history: List[Dict[str, Any]] = []
        self._event_queues: List[queue.Queue] = []

        # Enrollment tracking
        self._enrollment_info: Dict[str, Any] = {
            "status": "idle",
            "speaker_name": "",
            "step": 0,
            "total_steps": 3,
            "message": "",
            "pairwise_similarity": None,
            "error": None,
        }
        self._enrollment_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # Status & Event Subscription
    # ------------------------------------------------------------------

    def get_status(self) -> Dict[str, Any]:
        """Return the current engine and microphone status."""
        with self._lock:
            # Check enrolled speakers directly from human store
            sp._STORE_PATH = HUMAN_STORE_PATH
            profiles = sp.load_profiles() if HUMAN_STORE_PATH.is_file() else {}
            enrolled_names = list(profiles.keys())

            return {
                "state": self._state,
                "mic_active": self._state in ("listening", "enrolling"),
                "enrolled_speakers": enrolled_names,
                "speaker_count": len(enrolled_names),
                "transcript_count": len(self._transcript_history),
                "error": self._error_message,
                "enrollment": dict(self._enrollment_info),
            }

    def subscribe_events(self) -> queue.Queue:
        """Register a new SSE client queue."""
        q: queue.Queue = queue.Queue(maxsize=100)
        with self._lock:
            self._event_queues.append(q)
        return q

    def unsubscribe_events(self, q: queue.Queue) -> None:
        """Unregister an SSE client queue."""
        with self._lock:
            if q in self._event_queues:
                self._event_queues.remove(q)

    def _broadcast_event(self, event_type: str, data: Any) -> None:
        """Broadcast an event to all connected SSE clients."""
        payload = {"type": event_type, "data": data, "timestamp": time.time()}
        with self._lock:
            dead_queues = []
            for q in self._event_queues:
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    dead_queues.append(q)
            for dead in dead_queues:
                if dead in self._event_queues:
                    self._event_queues.remove(dead)

    def get_transcript_history(self) -> List[Dict[str, Any]]:
        """Return the full conversation transcript history."""
        with self._lock:
            return list(self._transcript_history)

    def clear_transcript_history(self) -> None:
        """Clear the in-memory conversation history."""
        with self._lock:
            self._transcript_history.clear()
        self._broadcast_event("transcript_cleared", {})

    # ------------------------------------------------------------------
    # Live Conversation Management
    # ------------------------------------------------------------------

    def start_conversation(self) -> Dict[str, Any]:
        """Start the live conversation engine in a background thread."""
        with self._lock:
            if self._state != "idle":
                raise RuntimeError(f"Cannot start conversation: Engine is currently '{self._state}'.")

            if not HUMAN_STORE_PATH.is_file():
                raise RuntimeError("No human speaker profile database found. Enroll a speaker first.")

            self._state = "starting"
            self._error_message = None

        # Launch startup thread so HTTP call returns immediately
        start_thread = threading.Thread(target=self._start_conversation_worker, daemon=True)
        start_thread.start()
        return {"status": "starting"}

    def _start_conversation_worker(self) -> None:
        """Worker thread to load models and start streaming."""
        try:
            engine = LiveConversationEngine(
                human_store_path=HUMAN_STORE_PATH,
                whisper_models_dir=WHISPER_MODELS_DIR,
                threshold=MATCH_THRESHOLD,
                vad_threshold=0.015,
                silence_hangover=0.8,
                min_speech_duration=0.4,
                pre_speech_padding=0.2,
                queue_maxsize=64,
                language="en",
            )
            # Load resources (Whisper + ECAPA)
            engine.load_resources()
            engine.start()

            with self._lock:
                self._engine = engine
                self._state = "listening"

            self._broadcast_event("status_changed", {"state": "listening"})

            # Start consumer loop
            self._consumer_thread = threading.Thread(target=self._consume_transcripts, daemon=True)
            self._consumer_thread.start()

        except Exception as exc:
            with self._lock:
                self._state = "error"
                self._error_message = str(exc)
                if self._engine:
                    try:
                        self._engine.stop()
                    except Exception:
                        pass
                    self._engine = None
            self._broadcast_event("error", {"message": str(exc)})

    def _consume_transcripts(self) -> None:
        """Continuously pulls transcript entries from engine.iter_entries()."""
        engine = self._engine
        if engine is None:
            return

        try:
            for entry in engine.iter_entries():
                if entry.skipped:
                    continue

                start_str = format_time(entry.start_time)
                end_str = format_time(entry.end_time)
                formatted_line = f"[{start_str} - end_str] {entry.speaker}: {entry.text}".replace("end_str", end_str)

                record = {
                    "utterance_id": entry.utterance_id,
                    "start_time": entry.start_time,
                    "end_time": entry.end_time,
                    "start_str": start_str,
                    "end_str": end_str,
                    "speaker": entry.speaker,
                    "text": entry.text,
                    "similarity": entry.similarity,
                    "is_match": entry.is_match,
                    "formatted": formatted_line,
                    "inference_ms": entry.inference_ms,
                }

                with self._lock:
                    self._transcript_history.append(record)
                    # Limit in-memory history to 1000 entries
                    if len(self._transcript_history) > 1000:
                        self._transcript_history.pop(0)

                self._broadcast_event("transcript", record)
        except Exception as exc:
            with self._lock:
                self._error_message = f"Transcript consumer error: {exc}"
        finally:
            with self._lock:
                if self._state == "listening":
                    self._state = "idle"
            self._broadcast_event("status_changed", {"state": "idle"})

    def stop_conversation(self) -> Dict[str, Any]:
        """Stop the live conversation engine."""
        with self._lock:
            if self._state not in ("listening", "starting"):
                return {"status": "already_stopped"}
            self._state = "stopping"

        self._broadcast_event("status_changed", {"state": "stopping"})

        def _stop_worker():
            with self._lock:
                engine = self._engine
                self._engine = None

            if engine is not None:
                try:
                    engine.stop()
                except Exception:
                    pass

            with self._lock:
                self._state = "idle"
            self._broadcast_event("status_changed", {"state": "idle"})

        stop_thread = threading.Thread(target=_stop_worker, daemon=True)
        stop_thread.start()
        return {"status": "stopping"}

    # ------------------------------------------------------------------
    # Speaker Enrollment Management
    # ------------------------------------------------------------------

    def start_enrollment(self, speaker_name: str, overwrite: bool = False) -> Dict[str, Any]:
        """Initiate 3-sample voice enrollment in background."""
        clean_name = speaker_name.strip()
        if not clean_name:
            raise ValueError("Speaker name cannot be empty.")

        with self._lock:
            if self._state != "idle":
                raise RuntimeError(
                    f"Cannot enroll speaker: Engine is currently '{self._state}'. "
                    f"Stop any active live conversation first."
                )

            # Check for existing profile if overwrite is False
            sp._STORE_PATH = HUMAN_STORE_PATH
            profiles = sp.load_profiles() if HUMAN_STORE_PATH.is_file() else {}
            if clean_name in profiles and not overwrite:
                return {
                    "status": "conflict",
                    "speaker_name": clean_name,
                    "message": f"Profile '{clean_name}' already exists. Confirm overwrite to replace.",
                }

            self._state = "enrolling"
            self._enrollment_info = {
                "status": "starting",
                "speaker_name": clean_name,
                "step": 0,
                "total_steps": 3,
                "message": f"Preparing enrollment for '{clean_name}'...",
                "pairwise_similarity": None,
                "error": None,
            }

        self._broadcast_event("enrollment_status", dict(self._enrollment_info))

        self._enrollment_thread = threading.Thread(
            target=self._enrollment_worker,
            args=(clean_name, overwrite),
            daemon=True,
        )
        self._enrollment_thread.start()
        return {"status": "enrolling", "speaker_name": clean_name}

    def _enrollment_worker(self, speaker_name: str, overwrite: bool) -> None:
        """Executes the 3-recording enrollment sequence."""
        try:
            enroll_embeddings = []

            for sample_idx in range(1, 4):
                # Update status: waiting/countdown
                with self._lock:
                    self._enrollment_info.update({
                        "status": "recording",
                        "step": sample_idx,
                        "message": f"Recording sample {sample_idx} of 3 (6 seconds)... Speak now!",
                    })
                self._broadcast_event("enrollment_status", dict(self._enrollment_info))

                # Capture 6 seconds of 16 kHz audio
                raw_audio = capture.record(duration=6.0, samplerate=16000)

                # Validation
                if raw_audio.ndim != 1 or raw_audio.size == 0:
                    raise RuntimeError(f"Sample {sample_idx} captured invalid audio.")

                audio_rms = float(np.sqrt(np.mean(raw_audio.astype(np.float64) ** 2)))
                if audio_rms < 0.01:
                    raise RuntimeError(
                        f"Sample {sample_idx} was rejected: Audio volume too low (RMS {audio_rms:.4f} < 0.010). "
                        f"Please speak louder."
                    )

                with self._lock:
                    self._enrollment_info.update({
                        "status": "processing",
                        "step": sample_idx,
                        "message": f"Processing sample {sample_idx} of 3 (extracting ECAPA embedding)...",
                    })
                self._broadcast_event("enrollment_status", dict(self._enrollment_info))

                # Preprocessing
                proc_audio, meta = pp.preprocess_audio(raw_audio, samplerate=16000, trim=True)
                if proc_audio.size < 16000 * 1.0:
                    raise RuntimeError(
                        f"Sample {sample_idx} was rejected: Detected speech is under 1.0 second after trimming."
                    )

                # Extract embedding
                emb = sr.extract_embedding(proc_audio, sample_rate=16000)
                norm = float(np.linalg.norm(emb))
                if emb.shape != (192,) or not np.isfinite(emb).all() or not np.isclose(norm, 1.0, atol=1e-3):
                    raise RuntimeError(f"Sample {sample_idx} embedding failed mathematical validation.")

                enroll_embeddings.append(emb)

                # Brief 1s pause between samples
                time.sleep(1.0)

            # Pairwise consistency calculation
            def cosine(a: np.ndarray, b: np.ndarray) -> float:
                return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

            sim_12 = cosine(enroll_embeddings[0], enroll_embeddings[1])
            sim_13 = cosine(enroll_embeddings[0], enroll_embeddings[2])
            sim_23 = cosine(enroll_embeddings[1], enroll_embeddings[2])
            avg_pairwise = round((sim_12 + sim_13 + sim_23) / 3.0, 4)

            # Save to human database
            sp._STORE_PATH = HUMAN_STORE_PATH
            sp.enroll(name=speaker_name, embeddings=enroll_embeddings, overwrite=overwrite)

            with self._lock:
                self._state = "idle"
                self._enrollment_info.update({
                    "status": "success",
                    "step": 3,
                    "message": f"Successfully enrolled '{speaker_name}' into human profile database!",
                    "pairwise_similarity": avg_pairwise,
                    "error": None,
                })
            self._broadcast_event("enrollment_status", dict(self._enrollment_info))
            self._broadcast_event("speakers_updated", {})

        except Exception as exc:
            with self._lock:
                self._state = "idle"
                self._enrollment_info.update({
                    "status": "error",
                    "message": f"Enrollment failed: {exc}",
                    "error": str(exc),
                })
            self._broadcast_event("enrollment_status", dict(self._enrollment_info))


# Singleton instance
engine_adapter = EngineAdapter()
