"""Real-time speaker identification layer for SAM Voice Identity Engine.

Connects the streaming VAD engine (audio.streaming) to the ECAPA-TDNN speaker
recognition (audio.speaker_recognition) and human profile database
(audio.speaker_profiles).

Design
------
Embedding extraction via the ECAPA-TDNN model is slow (~100-500 ms on CPU).
Running it synchronously inside the streaming callback would stall the
PortAudio I/O thread and cause microphone buffer overruns.

This module uses a **producer-consumer** design:

    StreamingVADSegmenter  →  utterance Queue  →  IdentificationWorker (thread)
                                                        ↓
                                               IdentificationResult

The streaming engine runs in its own I/O thread and enqueues completed
Utterance objects.  A separate worker thread dequeues each utterance,
preprocesses it, extracts an embedding, and matches against enrolled profiles.
The result is placed on a result queue for the caller to consume.  Audio is
never written to disk.

Public API
----------
* ``IdentificationResult`` – NamedTuple with utterance metadata + speaker decision.
* ``LiveSpeakerIdentifier`` – context-manager that owns stream + worker thread.
  Call ``iter_results()`` to iterate identified utterances in the main thread.

The human profile database path is controlled by the caller so production
isolation is enforced: only ``speaker_profiles_human.pkl`` is ever read.
"""

from __future__ import annotations

import threading
import queue
import time
from pathlib import Path
from typing import Generator, Iterator, NamedTuple, Optional, Dict
import numpy as np

from audio.streaming import StreamingVADSegmenter, Utterance
from audio import preprocessing as pp
from audio import speaker_recognition as sr
from audio import speaker_profiles as sp

# Minimum preprocessed speech duration before attempting embedding extraction.
_MIN_SPEECH_SECONDS = 0.5
_SAMPLE_RATE = 16000

# Sentinel placed on the result queue to signal end-of-stream.
_STOP_SENTINEL = None


class IdentificationResult(NamedTuple):
    """Identification outcome for a single speech utterance.

    Fields
    ------
    utterance_id : int
        Monotonically increasing index from the streaming engine.
    start_time : float
        Stream-relative start timestamp in seconds.
    end_time : float
        Stream-relative end timestamp in seconds.
    duration : float
        Utterance duration in seconds.
    rms_energy : float
        RMS energy of the raw utterance (before preprocessing).
    speaker : Optional[str]
        Matched speaker name, or ``None`` when below threshold.
    similarity : float
        Cosine similarity of the best-matching profile in ``[-1, 1]``.
    is_match : bool
        ``True`` when ``similarity >= threshold``.
    skipped : bool
        ``True`` when the utterance was too short or preprocessing produced
        empty audio (embedding was not attempted).
    skip_reason : str
        Human-readable reason when ``skipped`` is ``True``, else ``""``.
    inference_ms : float
        Wall-clock time taken for preprocessing + embedding extraction, in ms.
    """
    utterance_id: int
    start_time: float
    end_time: float
    duration: float
    rms_energy: float
    speaker: Optional[str]
    similarity: float
    is_match: bool
    skipped: bool
    skip_reason: str
    inference_ms: float


def _process_utterance(
    utt: Utterance,
    profiles: Dict[str, np.ndarray],
    threshold: float,
) -> IdentificationResult:
    """Preprocess one utterance and attempt speaker identification.

    Parameters
    ----------
    utt:
        A completed utterance from the streaming engine.
    profiles:
        Pre-loaded dict mapping speaker name → normalised (192,) embedding.
    threshold:
        Cosine similarity threshold for a positive match.

    Returns
    -------
    IdentificationResult
        Result with either a matched speaker or ``skipped=True`` metadata.
    """
    t0 = time.monotonic()

    base = dict(
        utterance_id=utt.utterance_id,
        start_time=utt.start_time,
        end_time=utt.end_time,
        duration=utt.duration,
        rms_energy=utt.rms_energy,
    )

    # --- Preprocessing -------------------------------------------------
    try:
        proc_audio, _meta = pp.preprocess_audio(
            utt.audio, samplerate=_SAMPLE_RATE, trim=True
        )
    except Exception as exc:
        return IdentificationResult(
            **base,
            speaker=None, similarity=0.0, is_match=False,
            skipped=True, skip_reason=f"Preprocessing error: {exc}",
            inference_ms=0.0,
        )

    if proc_audio.size == 0:
        return IdentificationResult(
            **base,
            speaker=None, similarity=0.0, is_match=False,
            skipped=True, skip_reason="Preprocessing returned empty audio (all silence).",
            inference_ms=0.0,
        )

    proc_duration = proc_audio.size / _SAMPLE_RATE
    if proc_duration < _MIN_SPEECH_SECONDS:
        return IdentificationResult(
            **base,
            speaker=None, similarity=0.0, is_match=False,
            skipped=True,
            skip_reason=(
                f"Utterance too short after trimming "
                f"({proc_duration:.2f}s < {_MIN_SPEECH_SECONDS:.2f}s minimum)."
            ),
            inference_ms=0.0,
        )

    # --- No enrolled profiles ------------------------------------------
    if not profiles:
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return IdentificationResult(
            **base,
            speaker=None, similarity=0.0, is_match=False,
            skipped=True,
            skip_reason="No enrolled human profiles loaded.",
            inference_ms=round(elapsed_ms, 1),
        )

    # --- Embedding extraction ------------------------------------------
    try:
        embedding = sr.extract_embedding(proc_audio, sample_rate=_SAMPLE_RATE)
    except Exception as exc:
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        return IdentificationResult(
            **base,
            speaker=None, similarity=0.0, is_match=False,
            skipped=True, skip_reason=f"Embedding extraction failed: {exc}",
            inference_ms=round(elapsed_ms, 1),
        )

    # --- Profile matching (pure NumPy, no I/O) -------------------------
    best_id: Optional[str] = None
    best_score = -1.0
    for speaker_id, prof_emb in profiles.items():
        score = float(np.dot(embedding, prof_emb))
        if score > best_score:
            best_score = score
            best_id = speaker_id

    is_match = best_score >= threshold
    matched_speaker = best_id if is_match else None

    elapsed_ms = (time.monotonic() - t0) * 1000.0
    return IdentificationResult(
        **base,
        speaker=matched_speaker,
        similarity=round(best_score, 4),
        is_match=is_match,
        skipped=False,
        skip_reason="",
        inference_ms=round(elapsed_ms, 1),
    )


class _IdentificationWorker(threading.Thread):
    """Background thread that dequeues Utterances and performs identification.

    Parameters
    ----------
    utterance_q:
        Queue fed by the main thread (or streaming engine) with ``Utterance``
        objects.  A ``None`` sentinel triggers shutdown.
    result_q:
        Queue into which ``IdentificationResult`` objects are placed after
        processing.  A ``None`` sentinel is emitted when the worker exits.
    profiles:
        Pre-loaded human speaker profiles (read-only).
    threshold:
        Cosine similarity threshold forwarded to the matching logic.
    """

    def __init__(
        self,
        utterance_q: "queue.Queue[Optional[Utterance]]",
        result_q: "queue.Queue[Optional[IdentificationResult]]",
        profiles: Dict[str, np.ndarray],
        threshold: float,
    ) -> None:
        super().__init__(name="IdentificationWorker", daemon=True)
        self._utt_q = utterance_q
        self._result_q = result_q
        self._profiles = profiles
        self._threshold = threshold

    def run(self) -> None:
        while True:
            utt = self._utt_q.get()
            if utt is None:
                # Propagate sentinel so iter_results() can terminate.
                self._result_q.put(None)
                return
            result = _process_utterance(utt, self._profiles, self._threshold)
            self._result_q.put(result)


class LiveSpeakerIdentifier:
    """Continuous live speaker identifier.

    Opens a microphone stream, segments speech with VAD, and identifies each
    utterance against enrolled human profiles without blocking on slow model
    inference.

    Usage
    -----
    ::

        identifier = LiveSpeakerIdentifier(
            human_store_path=Path("E:/VoiceIdentityEngine/speaker_profiles_human.pkl"),
            threshold=0.75,
        )
        with identifier:
            for result in identifier.iter_results():
                print(result.speaker, result.similarity)

    Parameters
    ----------
    human_store_path:
        Absolute path to ``speaker_profiles_human.pkl``.  The synthetic
        ``speaker_profiles.pkl`` is never touched.
    threshold:
        Cosine similarity threshold for a confirmed match (default 0.75).
    vad_threshold:
        RMS energy threshold for VAD onset detection (default 0.015).
    silence_hangover:
        Silence duration in seconds before speech endpoint (default 0.6 s).
    min_speech_duration:
        Minimum utterance duration in seconds (default 0.4 s).
    pre_speech_padding:
        Audio history to prepend before speech onset (default 0.2 s).
    utterance_queue_maxsize:
        Maximum number of unprocessed utterances buffered in the queue.
        Raising this protects against transient inference slowdowns.
    """

    def __init__(
        self,
        human_store_path: Path,
        threshold: float = 0.75,
        vad_threshold: float = 0.015,
        silence_hangover: float = 0.6,
        min_speech_duration: float = 0.4,
        pre_speech_padding: float = 0.2,
        utterance_queue_maxsize: int = 32,
    ) -> None:
        self._human_store_path = Path(human_store_path)
        self._threshold = threshold

        self._segmenter = StreamingVADSegmenter(
            samplerate=_SAMPLE_RATE,
            chunk_duration=0.03,
            vad_threshold=vad_threshold,
            silence_hangover=silence_hangover,
            min_speech_duration=min_speech_duration,
            pre_speech_padding=pre_speech_padding,
        )

        self._utt_q: queue.Queue[Optional[Utterance]] = queue.Queue(
            maxsize=utterance_queue_maxsize
        )
        self._result_q: queue.Queue[Optional[IdentificationResult]] = queue.Queue()
        self._worker: Optional[_IdentificationWorker] = None
        self._profiles: Dict[str, np.ndarray] = {}

    # ------------------------------------------------------------------
    # Context-manager protocol
    # ------------------------------------------------------------------

    def __enter__(self) -> "LiveSpeakerIdentifier":
        self._start()
        return self

    def __exit__(self, *_) -> None:
        self._stop()

    # ------------------------------------------------------------------
    # Internal lifecycle
    # ------------------------------------------------------------------

    def _start(self) -> None:
        """Load profiles and start the worker thread + streaming engine."""
        # Redirect profile module to human store (never touches synthetic DB).
        sp._STORE_PATH = self._human_store_path
        self._profiles = sp.load_profiles()

        self._worker = _IdentificationWorker(
            utterance_q=self._utt_q,
            result_q=self._result_q,
            profiles=self._profiles,
            threshold=self._threshold,
        )
        self._worker.start()
        # Start microphone stream (blocks until PortAudio opens successfully).
        self._segmenter.start()

    def _stop(self) -> None:
        """Stop the microphone stream and flush the worker thread."""
        self._segmenter.stop()
        # Send shutdown sentinel to worker.
        self._utt_q.put(None)
        if self._worker is not None:
            self._worker.join(timeout=10.0)
            self._worker = None

    # ------------------------------------------------------------------
    # Public generator
    # ------------------------------------------------------------------

    def iter_results(self) -> Generator[IdentificationResult, None, None]:
        """Yield ``IdentificationResult`` objects as utterances complete.

        Runs until ``stop()`` is called (e.g. via Ctrl+C / context-manager
        ``__exit__``).  The microphone stream and worker thread must already be
        running (use as a context manager or call ``_start()`` first).
        """
        # Drain utterances from the streaming engine and hand them to the
        # worker queue.  iter_utterances() blocks until stop() is called.
        feeder = threading.Thread(
            target=self._feed_worker, daemon=True, name="UtteranceFeeder"
        )
        feeder.start()

        while True:
            result = self._result_q.get()
            if result is None:
                break
            yield result

        feeder.join(timeout=5.0)

    def _feed_worker(self) -> None:
        """Enumerate utterances from the segmenter and enqueue them."""
        for utt in self._segmenter.iter_utterances():
            self._utt_q.put(utt)
        # Signal end-of-stream to the worker.
        self._utt_q.put(None)

    # ------------------------------------------------------------------
    # Convenience properties
    # ------------------------------------------------------------------

    @property
    def enrolled_speakers(self) -> list:
        """Return the list of currently loaded speaker names."""
        return list(self._profiles.keys())

    @property
    def profile_count(self) -> int:
        """Number of enrolled human profiles loaded at startup."""
        return len(self._profiles)
