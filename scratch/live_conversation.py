"""Live conversation transcription with speaker identification — Stage 9C.

Connects:
- Continuous microphone streaming: audio.streaming (StreamingVADSegmenter)
- Audio preprocessing: audio.preprocessing (preprocess_audio)
- Speaker recognition: audio.speaker_recognition (ECAPA-TDNN)
- Human profile database: speaker_profiles_human.pkl (isolated)
- Speech-to-text: audio.transcription (Whisper Base CPU)

Outputs live conversation turns in terminal:
    [00:03 - 00:06] sam: Hello everyone.
    [00:07 - 00:10] zig: Hi, how are you?
    [00:11 - 00:14] UNKNOWN: I am here.

All audio is processed strictly in-memory. No raw audio files are written to disk.
"""

from __future__ import annotations

import os
import sys
import time
import signal
import queue
import threading
from pathlib import Path
from typing import Dict, Generator, NamedTuple, Optional, Any

import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio.streaming import StreamingVADSegmenter, Utterance
from audio import preprocessing as pp
from audio import speaker_recognition as sr
from audio import speaker_profiles as sp
from audio import transcription as tr

# Path configuration
HUMAN_STORE_PATH = PROJECT_ROOT / "speaker_profiles_human.pkl"
WHISPER_MODELS_DIR = PROJECT_ROOT / "models" / "whisper"
MATCH_THRESHOLD = 0.75
SAMPLE_RATE = 16000
MIN_SPEECH_SECONDS_FOR_EMBEDDING = 0.5
DEFAULT_LANGUAGE = "en"


class ConversationEntry(NamedTuple):
    """Represents a processed conversation turn."""
    utterance_id: int
    start_time: float
    end_time: float
    duration: float
    speaker: str           # Enrolled speaker name or "UNKNOWN"
    text: str              # Transcribed text or error description
    similarity: float      # Cosine similarity score
    is_match: bool         # True if similarity >= threshold
    skipped: bool          # True if utterance had no usable audio
    skip_reason: str       # Reason if skipped
    inference_ms: float    # Processing latency in ms


def format_time(seconds: float) -> str:
    """Format seconds into MM:SS format."""
    total_seconds = max(0, int(round(seconds)))
    mins = total_seconds // 60
    secs = total_seconds % 60
    return f"{mins:02d}:{secs:02d}"


def format_entry(entry: ConversationEntry) -> str:
    """Format a ConversationEntry into the required terminal display string."""
    start_str = format_time(entry.start_time)
    end_str = format_time(entry.end_time)
    return f"[{start_str} - {end_str}] {entry.speaker}: {entry.text}"


def process_utterance(
    utt: Utterance,
    profiles: Dict[str, np.ndarray],
    whisper_model: Any,
    threshold: float = MATCH_THRESHOLD,
    sample_rate: int = SAMPLE_RATE,
    language: Optional[str] = DEFAULT_LANGUAGE,
) -> Optional[ConversationEntry]:
    """Process a single utterance: extract speaker identity and transcribe with Whisper.

    Parameters
    ----------
    utt:
        Segmented utterance from StreamingVADSegmenter.
    profiles:
        Preloaded human speaker profiles {name: (192,) float32 embedding}.
    whisper_model:
        Preloaded Whisper model.
    threshold:
        Cosine similarity threshold for a confirmed match.
    sample_rate:
        Audio sample rate (16000 Hz).
    language:
        Language code for Whisper transcription (default 'en'). Prevents foreign
        hallucinations on short audio segments while retaining natural transcription.

    Returns
    -------
    ConversationEntry or None:
        Returns ConversationEntry with speaker and text, or skipped entry if unusable.
    """
    t0 = time.monotonic()

    # Basic audio validation
    if (
        not isinstance(utt.audio, np.ndarray)
        or utt.audio.size == 0
        or not np.all(np.isfinite(utt.audio))
        or float(np.max(np.abs(utt.audio))) == 0.0
    ):
        return ConversationEntry(
            utterance_id=utt.utterance_id,
            start_time=utt.start_time,
            end_time=utt.end_time,
            duration=utt.duration,
            speaker="UNKNOWN",
            text="",
            similarity=0.0,
            is_match=False,
            skipped=True,
            skip_reason="Empty or completely silent audio",
            inference_ms=0.0,
        )

    # ------------------------------------------------------------------
    # Step 1: Preprocessing & Speaker Recognition
    # ------------------------------------------------------------------
    speaker = "UNKNOWN"
    similarity = 0.0
    is_match = False
    spk_error = None

    try:
        proc_audio, _meta = pp.preprocess_audio(utt.audio, samplerate=sample_rate, trim=True)
        proc_duration = proc_audio.size / sample_rate

        if proc_audio.size == 0 or proc_duration < MIN_SPEECH_SECONDS_FOR_EMBEDDING:
            spk_error = f"Speech duration too short for speaker recognition ({proc_duration:.2f}s < {MIN_SPEECH_SECONDS_FOR_EMBEDDING:.2f}s)"
        elif not profiles:
            spk_error = "No enrolled human profiles available"
        else:
            emb = sr.extract_embedding(proc_audio, sample_rate=sample_rate)
            best_id: Optional[str] = None
            best_score = -1.0
            for spk_name, prof_emb in profiles.items():
                score = float(np.dot(emb, prof_emb))
                if score > best_score:
                    best_score = score
                    best_id = spk_name

            similarity = round(best_score, 4)
            if best_score >= threshold and best_id is not None:
                speaker = best_id
                is_match = True
            else:
                speaker = "UNKNOWN"
                is_match = False
    except Exception as exc:
        spk_error = f"Speaker recognition error: {exc}"
        speaker = "UNKNOWN"
        similarity = 0.0
        is_match = False

    # ------------------------------------------------------------------
    # Step 2: Whisper Transcription
    # ------------------------------------------------------------------
    # Remove DC offset and normalize amplitude for Whisper to prevent
    # hardware DC bias from compressing the log-mel dynamic range.
    transcription_text = ""
    tr_error = None

    try:
        audio_dc = pp.remove_dc_offset(utt.audio)
        audio_for_whisper = pp.normalize_audio(audio_dc)

        tr_res = tr.transcribe_audio(
            audio_for_whisper,
            whisper_model,
            sample_rate=sample_rate,
            language=language,
        )
        transcription_text = tr_res.get("text", "").strip()
    except Exception as exc:
        tr_error = f"[Transcription Error: {exc}]"

    elapsed_ms = (time.monotonic() - t0) * 1000.0

    # ------------------------------------------------------------------
    # Step 3: Combine Results
    # ------------------------------------------------------------------
    if tr_error is not None:
        # Transcription failed
        final_text = tr_error
        return ConversationEntry(
            utterance_id=utt.utterance_id,
            start_time=utt.start_time,
            end_time=utt.end_time,
            duration=utt.duration,
            speaker=speaker,
            text=final_text,
            similarity=similarity,
            is_match=is_match,
            skipped=False,
            skip_reason=spk_error or "",
            inference_ms=round(elapsed_ms, 1),
        )

    # Transcription succeeded
    if not transcription_text:
        # Empty transcription
        if is_match:
            final_text = "(inaudible)"
        else:
            # Both speaker unknown and no words transcribed -> skip noise burst
            return ConversationEntry(
                utterance_id=utt.utterance_id,
                start_time=utt.start_time,
                end_time=utt.end_time,
                duration=utt.duration,
                speaker="UNKNOWN",
                text="",
                similarity=similarity,
                is_match=False,
                skipped=True,
                skip_reason="No speech text detected",
                inference_ms=round(elapsed_ms, 1),
            )
    else:
        final_text = transcription_text

    return ConversationEntry(
        utterance_id=utt.utterance_id,
        start_time=utt.start_time,
        end_time=utt.end_time,
        duration=utt.duration,
        speaker=speaker,
        text=final_text,
        similarity=similarity,
        is_match=is_match,
        skipped=False,
        skip_reason=spk_error or "",
        inference_ms=round(elapsed_ms, 1),
    )


class LiveConversationEngine:
    """Producer-consumer live conversation engine.

    Connects StreamingVADSegmenter to ECAPA-TDNN and Whisper Base without
    blocking audio streaming.
    """

    def __init__(
        self,
        human_store_path: Path = HUMAN_STORE_PATH,
        whisper_models_dir: Path = WHISPER_MODELS_DIR,
        threshold: float = MATCH_THRESHOLD,
        vad_threshold: float = 0.015,
        silence_hangover: float = 0.8,
        min_speech_duration: float = 0.4,
        pre_speech_padding: float = 0.2,
        queue_maxsize: int = 64,
        language: Optional[str] = DEFAULT_LANGUAGE,
    ) -> None:
        self.human_store_path = Path(human_store_path)
        self.whisper_models_dir = Path(whisper_models_dir)
        self.threshold = threshold
        self.queue_maxsize = queue_maxsize
        self.language = language

        self.segmenter = StreamingVADSegmenter(
            samplerate=SAMPLE_RATE,
            chunk_duration=0.03,
            vad_threshold=vad_threshold,
            silence_hangover=silence_hangover,
            min_speech_duration=min_speech_duration,
            pre_speech_padding=pre_speech_padding,
        )

        self._utt_queue: queue.Queue[Optional[Utterance]] = queue.Queue(maxsize=queue_maxsize)
        self._result_queue: queue.Queue[Optional[ConversationEntry]] = queue.Queue()

        self._feeder_thread: Optional[threading.Thread] = None
        self._worker_thread: Optional[threading.Thread] = None

        self.profiles: Dict[str, np.ndarray] = {}
        self.whisper_model: Any = None
        self._running = False
        self.dropped_utterances = 0

    def load_resources(self) -> None:
        """Load human speaker profiles and Whisper model once per session."""
        if not self.human_store_path.is_file():
            raise FileNotFoundError(
                f"Human profile database not found at '{self.human_store_path}'. "
                f"Please run scratch/enroll_human_speaker.py first."
            )

        # Strictly point speaker profile storage to the human store
        sp._STORE_PATH = self.human_store_path
        self.profiles = sp.load_profiles()

        # Load Whisper Base from verified local checkpoint
        download_root = str(self.whisper_models_dir) if self.whisper_models_dir.is_dir() else None
        self.whisper_model = tr.load_whisper_model(
            model_name="base",
            device="cpu",
            download_root=download_root,
        )

        # Warm up ECAPA recognizer singleton
        sr.get_recognizer()

    def start(self) -> None:
        """Start streaming and processing worker threads."""
        if self._running:
            return
        self._running = True

        # Start background worker thread
        self._worker_thread = threading.Thread(
            target=self._worker_loop,
            name="ConversationWorker",
            daemon=True,
        )
        self._worker_thread.start()

        # Start microphone segmenter stream
        self.segmenter.start()

        # Start feeder thread to pull utterances from segmenter into queue
        self._feeder_thread = threading.Thread(
            target=self._feeder_loop,
            name="UtteranceFeeder",
            daemon=True,
        )
        self._feeder_thread.start()

    def _feeder_loop(self) -> None:
        """Continuously pulls utterances from segmenter and puts them onto the worker queue."""
        try:
            for utt in self.segmenter.iter_utterances():
                if not self._running:
                    break
                try:
                    self._utt_queue.put(utt, timeout=0.5)
                except queue.Full:
                    self.dropped_utterances += 1
                    print(
                        f"\n⚠️ [Queue Full] Dropped utterance #{utt.utterance_id}. "
                        f"Inference latency is high.",
                        file=sys.stderr,
                    )
        finally:
            # Signal worker that no more utterances are arriving
            self._utt_queue.put(None)

    def _worker_loop(self) -> None:
        """Processes queued utterances sequentially, preserving chronological order."""
        while True:
            utt = self._utt_queue.get()
            if utt is None:
                # End-of-stream sentinel
                self._result_queue.put(None)
                break

            # Backlog warning if queue has built up
            qsize = self._utt_queue.qsize()
            if qsize > 4:
                print(
                    f"\n⚠️ [Backlog Warning] {qsize} utterances waiting in queue...",
                    file=sys.stderr,
                )

            entry = process_utterance(
                utt=utt,
                profiles=self.profiles,
                whisper_model=self.whisper_model,
                threshold=self.threshold,
                sample_rate=SAMPLE_RATE,
                language=self.language,
            )
            if entry is not None:
                self._result_queue.put(entry)

    def iter_entries(self) -> Generator[ConversationEntry, None, None]:
        """Yield completed conversation entries as they are processed."""
        while True:
            entry = self._result_queue.get()
            if entry is None:
                break
            yield entry

    def stop(self) -> None:
        """Stop microphone stream and cleanly shut down worker threads."""
        self._running = False
        self.segmenter.stop()

        if self._feeder_thread is not None and self._feeder_thread.is_alive():
            self._feeder_thread.join(timeout=3.0)
            self._feeder_thread = None

        if self._worker_thread is not None and self._worker_thread.is_alive():
            self._worker_thread.join(timeout=5.0)
            self._worker_thread = None

    def __enter__(self) -> "LiveConversationEngine":
        self.load_resources()
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()


def main():
    print("=" * 60)
    print("SAM VOICE IDENTITY ENGINE")
    print("=" * 60)

    engine = LiveConversationEngine(
        human_store_path=HUMAN_STORE_PATH,
        whisper_models_dir=WHISPER_MODELS_DIR,
        threshold=MATCH_THRESHOLD,
    )

    try:
        # Load models and human profiles once at startup
        engine.load_resources()
        print("Speaker database: Loaded")
        enrolled_names = list(engine.profiles.keys())
        print(f"Enrolled speakers: {enrolled_names}")
        print("Whisper: Loaded")
        print("Microphone: Waiting")
    except Exception as exc:
        print(f"❌ Initialization failed: {exc}")
        sys.exit(1)

    print("-" * 60)
    input("Press ENTER to start live conversation...")

    # Set up graceful Ctrl+C handling
    def _sigint_handler(signum, frame):
        print("\n\n🔴 Stopping live conversation... (flushing queued speech)")
        engine.stop()

    signal.signal(signal.SIGINT, _sigint_handler)

    print("\nLIVE CONVERSATION\n")

    try:
        engine.start()
        for entry in engine.iter_entries():
            if not entry.skipped:
                # Display output in exact required format:
                # [00:03 - 00:06] sam: Hello everyone.
                print(format_entry(entry) + "\n")
    except KeyboardInterrupt:
        pass
    finally:
        engine.stop()
        print("Stream closed. Conversation session ended.")


if __name__ == "__main__":
    main()
