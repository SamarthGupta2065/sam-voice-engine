"""Real-time streaming audio capture and voice activity endpointing for Voice Identity Engine.

This module provides non-blocking continuous microphone streaming using
`sounddevice.InputStream` and segments speech into discrete utterance chunks
based on real-time energy VAD and configurable silence hangover duration.

All audio is held in-memory; no files are saved to disk.
"""

from __future__ import annotations

import time
import queue
from typing import Generator, NamedTuple, Optional
import numpy as np
import sounddevice as sd


class Utterance(NamedTuple):
    """Represents a segmented speech utterance."""
    utterance_id: int
    start_time: float   # Seconds from stream start
    end_time: float     # Seconds from stream start
    duration: float     # In seconds
    audio: np.ndarray   # 1-D float32 array at samplerate
    rms_energy: float   # RMS energy of the complete utterance


class StreamingVADSegmenter:
    """Continuous microphone stream segmenter using streaming energy VAD.

    Parameters
    ----------
    samplerate: int, default 16000
        Sampling rate in Hz (16 kHz matches ECAPA-TDNN and Whisper).
    chunk_duration: float, default 0.03
        Duration of each incoming audio buffer chunk in seconds (30 ms).
    vad_threshold: float, default 0.015
        RMS energy threshold to consider a chunk as speech.
    silence_hangover: float, default 0.6
        Silence duration in seconds required to declare speech completion.
    min_speech_duration: float, default 0.4
        Minimum duration in seconds to accept an utterance (filters clicks/coughs).
    pre_speech_padding: float, default 0.2
        Audio history in seconds preserved before speech onset to prevent clipping.
    """

    def __init__(
        self,
        samplerate: int = 16000,
        chunk_duration: float = 0.03,
        vad_threshold: float = 0.015,
        silence_hangover: float = 0.6,
        min_speech_duration: float = 0.4,
        pre_speech_padding: float = 0.2,
    ) -> None:
        self.samplerate = samplerate
        self.chunk_samples = int(round(chunk_duration * samplerate))
        self.vad_threshold = vad_threshold
        self.silence_hangover = silence_hangover
        self.min_speech_duration = min_speech_duration
        self.pre_speech_padding_samples = int(round(pre_speech_padding * samplerate))

        self._audio_queue: queue.Queue[Optional[np.ndarray]] = queue.Queue()
        self._stream: Optional[sd.InputStream] = None
        self._running = False
        self._stream_start_time = 0.0

    @staticmethod
    def _compute_rms(chunk: np.ndarray) -> float:
        if chunk.size == 0:
            return 0.0
        return float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info: dict, status: sd.CallbackFlags) -> None:
        """Callback invoked by PortAudio thread for each incoming buffer."""
        if not self._running:
            return
        # Copy to decouple from PortAudio internal buffer and ensure 1D float32
        chunk = indata[:, 0].copy()
        self._audio_queue.put(chunk)

    def start(self) -> None:
        """Start the continuous microphone stream."""
        if self._running:
            return
        self._running = True
        self._stream_start_time = time.monotonic()
        # Empty queue if needed
        while not self._audio_queue.empty():
            try:
                self._audio_queue.get_nowait()
            except queue.Empty:
                break

        try:
            self._stream = sd.InputStream(
                samplerate=self.samplerate,
                channels=1,
                dtype="float32",
                blocksize=self.chunk_samples,
                callback=self._audio_callback,
            )
            self._stream.start()
        except Exception as exc:
            self._running = False
            raise RuntimeError(f"Failed to open microphone stream: {exc}") from exc

    def stop(self) -> None:
        """Stop the continuous microphone stream."""
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            finally:
                self._stream = None
        # Signal queue termination
        self._audio_queue.put(None)

    def iter_utterances(self) -> Generator[Utterance, None, None]:
        """Generator that continuously yields detected speech utterances in real time.

        Yields
        ------
        Utterance
            NamedTuple with utterance_id, start_time, end_time, duration, audio, rms_energy.
        """
        if not self._running:
            self.start()

        pre_ring_buffer: list[np.ndarray] = []
        current_ring_samples = 0

        active_utterance_chunks: list[np.ndarray] = []
        in_speech = False
        silence_start_time: Optional[float] = None
        utterance_start_stream_time: float = 0.0
        utterance_counter = 0

        total_samples_processed = 0

        try:
            while self._running:
                try:
                    chunk = self._audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue

                if chunk is None:
                    break

                chunk_samples = chunk.size
                chunk_time = total_samples_processed / self.samplerate
                total_samples_processed += chunk_samples

                chunk_rms = self._compute_rms(chunk)
                is_speech_chunk = chunk_rms >= self.vad_threshold

                if not in_speech:
                    # Maintain pre-speech circular padding history
                    pre_ring_buffer.append(chunk)
                    current_ring_samples += chunk_samples
                    while current_ring_samples - pre_ring_buffer[0].size >= self.pre_speech_padding_samples:
                        current_ring_samples -= pre_ring_buffer.pop(0).size

                    if is_speech_chunk:
                        # Speech onset detected!
                        in_speech = True
                        active_utterance_chunks = list(pre_ring_buffer)
                        # Estimate start timestamp considering pre-padding
                        padding_duration = current_ring_samples / self.samplerate
                        utterance_start_stream_time = max(0.0, chunk_time - padding_duration)
                        silence_start_time = None
                else:
                    # Currently tracking an active speech turn
                    active_utterance_chunks.append(chunk)

                    if is_speech_chunk:
                        # Reset silence tracker since speaker is still vocalizing
                        silence_start_time = None
                    else:
                        # Silence within speech candidate
                        if silence_start_time is None:
                            silence_start_time = chunk_time

                        silence_duration = chunk_time - silence_start_time
                        if silence_duration >= self.silence_hangover:
                            # Speech offset detected (hangover expired)
                            in_speech = False

                            # Concatenate gathered audio chunks
                            utterance_audio = np.concatenate(active_utterance_chunks)
                            # Remove the trailing silence hangover while preserving a small
                            # post-speech padding (matching pre_speech_padding) so soft final
                            # consonants (e.g. /s/, /t/, /m/) and word endings are not clipped.
                            hangover_samples = int(round(self.silence_hangover * self.samplerate))
                            cut_samples = max(0, hangover_samples - self.pre_speech_padding_samples)
                            if utterance_audio.size > cut_samples:
                                utterance_audio = utterance_audio[:-cut_samples]

                            utterance_duration = utterance_audio.size / self.samplerate

                            if utterance_duration >= self.min_speech_duration:
                                utterance_counter += 1
                                end_stream_time = utterance_start_stream_time + utterance_duration
                                utt_rms = self._compute_rms(utterance_audio)
                                yield Utterance(
                                    utterance_id=utterance_counter,
                                    start_time=round(utterance_start_stream_time, 3),
                                    end_time=round(end_stream_time, 3),
                                    duration=round(utterance_duration, 3),
                                    audio=utterance_audio.astype(np.float32, copy=False),
                                    rms_energy=round(utt_rms, 4),
                                )

                            # Reset buffers for next utterance
                            active_utterance_chunks = []
                            pre_ring_buffer = []
                            current_ring_samples = 0
                            silence_start_time = None
        finally:
            self.stop()
