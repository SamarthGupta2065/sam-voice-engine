"""Simple energy‑based Voice Activity Detection (VAD).

This module provides a **baseline** VAD that works by measuring the RMS (root‑mean‑square)
energy of short audio frames.  It is deliberately lightweight and **not** meant for
production‑grade speech detection – it merely distinguishes loud (speech‑like)
segments from silence.

Typical usage::

    from audio.vad import detect_speech
    timestamps = detect_speech(signal, samplerate=16000)
    # timestamps is a list of (start_sec, end_sec, is_speech) tuples

The implementation relies only on NumPy, so no external VAD libraries are
required.
"""

from __future__ import annotations

import numpy as np
from typing import List, Tuple


def _rms(frame: np.ndarray) -> float:
    """Return the RMS energy of a 1‑D NumPy audio frame.

    Parameters
    ----------
    frame: np.ndarray
        Audio samples (float32 or float64).  Empty frames return ``0.0``.
    """
    if frame.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))


def _frame_generator(
    audio: np.ndarray,
    frame_size: int,
    hop_size: int,
) -> Tuple[int, np.ndarray]:
    """Yield ``(start_index, frame)`` pairs for a given audio array.

    Parameters
    ----------
    audio: np.ndarray
        1‑D audio signal.
    frame_size: int
        Number of samples per frame.
    hop_size: int
        Number of samples to advance between frames.
    """
    if frame_size <= 0 or hop_size <= 0:
        raise ValueError("frame_size and hop_size must be positive integers")
    if audio.ndim != 1:
        raise ValueError("audio must be a 1‑dimensional NumPy array")

    total = audio.shape[0]
    start = 0
    while start < total:
        end = start + frame_size
        frame = audio[start:end]
        yield start, frame
        start += hop_size


def detect_speech(
    audio: np.ndarray,
    *,
    samplerate: int = 16000,
    frame_duration: float = 0.02,
    hop_duration: float = 0.01,
    threshold: float = 0.01,
) -> List[Tuple[float, float, bool]]:
    """Detect speech‑like frames in *audio* using RMS energy.

    Parameters
    ----------
    audio: np.ndarray
        1‑D array of audio samples (float32/float64).  Empty input returns an
        empty list.
    samplerate: int, default 16000
        Samples per second of *audio*.
    frame_duration: float, default 0.02
        Length of each analysis frame in seconds.
    hop_duration: float, default 0.01
        Step size between successive frames in seconds.
    threshold: float, default 0.01
        Minimum RMS energy (relative to the maximal absolute sample value) that
        a frame must exceed to be considered speech‑like.

    Returns
    -------
    List[Tuple[float, float, bool]]
        A list of ``(start_sec, end_sec, is_speech)`` tuples for each frame.
        ``is_speech`` is ``True`` when the frame's RMS exceeds *threshold*.
    """
    if samplerate <= 0:
        raise ValueError("samplerate must be a positive integer")
    if frame_duration <= 0 or hop_duration <= 0:
        raise ValueError("frame_duration and hop_duration must be positive numbers")
    if threshold < 0:
        raise ValueError("threshold must be non‑negative")

    if audio.size == 0:
        return []
    if audio.ndim != 1:
        raise ValueError("audio must be a 1‑dimensional NumPy array")

    frame_size = int(round(frame_duration * samplerate))
    hop_size = int(round(hop_duration * samplerate))
    if frame_size == 0:
        raise ValueError("frame_duration is too small for the given samplerate")
    if hop_size == 0:
        raise ValueError("hop_duration is too small for the given samplerate")

    # Normalise audio to the range [-1, 1] if it appears to be integer PCM.
    if np.issubdtype(audio.dtype, np.integer):
        # Assume 16‑bit PCM if max abs value > 1
        max_val = np.max(np.abs(audio))
        if max_val > 1:
            audio = audio.astype(np.float32) / max_val

    results: List[Tuple[float, float, bool]] = []
    for start_idx, frame in _frame_generator(audio, frame_size, hop_size):
        rms_val = _rms(frame)
        # Normalise RMS relative to the maximal absolute sample value (<=1 after the
        # optional integer normalisation above).  This makes the *threshold* intuitive.
        is_speech = rms_val > threshold
        start_sec = start_idx / samplerate
        end_sec = (start_idx + len(frame)) / samplerate
        results.append((start_sec, end_sec, is_speech))
    return results
