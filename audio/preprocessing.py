"""Audio preprocessing utilities for Voice Identity Engine.

This module provides a small, reusable pipeline that validates raw audio,
removes DC offset, normalises amplitude, and optionally trims leading/trailing
silence using the simple energy‑based VAD from :mod:`audio.vad`.

All functions work on 1‑D NumPy arrays (float32 or float64) and preserve the
original data – a new array is returned each step.
"""

from __future__ import annotations

import numpy as np
from typing import Tuple, Dict, Any

# Re‑use the baseline VAD implementation
from audio.vad import detect_speech


def validate_audio(audio: np.ndarray, samplerate: int) -> None:
    """Validate a NumPy audio buffer.

    Parameters
    ----------
    audio: np.ndarray
        1‑D audio samples.
    samplerate: int
        Sample rate in Hz.

    Raises
    ------
    ValueError
        If ``audio`` is not a NumPy array, is not 1‑D, contains NaN/Inf, or if
        ``samplerate`` is not a positive integer.
    """
    if not isinstance(audio, np.ndarray):
        raise ValueError("audio must be a NumPy ndarray")
    if audio.ndim != 1:
        raise ValueError("audio must be a 1‑dimensional array")
    if not isinstance(samplerate, int) or samplerate <= 0:
        raise ValueError("samplerate must be a positive integer")
    if audio.size > 0 and not np.all(np.isfinite(audio)):
        raise ValueError("audio contains NaN or infinite values")
    # Empty audio is allowed – downstream steps will handle it gracefully.


def normalize_audio(audio: np.ndarray) -> np.ndarray:
    """Return a normalised copy of *audio*.

    The maximum absolute amplitude is scaled to 1.0.  If the input is silent
    (max amplitude == 0) the function returns a copy unchanged to avoid division
    by zero.
    """
    # Work on a copy to preserve the original buffer.
    out = np.copy(audio)
    if out.size == 0:
        return out
    max_abs = np.max(np.abs(out))
    if max_abs == 0:
        return out
    out = out / max_abs
    # Ensure float32 output for consistency with the rest of the pipeline.
    return out.astype(np.float32, copy=False)


def remove_dc_offset(audio: np.ndarray) -> np.ndarray:
    """Subtract the mean (DC offset) from *audio* and return a new array.

    The operation is safe for empty arrays – they are returned unchanged.
    """
    if audio.size == 0:
        return np.copy(audio)
    mean_val = float(np.mean(audio))
    return (audio - mean_val).astype(np.float32, copy=False)


def trim_silence(
    audio: np.ndarray,
    samplerate: int,
    *,
    frame_duration: float = 0.02,
    hop_duration: float = 0.01,
    threshold: float = 0.01,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Trim leading and trailing silence using the RMS‑energy VAD.

    Parameters
    ----------
    audio: np.ndarray
        Input audio (1‑D).
    samplerate: int
        Sample rate in Hz.
    frame_duration, hop_duration, threshold:
        Passed through to :func:`audio.vad.detect_speech`.

    Returns
    -------
    Tuple[np.ndarray, dict]
        ``(trimmed_audio, metadata)`` where ``metadata`` contains:

        * ``trimmed`` (bool) – whether any silence was removed.
        * ``start_sec`` (float) – start timestamp of the retained speech.
        * ``end_sec`` (float) – end timestamp of the retained speech.
    """
    if audio.size == 0:
        # Nothing to trim.
        meta = {"trimmed": False, "start_sec": 0.0, "end_sec": 0.0}
        return np.copy(audio), meta

    vad_results = detect_speech(
        audio,
        samplerate=samplerate,
        frame_duration=frame_duration,
        hop_duration=hop_duration,
        threshold=threshold,
    )
    # Find first and last frames marked as speech.
    speech_frames = [r for r in vad_results if r[2]]
    if not speech_frames:
        # Entire signal is silence.
        meta = {"trimmed": True, "start_sec": 0.0, "end_sec": 0.0}
        return np.empty(0, dtype=np.float32), meta

    start_sec = speech_frames[0][0]
    end_sec = speech_frames[-1][1]

    # Compute start and end indices using floor/ceil to include the whole speech region

    start_idx = int(np.floor(start_sec * samplerate))
    end_idx = int(np.ceil(end_sec * samplerate))
    start_idx = max(0, min(start_idx, audio.shape[0]))
    end_idx = max(start_idx, min(end_idx, audio.shape[0]))
    trimmed = audio[start_idx:end_idx]
    meta = {
        "trimmed": True,
        "start_sec": start_sec,
        "end_sec": end_sec,
    }
    return trimmed.astype(np.float32, copy=False), meta


def preprocess_audio(
    audio: np.ndarray,
    samplerate: int,
    *,
    trim: bool = True,
    vad_kwargs: dict | None = None,
) -> Tuple[np.ndarray, dict]:
    """Full preprocessing pipeline.

    Steps performed (in order):
    1. Validation – raises if input is malformed.
    2. DC offset removal.
    3. Normalisation to ``[-1, 1]`` (float32).
    4. Optional silence trimming using the VAD.

    Parameters
    ----------
    audio: np.ndarray
        Raw audio samples.
    samplerate: int
        Sample rate in Hz.
    trim: bool, default True
        Whether to invoke :func:`trim_silence`.
    vad_kwargs: dict or None
        Additional keyword arguments forwarded to ``detect_speech`` when trimming.

    Returns
    -------
    Tuple[np.ndarray, dict]
        ``(processed_audio, metadata)``.  Metadata includes:
        * ``original_duration`` – length of the input in seconds.
        * ``sample_rate`` – as supplied.
        * ``dc_removed`` – bool, always True (function always runs).
        * ``normalized`` – bool, True unless the signal was silent.
        * ``trimmed`` – bool, whether silence was removed.
        * ``trim_start`` / ``trim_end`` – timestamps in seconds (0.0 if not trimmed).
    """
    # 0. Validate input
    validate_audio(audio, samplerate)

    # 1. Compute original duration
    original_duration = audio.shape[0] / samplerate if samplerate else 0.0

    # 2. DC offset removal (returns a new array)
    audio_dc = remove_dc_offset(audio)

    # 3. Normalisation (returns a new float32 array)
    audio_norm = normalize_audio(audio_dc)

    # 4. Build base metadata
    metadata = {
        "original_duration": original_duration,
        "sample_rate": samplerate,
        "dc_removed": True,
        "normalized": audio_norm.size > 0 and audio_norm.max() != 0,
        "trimmed": False,
        "trim_start": 0.0,
        "trim_end": original_duration,
    }

    # 5. Handle completely empty audio after normalisation
    if audio_norm.size == 0:
        metadata.update({"normalized": False, "trimmed": False, "trim_start": 0.0, "trim_end": 0.0})
        return audio_norm.astype(np.float32, copy=False), metadata

    # 6. Optional silence trimming
    if trim:
        vad_kwargs = vad_kwargs or {}
        trimmed, trim_meta = trim_silence(audio_norm, samplerate, **vad_kwargs)
        metadata.update(
            {
                "trimmed": trim_meta["trimmed"],
                "trim_start": trim_meta["start_sec"],
                "trim_end": trim_meta["end_sec"],
            }
        )
        return trimmed, metadata
    else:
        return audio_norm, metadata

"""End of audio/preprocessing.py"""
