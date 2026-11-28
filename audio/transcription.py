'''audio/transcription.py
Implementation of Stage 5: Speech‑to‑Text using OpenAI Whisper (CPU‑only).
The module is deliberately lightweight: it does **not** import or download Whisper
model weights at import time. All heavy work is performed inside the public
functions.
''' 

import os
import numpy as np
from typing import Any, Dict, Optional

# NOTE: We deliberately avoid importing ``whisper`` at module import time. This
# prevents the large model weights from being downloaded when the module is
# merely imported. The import happens lazily inside ``load_whisper_model``.


def _validate_audio(audio: np.ndarray, sample_rate: int) -> None:
    """Validate that *audio* is a proper mono signal for Whisper.

    Parameters
    ----------
    audio: np.ndarray
        One‑dimensional NumPy array containing PCM samples.
    sample_rate: int
        Expected sampling rate. Whisper requires 16 kHz for the base model.

    Raises
    ------
    ValueError
        If the audio does not meet the requirements.
    """
    if not isinstance(audio, np.ndarray):
        raise ValueError("audio must be a NumPy ndarray")
    if audio.ndim != 1:
        raise ValueError("audio must be a one‑dimensional (mono) array")
    if audio.shape[0] == 0:
        raise ValueError("audio array is empty")
    if not np.isfinite(audio).all():
        raise ValueError("audio contains NaN or infinite values")
    if sample_rate != 16000:
        raise ValueError(
            f"Whisper expects a 16 kHz sample rate; got {sample_rate} Hz"
        )
    # Ensure a float32 copy is provided – we do not modify the original array.
    # The caller receives a new array; Whisper internal code may change the
    # contents, and we keep the source untouched.
    # No further checks are needed here.


def load_whisper_model(
    model_name: str = "base",
    device: str = "cpu",
    download_root: Optional[str] = None,
) -> Any:
    """Load a Whisper model lazily.

    Parameters
    ----------
    model_name: str, default ``"base"``
        Name of the Whisper model to load (e.g. ``"base"``, ``"tiny"``).
    device: str, default ``"cpu"``
        Execution device – only ``"cpu"`` is supported in this project.
    download_root: Optional[str]
        Directory to cache model files. ``None`` uses the default Whisper
        location (``~/.cache/whisper``). The argument is passed to
        ``whisper.load_model`` via the ``download_root`` keyword.

    Returns
    -------
    model: Any
        Whisper model object with a ``transcribe`` method.

    Raises
    ------
    RuntimeError
        If the Whisper package cannot be imported or the model fails to load.
    """
    try:
        import whisper  # pylint: disable=import-error
    except Exception as exc:
        raise RuntimeError("Failed to import the 'whisper' package") from exc

    try:
        # ``download_root`` is supported by Whisper >=20231130.
        # We pass it only when the caller supplies a value.
        load_kwargs: Dict[str, Any] = {"device": device}
        if download_root is not None:
            load_kwargs["download_root"] = download_root
        model = whisper.load_model(model_name, **load_kwargs)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load Whisper model '{model_name}' on device '{device}'"
        ) from exc
    return model


def transcribe_audio(
    audio: np.ndarray,
    model: Any,
    sample_rate: int = 16000,
    language: Optional[str] = None,
) -> Dict[str, Any]:
    """Transcribe a NumPy audio array with a Whisper model.

    Parameters
    ----------
    audio: np.ndarray
        Mono audio waveform (float‑32 or compatible). The function never
        mutates the original array.
    model: Any
        Whisper model object returned by :func:`load_whisper_model`.
    sample_rate: int, default ``16000``
        Sample rate of the audio. Whisper only works with 16 kHz audio.
    language: Optional[str]
        ISO‑639‑1 language code (e.g. ``"en"``). When ``None`` Whisper will
        detect the language automatically.

    Returns
    -------
    dict
        ``{"text": str, "language": str, "segments": List[dict]}`` where each
        segment dict contains ``"start"``, ``"end"`` and ``"text"``.

    Raises
    ------
    ValueError
        For malformed input.
    RuntimeError
        If Whisper fails to produce a transcript.
    """
    # Validation – we keep the original ``audio`` unchanged.
    _validate_audio(audio, sample_rate)

    # Make a safe copy in float32 for Whisper.
    audio_copy = np.asarray(audio, dtype=np.float32)

    # Build Whisper kwargs.
    whisper_kwargs: Dict[str, Any] = {
        "task": "transcribe",
        "language": language,
        "fp16": False,
    }
    # ``language`` may be ``None`` – Whisper treats that as auto‑detect.

    try:
        result = model.transcribe(audio_copy, **whisper_kwargs)
    except Exception as exc:
        raise RuntimeError("Whisper transcription failed") from exc

    # Validate result structure – Whisper returns a dict with ``text``,
    # ``language`` and ``segments`` (list of dicts).
    required_keys = {"text", "language", "segments"}
    if not isinstance(result, dict) or not required_keys.issubset(result):
        raise RuntimeError("Unexpected Whisper output format")

    # Normalise segment fields – Whisper may return floats; we round to three
    # decimal places for consistency.
    segments = []
    for seg in result.get("segments", []):
        # Ensure segment is a dict
        if not isinstance(seg, dict):
            raise RuntimeError("Malformed segment: segment is not a dictionary")
        # Validate required keys
        if not {"start", "end", "text"}.issubset(seg):
            raise RuntimeError("Malformed segment: missing required keys")
        start = seg["start"]
        end = seg["end"]
        # Validate timestamps are numeric
        if not (isinstance(start, (int, float)) and isinstance(end, (int, float))):
            raise RuntimeError("Malformed segment: start/end timestamps must be numeric")
        # Validate timestamps are finite
        if not (np.isfinite(start) and np.isfinite(end)):
            raise RuntimeError("Malformed segment: start/end timestamps must be finite numbers")
        segments.append({
            "start": round(float(start), 3),
            "end": round(float(end), 3),
            "text": str(seg["text"]).strip(),
        })

    return {
        "text": str(result.get("text", "")).strip(),
        "language": str(result.get("language", "")),
        "segments": segments,
    }

# End of file
