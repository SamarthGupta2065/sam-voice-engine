'''speechbrain speaker recognition utilities

This module provides a thin wrapper around SpeechBrain's ECAPA‑TDNN pretrained
model (``speechbrain/spkrec-ecapa-voxceleb``).  It is deliberately minimal –
the surrounding preprocessing pipeline (``audio.preprocess``) already ensures
that audio is 16 kHz, mono, float32 and trimmed – so the functions here focus on
validation, safe inference and a stable API.

The public API consists of:

* ``get_recognizer()`` – lazy‑loads a singleton :class:`speechbrain.inference.speaker.SpeakerRecognition`
  instance.  The first call downloads the checkpoint to ``~/.cache/speechbrain_ecapa``
  (expanded via :pyfunc:`pathlib.Path.home`). Subsequent calls reuse the cached
  model – no network traffic.

* ``extract_embedding(audio: np.ndarray, sample_rate: int) -> np.ndarray`` –
  validates the input and returns a L2‑normalised 192‑dim embedding.

All functions raise explicit ``ValueError`` messages for user‑error conditions
(e.g. wrong sample‑rate, empty array, non‑finite values).  The module imports
``torch`` lazily to avoid import‑time overhead when the functionality is not
used.
'''  

import os
from pathlib import Path
from typing import Optional

import numpy as np

# Lazy imports – they are only needed when a recogniser is requested.
_torch: Optional[object] = None
_SpeakerRecognition: Optional[object] = None
_recognizer_instance: Optional[object] = None


def _import_torch() -> None:
    """Import ``torch`` on demand.

    The surrounding virtual environment already contains a CPU‑only build.
    Importing inside a helper keeps the module import cheap when the speaker
    functionality is not exercised (e.g. during earlier stages).
    """
    global _torch
    if _torch is None:
        import torch  # type: ignore
        _torch = torch


def _load_recognizer() -> "SpeakerRecognition":
    """Create (or retrieve) a singleton ``SpeakerRecognition`` instance.

    The model is downloaded once to ``Path.home() / ".cache" / "speechbrain_ecapa"``.
    ``run_opts`` forces CPU execution – the environment does not have CUDA.
    """
    global _SpeakerRecognition, _recognizer_instance
    if _recognizer_instance is not None:
        return _recognizer_instance

    from speechbrain.inference.speaker import SpeakerRecognition  # type: ignore
    _SpeakerRecognition = SpeakerRecognition

    cache_dir = Path.home() / ".cache" / "speechbrain_ecapa"
    os.makedirs(cache_dir, exist_ok=True)

    _recognizer_instance = SpeakerRecognition.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(cache_dir),
        run_opts={"device": "cpu"},
    )
    return _recognizer_instance


def get_recognizer():
    """Public accessor for the recogniser singleton.

    Returns
    -------
    speechbrain.inference.speaker.SpeakerRecognition
        Ready‑to‑use recogniser.
    """
    return _load_recognizer()


def _validate_audio(audio: np.ndarray, sample_rate: int) -> None:
    """Validate that *audio* meets the preprocessing contract.

    Parameters
    ----------
    audio:
        1‑D ``float32`` waveform.
    sample_rate:
        Expected to be 16000 Hz.
    """
    if not isinstance(audio, np.ndarray):
        raise ValueError("Audio must be a NumPy ndarray.")
    if audio.ndim != 1:
        raise ValueError(f"Audio must be 1‑dimensional (got {audio.ndim}‑D).")
    if audio.dtype != np.float32:
        raise ValueError(
            f"Audio dtype must be float32 (got {audio.dtype})."
        )
    if audio.size == 0:
        raise ValueError("Audio array is empty.")
    if sample_rate != 16000:
        raise ValueError(
            f"Sample rate must be 16000 Hz for the ECAPA‑TDNN model; got {sample_rate}."
        )
    if not np.isfinite(audio).all():
        raise ValueError("Audio contains NaN or infinite values.")


def extract_embedding(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    """Extract a 192‑dim speaker embedding from *audio*.

    The function normalises the embedding to unit‑L2 length, which is the
    convention used by the ECAPA‑TDNN model and simplifies cosine‑similarity
    calculations.

    Raises
    ------
    ValueError
        If the input does not meet the required contract.
    RuntimeError
        If the underlying model fails unexpectedly.
    """
    _validate_audio(audio, sample_rate)
    _import_torch()
    recogniser = get_recognizer()
    try:
        # SpeechBrain expects a ``torch.Tensor``; ``float32`` matches torch's default.
        # Convert NumPy audio to a PyTorch tensor with a batch dimension.
        wav_tensor = _torch.from_numpy(audio).unsqueeze(0)  # shape: (1, time)
        # Ensure the tensor is float32 and on CPU.
        wav_tensor = wav_tensor.to(dtype=_torch.float32)
        embedding = recogniser.encode_batch(wav_tensor)
    except Exception as exc:
        raise RuntimeError(f"Failed to extract speaker embedding: {exc}") from exc

    # ``embedding`` is a torch Tensor of shape (1, D). Convert to NumPy.
    emb_np = embedding.squeeze().cpu().numpy()
    if emb_np.ndim != 1:
        raise RuntimeError(
            f"Unexpected embedding shape {emb_np.shape}, expected 1‑D vector."
        )
    if emb_np.size != 192:
        raise RuntimeError(
            f"Embedding dimension mismatch: expected 192, got {emb_np.size}."
        )
    if not np.isfinite(emb_np).all():
        raise RuntimeError("Embedding contains NaN or infinite values.")

    # L2‑normalise – the model already outputs normalised vectors but we guard
    # against numerical drift.
    norm = np.linalg.norm(emb_np)
    if norm == 0:
        raise RuntimeError("Embedding norm is zero; cannot normalise.")
    emb_norm = emb_np / norm
    return emb_norm.astype(np.float32)
