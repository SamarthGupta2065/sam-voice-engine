import numpy as np
import sounddevice as sd
from typing import Tuple

def record(duration: float = 5.0, samplerate: int = 16000) -> np.ndarray:
    """Record audio from the default microphone.

    Parameters
    ----------
    duration: float, optional
        Length of the recording in seconds. Default is 5 seconds.
    samplerate: int, optional
        Sample rate in Hz. ``sounddevice`` will attempt to set the device to this
        rate; if the device does not support it, an informative ``RuntimeError``
        is raised. Default is 16 kHz – a good compromise between quality and
        memory usage for speech‑related tasks.

    Returns
    -------
    np.ndarray
        A 1‑dimensional NumPy array of shape ``(samples,)`` containing the
        recorded mono audio as ``float32`` values in the range ``[-1.0, 1.0]``.

    Notes
    -----
    * The function **does not start recording automatically**; it runs only
      when called by user code.
    * Errors such as missing microphone, permission denial, or an unsupported
      sample rate are caught and re‑raised as ``RuntimeError`` with a clear
      message so the caller can handle them gracefully.
    """
    try:
        # Force mono (1 channel) as requested.
        sd.default.channels = 1
        sd.default.samplerate = samplerate
        # ``dtype='float32'`` gives us a NumPy‑compatible array directly.
        audio = sd.rec(int(duration * samplerate), dtype="float32")
        sd.wait()  # Block until recording finishes.
        return np.squeeze(audio)  # Flatten to a 1‑D array.
    except Exception as exc:
        raise RuntimeError(f"Failed to record audio: {exc}") from exc
