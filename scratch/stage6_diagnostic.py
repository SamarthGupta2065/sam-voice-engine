# Stage 6 Diagnostic – detailed audio \u0026 embedding analysis
"""Diagnostic script for ECAPA‑TDNN speaker recognition.

This script records three enrollment utterances and one test utterance from the
same consenting speaker, extracts embeddings, and prints a range of diagnostics:

* Recording duration, RMS, peak amplitude
* Embedding norm and shape
* Pair‑wise cosine similarities among enrollment embeddings
* Similarity of the test embedding to each enrollment embedding and to the
  averaged profile
* The final match decision using the library's default threshold (0.75)

All profiles are stored in a temporary directory; the real
`speaker_profiles.pkl` is never touched.

The script uses the same public APIs as the original Stage 6A script but also
applies the full preprocessing pipeline (`audio.preprocessing.preprocess_audio`)
so that recordings are comparable to the data used during model training.
"""

import sys
import os
import signal
import tempfile
import uuid
from pathlib import Path
import numpy as np

# Import project modules (ensure project root is on sys.path)
project_root = Path(r"E:/VoiceIdentityEngine")
if str(project_root) not in sys.path:
    sys.path.insert(0, str(project_root))

from audio import capture, speaker_recognition as sr, speaker_profiles as sp, preprocessing as pp

# ---------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------
def _handle_interrupt(signum, frame):  # pragma: no cover – user driven
    print("\nInterrupted by user – cleaning up and exiting.")
    sys.exit(1)

signal.signal(signal.SIGINT, _handle_interrupt)

def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio))))

def peak(audio: np.ndarray) -> float:
    return float(np.max(np.abs(audio)))

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# ---------------------------------------------------------------------
# Main workflow inside a temporary directory
# ---------------------------------------------------------------------
with tempfile.TemporaryDirectory() as tmpdir:
    # Redirect the internal storage path to the temporary location
    sp._STORE_PATH = Path(tmpdir) / "speaker_profiles.pkl"

    print("\n--- Enrollment phase ---")
    print("You will be asked to speak three *different* short sentences (≈5‑8 s each).")

    enroll_embeddings = []
    for i in range(1, 4):
        input(f"Press ENTER to start enrollment recording #{i} ...")
        try:
            raw = capture.record(duration=6.0, samplerate=16000)
        except Exception as e:
            print(f"Recording error: {e}")
            sys.exit(1)

        # Basic audio stats
        dur = raw.shape[0] / 16000
        print(f"  Duration: {dur:.2f}s, RMS: {rms(raw):.4f}, Peak: {peak(raw):.4f}")

        # Preprocess – validation, DC removal, normalisation, optional silence trim
        proc, meta = pp.preprocess_audio(raw, samplerate=16000, trim=True)
        print(f"  Preprocessing – trimmed: {meta['trimmed']}, start: {meta['trim_start']:.2f}s, end: {meta['trim_end']:.2f}s")

        try:
            emb = sr.extract_embedding(proc, sample_rate=16000)
        except Exception as e:
            print(f"Embedding error: {e}")
            sys.exit(1)
        enroll_embeddings.append(emb)
        print(f"  Embedding shape: {emb.shape}, norm: {np.linalg.norm(emb):.4f}\n")

    # Store the temporary profile
    speaker_id = f"temp_user_{uuid.uuid4().hex[:8]}"
    sp.enroll(name=speaker_id, embeddings=enroll_embeddings, overwrite=False)
    print(f"Enrollment completed – temporary speaker ID: {speaker_id}\n")

    # Pair‑wise similarities among enrollments
    print("--- Pair‑wise enrollment similarities ---")
    for a in range(3):
        for b in range(a + 1, 3):
            sim = cosine(enroll_embeddings[a], enroll_embeddings[b])
            print(f"  Embedding {a+1} vs {b+1}: {sim:.4f}")
    print()

    # -----------------------------------------------------------------
    # Test phase – new utterance from the same speaker
    # -----------------------------------------------------------------
    print("--- Test phase ---")
    print("Speak a *different* sentence (not used during enrollment).")
    input("Press ENTER to start the test recording ...")
    try:
        test_raw = capture.record(duration=6.0, samplerate=16000)
    except Exception as e:
        print(f"Recording error: {e}")
        sys.exit(1)

    test_dur = test_raw.shape[0] / 16000
    print(f"  Test duration: {test_dur:.2f}s, RMS: {rms(test_raw):.4f}, Peak: {peak(test_raw):.4f}")

    test_proc, test_meta = pp.preprocess_audio(test_raw, samplerate=16000, trim=True)
    print(f"  Preprocessing – trimmed: {test_meta['trimmed']}, start: {test_meta['trim_start']:.2f}s, end: {test_meta['trim_end']:.2f}s")

    try:
        test_emb = sr.extract_embedding(test_proc, sample_rate=16000)
    except Exception as e:
        print(f"Embedding error: {e}")
        sys.exit(1)
    print(f"  Test embedding shape: {test_emb.shape}, norm: {np.linalg.norm(test_emb):.4f}\n")

    # Similarity to each enrollment embedding
    print("--- Test vs enrollment similarities ---")
    for i, emb in enumerate(enroll_embeddings, 1):
        print(f"  Test vs enrollment {i}: {cosine(test_emb, emb):.4f}")

    # Similarity to the averaged profile (the library does this internally)
    is_match, matched_id, score = sp.match_embedding(test_emb)
    print("\n--- Final match decision (threshold 0.75) ---")
    print(f"Similarity score (against best profile): {score:.4f}")
    if is_match:
        print(f"Match found! Speaker ID: {matched_id}")
    else:
        print("No matching speaker – treated as UNKNOWN.")

    # Temporary directory is cleaned up automatically.

# End of diagnostic script