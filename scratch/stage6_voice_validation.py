# Stage 6A – Isolated real‑voice validation for ECAPA‑TDNN
# -----------------------------------------------------------
# This script demonstrates a minimal, fully‑offline validation that the
# ECAPA‑TDNN speaker‑recognition model can recognise the same consenting
# speaker across different utterances.  It uses only the public APIs that
# already exist in the project and stores profiles in a temporary
# directory so the real ``speaker_profiles.pkl`` on disk is never touched.

import sys
import os
import tempfile
import uuid
import signal
from pathlib import Path

# ---------------------------------------------------------------------
# 1.   Prepare a temporary profile store and redirect the internal path.
# ---------------------------------------------------------------------
# Import the profile module *before* we change its private constant.
# After import we immediately replace ``_STORE_PATH`` with a file inside
# the temporary directory.  All subsequent calls (load, save, enroll,
# match) will operate on that file.

# NOTE: The import must happen **once** – the module caches the constant
# at import time, so we patch it right after import.
from audio import speaker_profiles as sp

# ---------------------------------------------------------------------
# Helper to ensure graceful termination (Ctrl‑C) and cleanup.
# ---------------------------------------------------------------------

def _handle_interrupt(signum, frame):  # pragma: no cover – user‑driven
    print('\nInterrupted by user – cleaning up and exiting.')
    sys.exit(1)

signal.signal(signal.SIGINT, _handle_interrupt)

# ---------------------------------------------------------------------
# 2.   Main validation workflow inside a ``with`` block so the temp dir
#      is removed automatically even on error.
# ---------------------------------------------------------------------

with tempfile.TemporaryDirectory() as tmpdir:
    # Redirect the internal storage path.
    sp._STORE_PATH = Path(tmpdir) / "speaker_profiles.pkl"

    # -----------------------------------------------------------------
    # 3.   Enroll the consenting speaker with three distinct utterances.
    # -----------------------------------------------------------------
    print("\n--- Enrollment phase ---")
    print("You will be asked to speak three *different* short sentences.")
    print("Each recording will be ~5‑8 seconds long.")
    print("Speak naturally and try to vary the content each time.\n")

    enroll_embeddings = []
    from audio import capture, speaker_recognition as sr

    for i in range(1, 4):
        input(f"Press ENTER to start enrollment recording #{i} (sentence {i}) ...")
        try:
            audio = capture.record(duration=6.0, samplerate=16000)
        except Exception as e:  # microphone or sounddevice errors
            print(f"Error recording audio: {e}")
            sys.exit(1)
        try:
            emb = sr.extract_embedding(audio, sample_rate=16000)
        except Exception as e:
            print(f"Error extracting embedding: {e}")
            sys.exit(1)
        enroll_embeddings.append(emb)
        print(f"  Recorded #{i} – embedding shape {emb.shape}\n")

    # Use a unique temporary speaker identifier.
    speaker_id = f"temp_user_{uuid.uuid4().hex[:8]}"
    try:
        sp.enroll(name=speaker_id, embeddings=enroll_embeddings, overwrite=False)
        print(f"Enrollment successful for speaker ID: {speaker_id}\n")
    except Exception as e:
        print(f"Enrollment failed: {e}")
        sys.exit(1)

    # -----------------------------------------------------------------
    # 4.   Test phase – a new sentence from the same speaker.
    # -----------------------------------------------------------------
    print("--- Test phase ---")
    print("Now speak a *different* sentence (not the ones used for enrollment).")
    input("Press ENTER to start the test recording ...")
    try:
        test_audio = capture.record(duration=6.0, samplerate=16000)
    except Exception as e:
        print(f"Error recording test audio: {e}")
        sys.exit(1)
    try:
        test_emb = sr.extract_embedding(test_audio, sample_rate=16000)
    except Exception as e:
        print(f"Error extracting test embedding: {e}")
        sys.exit(1)

    # -----------------------------------------------------------------
    # 5.   Matching – use the default threshold (0.75) as defined in the
    #      library; we do not assert any particular accuracy.
    # -----------------------------------------------------------------
    is_match, matched_id, score = sp.match_embedding(test_emb)

    print("\n--- Result ---")
    print(f"Similarity score: {score:.4f}")
    if is_match:
        print(f"Match found! Speaker ID: {matched_id} (threshold met)")
    else:
        print("No matching speaker – treated as UNKNOWN.")

    # The temporary directory (and the isolated profile file) will be
    # removed automatically when the ``with`` block exits.

# End of script – no persistent side effects on the real project.
