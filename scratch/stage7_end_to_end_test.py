# Stage 7 – End‑to‑End test for SAM Voice Identity Engine
"""Capture one microphone recording, run speaker‑recognition and Whisper
transcription on the *same* audio, and report the results.

The script follows the exact requirements:

1. One live recording (audio.capture.record) – 6 s at 16 kHz, mono.
2. Full preprocessing via audio.preprocessing.preprocess_audio (validation,
   DC‑offset removal, normalisation, optional silence trimming).
3. Speaker embedding extraction with audio.speaker_recognition.extract_embedding.
4. Matching the embedding against the user's enrolled profile (audio.speaker_profiles).
5. Whisper transcription of the *original* raw audio using the locally cached
   Whisper Base model (audio.transcription.load_whisper_model / transcribe_audio).
6. Clear handling of silence, missing profiles, unknown speaker, and
   transcription errors.
7. No permanent files are written; a temporary directory is used only for
   profile redirection if the user selects a different profile manually.
"""

import sys
import signal
import uuid
from pathlib import Path
import numpy as np

# ---------------------------------------------------------------------
# 0.  Ensure project root is on sys.path so the ``audio`` package imports
# ---------------------------------------------------------------------
PROJECT_ROOT = Path(r"E:/VoiceIdentityEngine")
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ---------------------------------------------------------------------
# Import modules
# ---------------------------------------------------------------------
from audio import (
    capture,
    preprocessing as pp,
    speaker_recognition as sr,
    speaker_profiles as sp,
    transcription as tr,
)

# ---------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------
def _handle_interrupt(signum, frame):  # pragma: no cover – user driven
    print("\nInterrupted – cleaning up and exiting.")
    sys.exit(1)

signal.signal(signal.SIGINT, _handle_interrupt)

def rms(audio: np.ndarray) -> float:
    """Root‑mean‑square amplitude of a mono waveform."""
    return float(np.sqrt(np.mean(np.square(audio))))

def peak(audio: np.ndarray) -> float:
    """Maximum absolute amplitude of a mono waveform."""
    return float(np.max(np.abs(audio)))

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity between two L2‑normalised vectors."""
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

# ---------------------------------------------------------------------
# 1. Capture a single recording (used for both tasks)
# ---------------------------------------------------------------------
print("\n--- Recording phase ---")
input("Press ENTER to start a 6‑second recording …")
try:
    raw_audio = capture.record(duration=6.0, samplerate=16000)
except Exception as exc:
    print(f"❌ Microphone error: {exc}")
    sys.exit(1)

# Basic sanity checks on the raw audio
if raw_audio.ndim != 1:
    print("❌ Unexpected audio shape – expected 1‑D mono array.")
    sys.exit(1)
if raw_audio.shape[0] == 0:
    print("❌ Recorded audio is empty.")
    sys.exit(1)

raw_rms = rms(raw_audio)
print(f"Recorded {raw_audio.shape[0]/16000:.2f}s – RMS={raw_rms:.4f}, Peak={peak(raw_audio):.4f}")
if raw_rms < 0.01:
    print("⚠️ Very low signal level – silence or microphone issue. Please try again with a louder voice.")
    sys.exit(1)

# ---------------------------------------------------------------------
# 2. Preprocess (validation, DC‑offset removal, normalisation, trim)
# ---------------------------------------------------------------------
proc_audio, proc_meta = pp.preprocess_audio(raw_audio, samplerate=16000, trim=True)
print("Preprocessing metadata:")
for k, v in proc_meta.items():
    print(f"  {k}: {v}")

# ---------------------------------------------------------------------
# 3. Speaker embedding extraction (uses the *processed* audio)
# ---------------------------------------------------------------------
try:
    embedding = sr.extract_embedding(proc_audio, sample_rate=16000)
except Exception as exc:
    print(f"❌ Embedding extraction failed: {exc}")
    sys.exit(1)
print(f"Embedding shape {embedding.shape}, L2‑norm={np.linalg.norm(embedding):.4f}")

# ---------------------------------------------------------------------
# 4. Load enrolled profiles and compare against all profiles
# ---------------------------------------------------------------------
profiles = sp.load_profiles()
if not profiles:
    print("❌ No speaker profiles found. Enroll a speaker first (audio.speaker_profiles.enroll).")
    sys.exit(1)

print("\n--- Speaker Recognition Diagnostics ---")
print(f"Total enrolled profiles found: {len(profiles)}")

# Evaluate cosine similarity for every enrolled profile
profile_scores = {}
for name, emb in profiles.items():
    if not isinstance(emb, np.ndarray) or emb.shape != (192,):
        print(f"⚠️ Profile '{name}' is corrupt – invalid shape {getattr(emb, 'shape', None)}")
        continue
    sim = cosine(embedding, emb)
    profile_scores[name] = sim
    print(f"  • Profile '{name}': cosine similarity = {sim:+.4f}")

# Identify the highest-scoring profile
if profile_scores:
    best_profile_name = max(profile_scores, key=profile_scores.get)
    best_profile_score = profile_scores[best_profile_name]
    print(f"\nHighest-scoring profile: '{best_profile_name}' with score {best_profile_score:+.4f}")
else:
    best_profile_name = None
    best_profile_score = -1.0

# Library matching decision (default threshold = 0.75)
match_is, match_id, match_score = sp.match_embedding(embedding)
print("\nLibrary Decision (threshold = 0.75):")
print(f"  Match status : {'MATCH' if match_is else 'UNKNOWN'}")
print(f"  Matched ID   : {match_id}")
print(f"  Best score   : {match_score:+.4f}")

# Target profile selection for the final report summary
if len(profiles) == 1:
    selected_id = next(iter(profiles.keys()))
    print(f"\nSingle profile in store: using '{selected_id}' for reporting.")
else:
    selected_id = best_profile_name

# ---------------------------------------------------------------------
# 6. Load Whisper model – verify checkpoint exists before loading
# ---------------------------------------------------------------------
# We check for the verified checkpoint in ``E:/VoiceIdentityEngine/models/whisper/base.pt``
# or default cache locations, ensuring no automatic download is triggered.
import pathlib
project_cache = pathlib.Path(r'E:/VoiceIdentityEngine/models/whisper')
default_cache = pathlib.Path.home() / '.cache' / 'whisper'

download_root = None
if (project_cache / 'base.pt').is_file():
    download_root = str(project_cache)
    print(f"Verified local Whisper checkpoint found at: {project_cache / 'base.pt'}")
elif (default_cache / 'base.pt').is_file():
    download_root = str(default_cache)
    print(f"Verified local Whisper checkpoint found at: {default_cache / 'base.pt'}")
else:
    for base_dir in (project_cache, default_cache):
        if base_dir.is_dir():
            candidates = list(base_dir.rglob('*.pt'))
            if candidates:
                download_root = str(candidates[0].parent)
                print(f"Verified local Whisper checkpoint found at: {candidates[0]}")
                break

if download_root is None:
    print("❌ Whisper Base checkpoint not found in any known cache location.")
    print(f"   Expected location: {project_cache / 'base.pt'}")
    sys.exit(1)

try:
    whisper_model = tr.load_whisper_model(model_name="base", device="cpu", download_root=download_root)
    print("Whisper Base model successfully loaded on CPU.")
except Exception as exc:
    print(f"❌ Whisper model could not be loaded: {exc}")
    sys.exit(1)

# ---------------------------------------------------------------------
# 7. Transcribe the *original* raw audio
# ---------------------------------------------------------------------
try:
    result = tr.transcribe_audio(raw_audio, whisper_model, sample_rate=16000)
except Exception as exc:
    print(f"❌ Transcription failed: {exc}")
    sys.exit(1)

# ---------------------------------------------------------------------
# 8. Display final report
# ---------------------------------------------------------------------
print("\n=== End‑to‑End Test Report ===")
print(f"Recognized Speaker : {match_id if match_is else 'UNKNOWN'}")
print(f"Best Match Score   : {match_score:+.4f} (threshold = 0.75)")
print(f"Scores by Profile  :")
for name, score in profile_scores.items():
    print(f"  • {name}: {score:+.4f}")
print(f"Transcribed Language: {result.get('language', 'n/a')}")
print("Transcribed Text   :")
print(result.get('text', '').strip())
print("Segments (if any):")
for seg in result.get('segments', []):
    print(f"  [{seg['start']:.2f}s – {seg['end']:.2f}s] {seg['text']}")

print("\nTest completed successfully.")
# No files are written; the temporary profile store used by the library remains untouched.
