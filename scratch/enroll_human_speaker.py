"""Persistent human speaker enrollment script for SAM Voice Identity Engine.

Enrolls a consenting human speaker into the isolated human profile database:
    `speaker_profiles_human.pkl`

Workflow:
1. Prompts for speaker name/ID.
2. Checks whether speaker already exists in `speaker_profiles_human.pkl` (refuses overwrite unless explicit).
3. Records three distinct utterances (6.0 seconds each at 16 kHz).
4. Rejects silent recordings (RMS < 0.01) or invalid audio.
5. Runs the production preprocessing pipeline (`audio.preprocessing.preprocess_audio`).
6. Extracts and validates 192-dim ECAPA-TDNN embeddings (`audio.speaker_recognition.extract_embedding`).
7. Checks pairwise similarity between the enrollment recordings.
8. Averages and L2-normalizes the embeddings using `audio.speaker_profiles.enroll`.
9. Confirms with user before saving into `speaker_profiles_human.pkl`.
10. Raw recordings are strictly kept in-memory and never written to disk.
"""

import os
import sys
import signal
from pathlib import Path
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio import (
    capture,
    preprocessing as pp,
    speaker_recognition as sr,
    speaker_profiles as sp,
)

# Explicitly isolate human storage
HUMAN_STORE_PATH = PROJECT_ROOT / "speaker_profiles_human.pkl"

def _handle_interrupt(signum, frame):
    print("\n\nEnrollment interrupted by user. No profiles were saved.")
    sys.exit(1)

signal.signal(signal.SIGINT, _handle_interrupt)

def rms(audio: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(audio))))

def peak(audio: np.ndarray) -> float:
    return float(np.max(np.abs(audio)))

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))

def main():
    print("=" * 60)
    print(" SAM Voice Identity Engine — Human Speaker Enrollment")
    print("=" * 60)
    print(f"Target Database: {HUMAN_STORE_PATH.name}")

    # Redirect store path to isolated human profile file
    sp._STORE_PATH = HUMAN_STORE_PATH

    # Load existing human profiles
    existing_profiles = sp.load_profiles()
    if existing_profiles:
        print(f"Currently enrolled human speakers: {list(existing_profiles.keys())}")
    else:
        print("No human speakers currently enrolled in this database.")

    # Get speaker name
    speaker_name = input("\nEnter speaker identifier (e.g. your name): ").strip()
    if not speaker_name:
        print("❌ Error: Speaker identifier cannot be empty.")
        sys.exit(1)

    if speaker_name in existing_profiles:
        print(f"⚠️ Warning: A profile for '{speaker_name}' already exists.")
        confirm = input(f"Do you want to overwrite '{speaker_name}'? (y/N): ").strip().lower()
        if confirm != 'y':
            print("Enrollment cancelled. Existing profile preserved.")
            sys.exit(0)
        overwrite = True
    else:
        overwrite = False

    print("\nEnrollment Protocol:")
    print("• You will record 3 different sentences (6 seconds each).")
    print("• Speak naturally and clearly into the microphone.")
    print("• Raw audio will be kept in memory only and discarded after embedding extraction.")

    enroll_embeddings = []
    sample_index = 1

    while sample_index <= 3:
        input(f"\n[Recording {sample_index}/3] Press ENTER to begin speaking...")
        print("🎤 Recording (6 seconds)... Speak now!")
        try:
            raw_audio = capture.record(duration=6.0, samplerate=16000)
        except Exception as exc:
            print(f"❌ Microphone capture failed: {exc}")
            sys.exit(1)

        # Basic audio checks
        if raw_audio.ndim != 1 or raw_audio.size == 0:
            print("❌ Invalid audio captured. Retrying this sample.")
            continue

        audio_rms = rms(raw_audio)
        audio_peak = peak(raw_audio)
        print(f"   Audio metrics: Duration={raw_audio.size/16000:.2f}s, RMS={audio_rms:.4f}, Peak={audio_peak:.4f}")

        # Silence / low-energy check
        if audio_rms < 0.01:
            print("⚠️ Sample rejected: Audio level is too low (silence or muted mic).")
            print("   Please speak louder or check microphone input levels.")
            retry = input("   Retry this sample? (Y/n): ").strip().lower()
            if retry == 'n':
                print("Enrollment aborted.")
                sys.exit(1)
            continue

        # Preprocessing (DC removal, normalisation, optional silence trim)
        proc_audio, meta = pp.preprocess_audio(raw_audio, samplerate=16000, trim=True)
        print(f"   Preprocessing: Trimmed={meta['trimmed']}, Speech interval=[{meta['trim_start']:.2f}s - {meta['trim_end']:.2f}s]")

        if proc_audio.size < 16000 * 1.0:
            print("⚠️ Sample rejected: Detected speech is under 1 second after trimming.")
            retry = input("   Retry this sample? (Y/n): ").strip().lower()
            if retry == 'n':
                print("Enrollment aborted.")
                sys.exit(1)
            continue

        # Extract ECAPA-TDNN embedding
        try:
            emb = sr.extract_embedding(proc_audio, sample_rate=16000)
        except Exception as exc:
            print(f"❌ Embedding extraction failed: {exc}")
            sys.exit(1)

        # Validate embedding
        emb_norm = np.linalg.norm(emb)
        if emb.shape != (192,) or not np.isfinite(emb).all() or not np.isclose(emb_norm, 1.0, atol=1e-3):
            print("❌ Extracted embedding failed mathematical validation.")
            sys.exit(1)

        enroll_embeddings.append(emb)
        print(f"   ✅ Sample {sample_index} accepted. Embedding shape={emb.shape}, L2-norm={emb_norm:.4f}")
        sample_index += 1

    # Pairwise consistency check across the 3 recordings
    print("\n--- Pairwise Enrollment Consistency ---")
    sim_12 = cosine(enroll_embeddings[0], enroll_embeddings[1])
    sim_13 = cosine(enroll_embeddings[0], enroll_embeddings[2])
    sim_23 = cosine(enroll_embeddings[1], enroll_embeddings[2])
    print(f"  Similarity Sample 1 vs 2: {sim_12:+.4f}")
    print(f"  Similarity Sample 1 vs 3: {sim_13:+.4f}")
    print(f"  Similarity Sample 2 vs 3: {sim_23:+.4f}")

    avg_pairwise = (sim_12 + sim_13 + sim_23) / 3.0
    print(f"  Average pairwise similarity: {avg_pairwise:+.4f}")

    if avg_pairwise < 0.50:
        print("⚠️ Warning: Consistency between recordings is lower than expected (< 0.50).")
        print("   Ensure the same speaker spoke in all 3 recordings.")

    # Final confirmation before persisting
    confirm_save = input(f"\nSave aggregated profile for '{speaker_name}' to {HUMAN_STORE_PATH.name}? (Y/n): ").strip().lower()
    if confirm_save == 'n':
        print("Enrollment cancelled by user. No profile was saved.")
        sys.exit(0)

    # Enroll into isolated human store
    try:
        sp.enroll(name=speaker_name, embeddings=enroll_embeddings, overwrite=overwrite)
        print(f"\n🎉 Successfully enrolled '{speaker_name}' into {HUMAN_STORE_PATH.name}!")
        print(f"Database location: {HUMAN_STORE_PATH}")
    except Exception as exc:
        print(f"❌ Failed to save profile: {exc}")
        sys.exit(1)

if __name__ == "__main__":
    main()
