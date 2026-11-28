"""Speaker verification script for SAM Voice Identity Engine.

Verifies a speaker against the isolated human profile database:
    `speaker_profiles_human.pkl`

Workflow:
1. Loads genuine profiles exclusively from `speaker_profiles_human.pkl`.
2. Records a single live utterance (6.0 seconds at 16 kHz).
3. Rejects silence (RMS < 0.01) and invalid audio.
4. Preprocesses audio using `audio.preprocessing.preprocess_audio`.
5. Extracts a 192-dim ECAPA-TDNN embedding via `audio.speaker_recognition.extract_embedding`.
6. Compares the embedding against all enrolled human profiles using cosine similarity.
7. Evaluates the match against the threshold (0.75).
8. Reports individual similarities, best match, and decision (MATCH or UNKNOWN).
9. Does not modify or add profiles, and keeps audio strictly in memory.
"""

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

HUMAN_STORE_PATH = PROJECT_ROOT / "speaker_profiles_human.pkl"
MATCH_THRESHOLD = 0.75

def _handle_interrupt(signum, frame):
    print("\n\nVerification interrupted by user.")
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
    print(" SAM Voice Identity Engine — Human Speaker Verification")
    print("=" * 60)
    print(f"Target Database: {HUMAN_STORE_PATH.name}")

    if not HUMAN_STORE_PATH.is_file():
        print(f"❌ Error: Database '{HUMAN_STORE_PATH.name}' does not exist.")
        print("   Please run 'scratch/enroll_human_speaker.py' to enroll a speaker first.")
        sys.exit(1)

    # Point profile storage strictly to human profile store
    sp._STORE_PATH = HUMAN_STORE_PATH

    profiles = sp.load_profiles()
    if not profiles:
        print(f"❌ Error: Database '{HUMAN_STORE_PATH.name}' is empty.")
        print("   Please run 'scratch/enroll_human_speaker.py' to enroll a speaker first.")
        sys.exit(1)

    print(f"Enrolled human profiles: {list(profiles.keys())}")
    print(f"Decision threshold     : {MATCH_THRESHOLD:.2f}")

    # Capture verification utterance
    input("\nPress ENTER to start the verification recording (6 seconds)...")
    print("🎤 Recording... Speak now!")
    try:
        raw_audio = capture.record(duration=6.0, samplerate=16000)
    except Exception as exc:
        print(f"❌ Microphone capture failed: {exc}")
        sys.exit(1)

    if raw_audio.ndim != 1 or raw_audio.size == 0:
        print("❌ Invalid audio captured.")
        sys.exit(1)

    audio_rms = rms(raw_audio)
    print(f"   Audio metrics: Duration={raw_audio.size/16000:.2f}s, RMS={audio_rms:.4f}, Peak={peak(raw_audio):.4f}")

    if audio_rms < 0.01:
        print("⚠️ Recording rejected: Audio level is too low (silence or muted mic).")
        print("   Verification aborted. Please try again speaking louder.")
        sys.exit(1)

    # Preprocessing
    proc_audio, meta = pp.preprocess_audio(raw_audio, samplerate=16000, trim=True)
    print(f"   Preprocessing: Trimmed={meta['trimmed']}, Speech interval=[{meta['trim_start']:.2f}s - {meta['trim_end']:.2f}s]")

    if proc_audio.size < 16000 * 1.0:
        print("⚠️ Recording rejected: Retained speech is under 1 second.")
        sys.exit(1)

    # Embedding extraction
    try:
        emb = sr.extract_embedding(proc_audio, sample_rate=16000)
    except Exception as exc:
        print(f"❌ Embedding extraction failed: {exc}")
        sys.exit(1)

    emb_norm = np.linalg.norm(emb)
    print(f"   Embedding extracted: shape={emb.shape}, L2-norm={emb_norm:.4f}")

    # Compare against all enrolled human profiles
    print("\n--- Cosine Similarity Comparison ---")
    scores = {}
    for name, prof_emb in profiles.items():
        sim = cosine(emb, prof_emb)
        scores[name] = sim
        print(f"  • {name:15s}: {sim:+.4f}")

    best_speaker = max(scores, key=scores.get)
    best_score = scores[best_speaker]

    # Library match check using match_embedding
    is_match, matched_id, library_score = sp.match_embedding(emb, threshold=MATCH_THRESHOLD)

    print("\n" + "=" * 60)
    print(" VERIFICATION RESULT")
    print("=" * 60)
    print(f"Best Match Candidate : {best_speaker}")
    print(f"Similarity Score     : {best_score:+.4f}")
    print(f"Threshold Required   : {MATCH_THRESHOLD:.2f}")

    if is_match:
        print(f"\n✅ Identity Confirmed: Speaker matches '{matched_id}' (Score: {best_score:.4f} >= {MATCH_THRESHOLD:.2f})")
    else:
        print(f"\n❌ Identity Result: UNKNOWN (Highest score {best_score:.4f} < {MATCH_THRESHOLD:.2f})")
    print("=" * 60)

if __name__ == "__main__":
    main()
