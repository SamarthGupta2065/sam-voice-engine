"""Live speaker identification test — Stage 9B.

Starts a continuous microphone stream, segments speech with VAD, identifies
each utterance against enrolled human profiles, and prints real-time results.

Requirements
------------
- Enroll at least one speaker first with ``scratch/enroll_human_speaker.py``.
- Raw audio is kept in memory only; no files are ever written to disk.
- Press Ctrl+C to stop.

Usage
-----
    Set-Location 'E:\\VoiceIdentityEngine'
    .\.venv\Scripts\python.exe scratch\test_live_speaker_identification.py
"""

import sys
import signal
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

HUMAN_STORE_PATH = PROJECT_ROOT / "speaker_profiles_human.pkl"
MATCH_THRESHOLD = 0.75

from audio.speaker_identification import LiveSpeakerIdentifier


def _header():
    print("=" * 70)
    print("  SAM Voice Identity Engine — Live Speaker Identification  (Stage 9B)")
    print("=" * 70)
    print(f"  Human profile database : {HUMAN_STORE_PATH}")
    print(f"  Match threshold        : {MATCH_THRESHOLD:.2f}")
    print(f"  Audio storage          : IN-MEMORY ONLY (no disk files)")
    print("-" * 70)


def _print_result(result) -> None:
    status = "✅ MATCH" if result.is_match else "❌ UNKNOWN"
    speaker = result.speaker if result.speaker else "UNKNOWN"

    if result.skipped:
        print(
            f"  ⏭  [Utt #{result.utterance_id:03d}] "
            f"SKIPPED — {result.skip_reason}"
        )
    else:
        print(
            f"  🎙  [Utt #{result.utterance_id:03d}] "
            f"{result.start_time:6.2f}s–{result.end_time:5.2f}s | "
            f"Duration: {result.duration:.2f}s | "
            f"RMS: {result.rms_energy:.4f} | "
            f"Speaker: {speaker:15s} | "
            f"Similarity: {result.similarity:+.4f} | "
            f"{status} | "
            f"Inference: {result.inference_ms:.0f} ms"
        )


def main():
    _header()

    if not HUMAN_STORE_PATH.is_file():
        print(
            "❌  No human profile database found.\n"
            "   Please run  scratch/enroll_human_speaker.py  first to enroll a speaker."
        )
        sys.exit(1)

    identifier = LiveSpeakerIdentifier(
        human_store_path=HUMAN_STORE_PATH,
        threshold=MATCH_THRESHOLD,
        vad_threshold=0.015,
        silence_hangover=0.6,
        min_speech_duration=0.4,
        pre_speech_padding=0.2,
    )

    # Graceful Ctrl+C handling
    def _sigint(signum, frame):
        print("\n\n🔴  Stopping stream — Ctrl+C received.")
        identifier._segmenter.stop()

    signal.signal(signal.SIGINT, _sigint)

    with identifier:
        enrolled = identifier.enrolled_speakers
        if not enrolled:
            print("⚠️  Human profile database exists but contains no profiles.")
            print("   Please run  scratch/enroll_human_speaker.py  to add a speaker.")
            sys.exit(1)

        print(f"  Enrolled speakers      : {enrolled}")
        print("-" * 70)
        input("  Press ENTER to open continuous microphone stream...")
        print("\n🟢  Stream OPEN — listening continuously.  Press Ctrl+C to stop.\n")

        utterance_count = 0
        match_count = 0
        skip_count = 0

        for result in identifier.iter_results():
            _print_result(result)
            utterance_count += 1
            if result.skipped:
                skip_count += 1
            elif result.is_match:
                match_count += 1

    # Session summary
    print("\n" + "=" * 70)
    print("  SESSION SUMMARY")
    print("=" * 70)
    print(f"  Total utterances detected : {utterance_count}")
    print(f"  Successful identifications: {match_count}")
    print(f"  UNKNOWN / skipped         : {utterance_count - match_count}")
    print(f"  Skipped (too short/error) : {skip_count}")
    print("=" * 70)
    print("🔴  Stream closed. Test finished.")


if __name__ == "__main__":
    main()
