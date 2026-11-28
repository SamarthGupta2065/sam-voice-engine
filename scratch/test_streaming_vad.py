"""Live test script for real-time continuous microphone streaming & VAD endpointing.

Keeps the microphone continuously open and detects speech start and end boundaries
as you talk. Yields complete in-memory utterances without saving files or running
Whisper/speaker recognition.
"""

import sys
import signal
from pathlib import Path

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio.streaming import StreamingVADSegmenter

def main():
    print("=" * 65)
    print(" SAM Voice Identity Engine — Real-Time Streaming VAD Test")
    print("=" * 65)
    print("Configuration:")
    print("  • Sample Rate        : 16,000 Hz")
    print("  • Chunk Buffer       : 30 ms (480 samples)")
    print("  • VAD Energy Thresh  : 0.015 RMS")
    print("  • Silence Hangover   : 0.60 seconds (determines speech endpoint)")
    print("  • Min Speech Length  : 0.40 seconds")
    print("  • Pre-speech Padding : 0.20 seconds")
    print("  • Raw Audio Storage  : IN-MEMORY ONLY (no disk files created)")
    print("-" * 65)
    print("Instructions:")
    print("  1. Press ENTER to start the continuous audio stream.")
    print("  2. Speak a sentence, pause for ~1 second, then speak another.")
    print("  3. Notice how speech starts and ends are detected live.")
    print("  4. Press Ctrl+C at any time to exit the test.")
    print("-" * 65)

    input("Press ENTER to open continuous microphone stream...")

    segmenter = StreamingVADSegmenter(
        samplerate=16000,
        chunk_duration=0.03,
        vad_threshold=0.015,
        silence_hangover=0.6,
        min_speech_duration=0.4,
        pre_speech_padding=0.2,
    )

    def _sigint_handler(signum, frame):
        print("\nStopping continuous stream...")
        segmenter.stop()

    signal.signal(signal.SIGINT, _sigint_handler)

    print("\n🟢 Microphone STREAM OPEN. Listening continuously... (Press Ctrl+C to stop)\n")

    try:
        for utt in segmenter.iter_utterances():
            print(
                f"🎙️  [Utterance #{utt.utterance_id}] "
                f"Start: {utt.start_time:6.2f}s | "
                f"End: {utt.end_time:6.2f}s | "
                f"Duration: {utt.duration:4.2f}s | "
                f"Samples: {utt.audio.size:5d} | "
                f"RMS: {utt.rms_energy:.4f}"
            )
    except KeyboardInterrupt:
        pass
    finally:
        segmenter.stop()
        print("\n🔴 Stream closed. Test finished.")

if __name__ == "__main__":
    main()
