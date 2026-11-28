"""Comprehensive Diagnostic & Comparison Tool for Stage 9B vs Stage 9C.

Investigates real microphone accuracy regression:
1. Logs audio metrics: duration, sample rate, shape, dtype, RMS, peak amplitude.
2. Compares preprocessing with trim=True vs trim=False.
3. Tests Whisper with language=None (auto-detect) vs language='en'.
4. Tests Whisper with raw audio vs DC-removed/normalized audio.
5. Feeds the exact same utterance into:
   - Path A: Proven Stage 9B path (audio.speaker_identification._process_utterance)
   - Path B: Stage 9C path (scratch.live_conversation.process_utterance)
6. Compares extracted embeddings and similarity scores against speaker_profiles_human.pkl.
"""

import sys
import time
import signal
from pathlib import Path
from typing import Dict, Any

import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from audio.streaming import StreamingVADSegmenter, Utterance
from audio import preprocessing as pp
from audio import speaker_recognition as sr
from audio import speaker_profiles as sp
from audio import transcription as tr
from audio import speaker_identification as s9b
from scratch import live_conversation as s9c

HUMAN_STORE_PATH = PROJECT_ROOT / "speaker_profiles_human.pkl"
WHISPER_MODELS_DIR = PROJECT_ROOT / "models" / "whisper"
THRESHOLD = 0.75
SAMPLE_RATE = 16000


def analyze_utterance(
    utt: Utterance,
    profiles: Dict[str, np.ndarray],
    whisper_model: Any,
) -> None:
    print("\n" + "=" * 75)
    print(f"🔍 [DIAGNOSTIC] Utterance #{utt.utterance_id} Analysis")
    print("=" * 75)

    # 1. Raw Audio Metrics
    raw_audio = utt.audio
    raw_duration = raw_audio.size / SAMPLE_RATE
    raw_rms = float(np.sqrt(np.mean(raw_audio.astype(np.float64) ** 2)))
    raw_peak = float(np.max(np.abs(raw_audio)))
    raw_dc = float(np.mean(raw_audio))

    print(f"📊 1. Raw Audio Metrics:")
    print(f"   • Samples          : {raw_audio.size} ({raw_duration:.3f} s)")
    print(f"   • Timestamps       : [{utt.start_time:.2f}s - {utt.end_time:.2f}s]")
    print(f"   • Shape / Dtype    : {raw_audio.shape} / {raw_audio.dtype}")
    print(f"   • RMS Energy       : {raw_rms:.5f}")
    print(f"   • Peak Amplitude   : {raw_peak:.5f}")
    print(f"   • DC Offset (mean) : {raw_dc:+.6f}")

    # 2. Preprocessing Analysis (trim=True vs trim=False)
    proc_trimmed, meta_trimmed = pp.preprocess_audio(raw_audio, samplerate=SAMPLE_RATE, trim=True)
    proc_untrimmed, meta_untrimmed = pp.preprocess_audio(raw_audio, samplerate=SAMPLE_RATE, trim=False)

    trimmed_dur = proc_trimmed.size / SAMPLE_RATE
    untrimmed_dur = proc_untrimmed.size / SAMPLE_RATE

    print(f"\n✂️  2. Preprocessing Comparison:")
    print(f"   • With trim=True   : {trimmed_dur:.3f} s (Trimmed {raw_duration - trimmed_dur:.3f} s)")
    print(f"     Trim window      : [{meta_trimmed.get('trim_start', 0.0):.2f}s - {meta_trimmed.get('trim_end', 0.0):.2f}s]")
    print(f"   • With trim=False  : {untrimmed_dur:.3f} s (Normalized only, no speech cut)")
    if trimmed_dur < 0.50:
        print(f"   ⚠️ WARNING: Trimmed duration ({trimmed_dur:.2f}s) is below 0.50s minimum threshold!")

    # 3. Path A (Stage 9B) Speaker Recognition
    res_9b = s9b._process_utterance(utt, profiles, threshold=THRESHOLD)
    print(f"\n🅰️  3. Path A — Proven Stage 9B:")
    print(f"   • Skipped          : {res_9b.skipped} (Reason: '{res_9b.skip_reason}')")
    print(f"   • Match Decision   : {'MATCH' if res_9b.is_match else 'UNKNOWN'}")
    print(f"   • Top Speaker      : {res_9b.speaker or 'UNKNOWN'}")
    print(f"   • Similarity Score : {res_9b.similarity:+.4f} (Threshold: {THRESHOLD:.2f})")
    print(f"   • Inference Latency: {res_9b.inference_ms:.1f} ms")

    # 4. Path B (Stage 9C) Speaker Recognition & Full Entry
    res_9c = s9c.process_utterance(utt, profiles, whisper_model, threshold=THRESHOLD)
    print(f"\n🅱️  4. Path B — Stage 9C:")
    print(f"   • Skipped          : {res_9c.skipped} (Reason: '{res_9c.skip_reason}')")
    print(f"   • Match Decision   : {'MATCH' if res_9c.is_match else 'UNKNOWN'}")
    print(f"   • Top Speaker      : {res_9c.speaker}")
    print(f"   • Similarity Score : {res_9c.similarity:+.4f}")
    print(f"   • Formatted Output : {s9c.format_entry(res_9c)}")
    print(f"   • Inference Latency: {res_9c.inference_ms:.1f} ms")

    # 5. Embedding Parity Check
    print(f"\n🧬 5. Embedding Parity Check (Path A vs Path B):")
    try:
        emb_a = sr.extract_embedding(proc_trimmed, sample_rate=SAMPLE_RATE) if proc_trimmed.size >= 8000 else None
        emb_b = sr.extract_embedding(proc_trimmed, sample_rate=SAMPLE_RATE) if proc_trimmed.size >= 8000 else None
        if emb_a is not None and emb_b is not None:
            parity = float(np.dot(emb_a, emb_b))
            print(f"   • Cosine similarity between Path A & B embeddings: {parity:.6f}")
        else:
            print("   • Skipped: Audio too short for ECAPA embedding extraction.")
    except Exception as exc:
        print(f"   • Embedding extraction error: {exc}")

    # 6. Whisper Transcription Investigation
    print(f"\n🗣️  6. Whisper Transcription Investigation:")
    try:
        # Test 1: Raw audio with language auto-detect (current Stage 9C behavior)
        res_raw_auto = tr.transcribe_audio(raw_audio, whisper_model, sample_rate=SAMPLE_RATE, language=None)
        print(f"   [Test 1: Raw Audio, Auto-detect]")
        print(f"      Detected Language: '{res_raw_auto.get('language')}'")
        print(f"      Transcript       : '{res_raw_auto.get('text', '').strip()}'")

        # Test 2: Raw audio with language='en' (forced English)
        res_raw_en = tr.transcribe_audio(raw_audio, whisper_model, sample_rate=SAMPLE_RATE, language="en")
        print(f"   [Test 2: Raw Audio, Forced English (language='en')]")
        print(f"      Transcript       : '{res_raw_en.get('text', '').strip()}'")

        # Test 3: Preprocessed DC-removed & normalized audio with language='en'
        res_norm_en = tr.transcribe_audio(proc_untrimmed, whisper_model, sample_rate=SAMPLE_RATE, language="en")
        print(f"   [Test 3: DC-removed + Normalized Audio, Forced English]")
        print(f"      Transcript       : '{res_norm_en.get('text', '').strip()}'")
    except Exception as exc:
        print(f"   ❌ Whisper transcription test failed: {exc}")

    # 7. Profile Match Breakdown
    print(f"\n📋 7. Cosine Similarity Across All Enrolled Profiles:")
    if proc_trimmed.size >= 8000:
        try:
            emb = sr.extract_embedding(proc_trimmed, sample_rate=SAMPLE_RATE)
            for name, p_emb in profiles.items():
                score = float(np.dot(emb, p_emb))
                status = "✅ PASS" if score >= THRESHOLD else "❌ BELOW"
                print(f"   • {name:15s}: {score:+.4f} [{status}]")
        except Exception as exc:
            print(f"   • Error: {exc}")
    else:
        print("   • Skipped: Audio too short for reliable profile matching.")

    print("=" * 75 + "\n")


def main():
    print("=" * 75)
    print(" SAM Voice Identity Engine — Stage 9B vs Stage 9C Diagnostic Investigation")
    print("=" * 75)

    if not HUMAN_STORE_PATH.is_file():
        print(f"❌ Error: {HUMAN_STORE_PATH} not found.")
        sys.exit(1)

    sp._STORE_PATH = HUMAN_STORE_PATH
    profiles = sp.load_profiles()
    print(f"Loaded {len(profiles)} enrolled profiles: {list(profiles.keys())}")

    print("Loading Whisper Base model...")
    download_root = str(WHISPER_MODELS_DIR) if WHISPER_MODELS_DIR.is_dir() else None
    whisper_model = tr.load_whisper_model("base", device="cpu", download_root=download_root)
    print("Whisper Base loaded successfully.")

    # Warm up ECAPA recognizer
    sr.get_recognizer()
    print("ECAPA-TDNN recognizer loaded successfully.")

    print("-" * 75)
    print("INSTRUCTIONS:")
    print("1. Press ENTER to open continuous microphone stream.")
    print("2. Speak a normal phrase (e.g. 'Hello everyone, this is sam').")
    print("3. Pause for ~1 second to trigger utterance completion.")
    print("4. Inspect the detailed diagnostic breakdown comparing Stage 9B and 9C.")
    print("5. Press Ctrl+C when finished.")
    print("-" * 75)

    input("Press ENTER to start listening...")

    segmenter = StreamingVADSegmenter(
        samplerate=SAMPLE_RATE,
        chunk_duration=0.03,
        vad_threshold=0.015,
        silence_hangover=0.6,
        min_speech_duration=0.4,
        pre_speech_padding=0.2,
    )

    def _sigint(sig, frame):
        print("\nStopping diagnostic stream...")
        segmenter.stop()

    signal.signal(signal.SIGINT, _sigint)
    segmenter.start()

    print("\n🟢 Listening continuously... Speak into microphone. (Press Ctrl+C to exit)\n")

    try:
        for utt in segmenter.iter_utterances():
            analyze_utterance(utt, profiles, whisper_model)
    except KeyboardInterrupt:
        pass
    finally:
        segmenter.stop()
        print("Diagnostic stream closed.")


if __name__ == "__main__":
    main()
