import numpy as np
import sys
import os
# Ensure project root is on PYTHONPATH
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from audio.vad import detect_speech

def test_silence():
    samplerate = 16000
    duration = 1.0  # seconds
    silence = np.zeros(int(samplerate * duration), dtype=np.float32)
    result = detect_speech(silence, samplerate=samplerate, threshold=0.001)
    # All frames should be classified as non‑speech
    all_non_speech = all(not is_speech for _, _, is_speech in result)
    print('Silence test:', 'PASS' if all_non_speech else 'FAIL')

def test_tone():
    samplerate = 16000
    duration = 1.0
    t = np.linspace(0, duration, int(samplerate * duration), endpoint=False)
    # 440 Hz sine wave (loud enough)
    tone = 0.5 * np.sin(2 * np.pi * 440 * t).astype(np.float32)
    result = detect_speech(tone, samplerate=samplerate, threshold=0.001)
    # All frames should be speech (RMS ~0.35 > 0.001)
    all_speech = all(is_speech for _, _, is_speech in result)
    print('Tone test:', 'PASS' if all_speech else 'FAIL')

if __name__ == '__main__':
    test_silence()
    test_tone()
