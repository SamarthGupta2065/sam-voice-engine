import sys
import os
# Add project root to sys.path so local packages are importable
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import numpy as np
from audio.capture import record

def main() -> None:
    try:
        # Prompt user to start the recording
        input('Press Enter to begin a 1‑second microphone test...')
    except EOFError:
        # In non‑interactive runs we just continue
        pass

    duration = 1.0  # seconds
    samplerate = 16000  # Hz – matches default in capture
    try:
        audio = record(duration=duration, samplerate=samplerate)
    except RuntimeError as exc:
        print('ERROR: Failed to record audio ->', exc)
        sys.exit(1)

    # ---- Validation ----
    if not isinstance(audio, np.ndarray):
        print('FAIL: Returned object is not a NumPy array')
        sys.exit(1)
    if audio.dtype != np.float32:
        print(f'FAIL: Expected dtype float32, got {audio.dtype}')
        sys.exit(1)
    if audio.size == 0:
        print('FAIL: Audio array is empty')
        sys.exit(1)
    if not np.all(np.isfinite(audio)):
        print('FAIL: Audio contains non‑finite values (NaN/Inf)')
        sys.exit(1)

    # ---- Report ----
    print('Recording successful')
    print(f'Sample rate   : {samplerate} Hz')
    print(f'Duration      : {duration} s')
    print(f'Sample count  : {audio.shape[0]}')
    print(f'Array shape   : {audio.shape}')
    print(f'Data type     : {audio.dtype}')

if __name__ == '__main__':
    main()
