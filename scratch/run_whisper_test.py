import os, sys, time
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import importlib.util, pathlib

# Dynamically load audio.transcription module
trans_path = os.path.join(PROJECT_ROOT, 'audio', 'transcription.py')
spec = importlib.util.spec_from_file_location('audio.transcription', trans_path)
transcription = importlib.util.module_from_spec(spec)
spec.loader.exec_module(transcription)

# Dynamically load audio.capture module
cap_path = os.path.join(PROJECT_ROOT, 'audio', 'capture.py')
spec2 = importlib.util.spec_from_file_location('audio.capture', cap_path)
capture = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(capture)

cache_dir = r'E:\VoiceIdentityEngine\models\whisper'
os.makedirs(cache_dir, exist_ok=True)

print('--- Loading Whisper Base model (CPU) ---')
load_start = time.time()
model = transcription.load_whisper_model(model_name='base', device='cpu', download_root=cache_dir)
load_time = time.time() - load_start
print(f'Model loaded in {load_time:.2f} seconds')

# Calculate model size on disk
size_bytes = 0
for root, _, files in os.walk(cache_dir):
    for f in files:
        size_bytes += os.path.getsize(os.path.join(root, f))
print(f'Downloaded model size: {size_bytes/1e6:.2f} MB')

print('\n--- Please speak a short sentence now (3 seconds) ---')
audio = capture.record(duration=3.0, samplerate=16000)
print('Recording complete, shape:', audio.shape)

print('\n--- Transcribing ---')
trans_start = time.time()
result = transcription.transcribe_audio(audio, model)
trans_time = time.time() - trans_start
print(f'Transcription took {trans_time:.2f} seconds')
print('Detected language:', result['language'])
print('Transcript:', result['text'])
print('Segments:')
for seg in result['segments']:
    print(f"  [{seg['start']:.3f}s - {seg['end']:.3f}s] {seg['text']}")
