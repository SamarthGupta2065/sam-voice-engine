import sys, os, numpy as np
sys.path.append(r'E:\\VoiceIdentityEngine')
from audio.preprocessing import trim_silence
sr=16000
silence=np.zeros(int(0.5*sr), dtype=np.float32)
t=np.linspace(0,1,sr,endpoint=False)
tone=0.4*np.sin(2*np.pi*440*t).astype(np.float32)
audio=np.concatenate([silence, tone, silence])
trimmed, meta = trim_silence(audio, sr)
print('trimmed length', trimmed.shape[0])
print('expected', sr)
print('meta', meta)
print('start_idx approx', int(np.round(meta["start_sec"]*sr)))
print('end_idx approx', int(np.round(meta["end_sec"]*sr)))
