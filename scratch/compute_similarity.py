import numpy as np
from audio.speaker_recognition import extract_embedding

def generate_sine(freq=440, duration=1.0, sr=16000):
    t = np.linspace(0, duration, int(sr*duration), endpoint=False)
    wave = 0.5*np.sin(2*np.pi*freq*t).astype(np.float32)
    return wave

a = extract_embedding(generate_sine(440), 16000)
b = extract_embedding(generate_sine(550), 16000)
print('cosine similarity', np.dot(a,b))
