import pathlib, os, sys
base = pathlib.Path(r'E:/VoiceIdentityEngine/models/whisper')
found = []
if base.is_dir():
    for root, _, files in os.walk(base):
        for f in files:
            if f.lower().endswith('.pt'):
                found.append(os.path.join(root, f))
print('Base dir exists:', base.is_dir())
print('Found .pt files:', len(found))
for p in found:
    print(p, os.path.getsize(p))
