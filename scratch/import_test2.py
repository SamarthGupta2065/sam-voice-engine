import sys, os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import json
import numpy as np
import sounddevice as sd
from audio.capture import record

print('IMPORT SUCCESSFUL')
print('numpy', np.__version__)
print('sounddevice', sd.__version__)
print('audio.capture imported')
# List devices (won't record)
print('devices:', json.dumps(sd.query_devices()))

