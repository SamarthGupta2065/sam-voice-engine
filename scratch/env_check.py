import sys, os
import numpy
import sounddevice

print('Python version:', sys.version)
print('Executable path:', sys.executable)
print('Current working directory:', os.getcwd())
print('numpy version:', numpy.__version__)
print('sounddevice version:', sounddevice.__version__)

# Test importing our capture module
try:
    from audio.capture import record
    print('audio.capture imported successfully')
except Exception as e:
    print('Failed to import audio.capture:', e)
