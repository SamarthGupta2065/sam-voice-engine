"""Unit tests for the Stage 5 transcription module.
We deliberately avoid any real Whisper download or inference by mocking the
model object returned by ``load_whisper_model``.
"""

import unittest
from unittest.mock import MagicMock, patch
import numpy as np
import sys
import os

# Ensure the project root is on sys.path so the ``audio`` package can be imported.
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from audio import transcription

class FakeWhisperModel:
    """Simple stand‑in for a Whisper model.

    The ``transcribe`` method returns a dict matching the real Whisper output.
    """
    def __init__(self, result):
        self._result = result
    def transcribe(self, audio, **kwargs):
        assert isinstance(audio, np.ndarray)
        assert audio.dtype == np.float32
        return self._result

class TestTranscriptionModule(unittest.TestCase):
    def setUp(self):
        t = np.linspace(0, 0.1, int(0.1 * 16000), endpoint=False)
        self.audio = np.sin(2 * np.pi * 440 * t).astype(np.float64)

    def test_lazy_import_does_not_load_model(self):
        self.assertNotIn('whisper', sys.modules)

    def test_load_whisper_model_success(self):
        mock_whisper = MagicMock()
        mock_model = MagicMock()
        mock_whisper.load_model.return_value = mock_model
        with patch.dict('sys.modules', {'whisper': mock_whisper}):
            model = transcription.load_whisper_model(model_name='base')
            self.assertIs(model, mock_model)
            mock_whisper.load_model.assert_called_once_with('base', device='cpu')

    def test_transcribe_successful(self):
        result = {
            'text': 'hello world',
            'language': 'en',
            'segments': [
                {'start': 0.0, 'end': 0.5, 'text': 'hello'},
                {'start': 0.5, 'end': 1.0, 'text': 'world'}
            ]
        }
        model = FakeWhisperModel(result)
        out = transcription.transcribe_audio(self.audio, model)
        self.assertEqual(out['text'], 'hello world')
        self.assertEqual(out['language'], 'en')
        self.assertEqual(len(out['segments']), 2)
        self.assertEqual(out['segments'][0]['start'], 0.0)
        self.assertEqual(out['segments'][0]['end'], 0.5)
        self.assertEqual(out['segments'][0]['text'], 'hello')

    def test_language_auto_detection(self):
        result = {'text': 'bonjour', 'language': 'fr', 'segments': []}
        model = FakeWhisperModel(result)
        out = transcription.transcribe_audio(self.audio, model, language=None)
        self.assertEqual(out['language'], 'fr')

    def test_explicit_language(self):
        result = {'text': 'hola', 'language': 'es', 'segments': []}
        model = FakeWhisperModel(result)
        out = transcription.transcribe_audio(self.audio, model, language='es')
        self.assertEqual(out['language'], 'es')

    def test_empty_audio_raises(self):
        model = FakeWhisperModel({})
        empty = np.array([], dtype=np.float32)
        with self.assertRaises(ValueError):
            transcription.transcribe_audio(empty, model)

    def test_invalid_dimensions(self):
        model = FakeWhisperModel({})
        bad = np.zeros((2, 16000), dtype=np.float32)
        with self.assertRaises(ValueError):
            transcription.transcribe_audio(bad, model)

    def test_nonfinite_values(self):
        model = FakeWhisperModel({})
        bad = np.array([0.0, np.nan, 1.0], dtype=np.float32)
        with self.assertRaises(ValueError):
            transcription.transcribe_audio(bad, model)

    def test_invalid_sample_rate(self):
        model = FakeWhisperModel({})
        with self.assertRaises(ValueError):
            transcription.transcribe_audio(self.audio, model, sample_rate=8000)

    def test_malformed_whisper_output(self):
        model = FakeWhisperModel({'text': 'test', 'language': 'en'})
        with self.assertRaises(RuntimeError):
            transcription.transcribe_audio(self.audio, model)

    def test_malformed_segment(self):
        result = {'text': 'test', 'language': 'en', 'segments': [{'start': 0.0, 'text': 'oops'}]}
        model = FakeWhisperModel(result)
        with self.assertRaises(RuntimeError):
            transcription.transcribe_audio(self.audio, model)

if __name__ == '__main__':
    unittest.main()
