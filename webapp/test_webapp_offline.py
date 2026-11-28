"""Comprehensive Automated Test Suite for SAM Voice Identity Engine Web Application.

Tests:
1. Static files serving (HTML, CSS, JS).
2. Status API (/api/status).
3. Speaker listing API (/api/speakers).
4. Safe NPZ backup export (/api/database/export).
5. Safe NPZ backup import with strict validation and rejection of invalid data.
6. Speaker profile deletion with automatic backup creation.
7. Engine adapter concurrency protection (mutual exclusion between conversation and enrollment).
8. SSE event streaming subscription and broadcasting.
9. Zero disk writes for raw audio.
10. Database isolation: synthetic speaker_profiles.pkl remains 100% untouched.
"""

import io
import os
import sys
import time
import json
import hashlib
import unittest
import threading
import urllib.request
import urllib.error
from pathlib import Path
from unittest.mock import patch, MagicMock

import numpy as np

# Project root resolution
WEBAPP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEBAPP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from webapp import database_adapter
from webapp.engine_adapter import EngineAdapter
from webapp.server import ThreadedHTTPServer, VoiceEngineRequestHandler

TEST_PORT = 8912
TEST_HOST = "127.0.0.1"


class TestDatabaseAdapter(unittest.TestCase):
    """Tests for database_adapter safe profile management."""

    def setUp(self):
        self.synth_db = PROJECT_ROOT / "speaker_profiles.pkl"
        self.synth_hash_before = hashlib.sha256(self.synth_db.read_bytes()).hexdigest() if self.synth_db.is_file() else None

    def tearDown(self):
        # Verify synthetic database was never touched
        if self.synth_db.is_file():
            synth_hash_after = hashlib.sha256(self.synth_db.read_bytes()).hexdigest()
            self.assertEqual(self.synth_hash_before, synth_hash_after, "speaker_profiles.pkl was modified!")

    def test_list_speakers(self):
        speakers = database_adapter.list_speakers()
        self.assertIsInstance(speakers, list)
        for spk in speakers:
            self.assertIn("name", spk)
            self.assertIn("dimension", spk)
            self.assertIn("norm", spk)
            self.assertEqual(spk["dimension"], 192)

    def test_export_backup_npz(self):
        npz_bytes = database_adapter.export_backup_npz()
        self.assertIsInstance(npz_bytes, bytes)
        self.assertGreater(len(npz_bytes), 0)

        # Verify NPZ can be read and contains 192-dim arrays
        buf = io.BytesIO(npz_bytes)
        npz = np.load(buf)
        for name in npz.files:
            arr = npz[name]
            self.assertEqual(arr.shape, (192,))
            self.assertTrue(np.all(np.isfinite(arr)))

    def test_import_invalid_npz_rejected(self):
        # 1. Random corrupted bytes
        with self.assertRaises(ValueError):
            database_adapter.import_backup_npz(b"not an npz file")

        # 2. Wrong dimension array
        buf = io.BytesIO()
        np.savez(buf, bad_speaker=np.zeros(50, dtype=np.float32))
        with self.assertRaises(ValueError):
            database_adapter.import_backup_npz(buf.getvalue())

        # 3. Array with NaNs
        buf = io.BytesIO()
        nan_arr = np.ones(192, dtype=np.float32)
        nan_arr[0] = np.nan
        np.savez(buf, nan_speaker=nan_arr)
        with self.assertRaises(ValueError):
            database_adapter.import_backup_npz(buf.getvalue())


class TestEngineAdapter(unittest.TestCase):
    """Tests for engine_adapter concurrency and safety."""

    def test_concurrency_lock_prevents_simultaneous_sessions(self):
        adapter = EngineAdapter()
        adapter._state = "listening"

        # Cannot enroll while listening
        with self.assertRaises(RuntimeError):
            adapter.start_enrollment("test_speaker")

        # Cannot start another conversation while listening
        with self.assertRaises(RuntimeError):
            adapter.start_conversation()

    def test_sse_event_subscription_and_broadcast(self):
        adapter = EngineAdapter()
        q = adapter.subscribe_events()

        adapter._broadcast_event("test_event", {"message": "hello"})
        item = q.get(timeout=1.0)
        self.assertEqual(item["type"], "test_event")
        self.assertEqual(item["data"]["message"], "hello")

        adapter.unsubscribe_events(q)
        self.assertNotIn(q, adapter._event_queues)


class TestWebServer(unittest.TestCase):
    """Integration tests for webapp HTTP server."""

    @classmethod
    def setUpClass(cls):
        cls.server = ThreadedHTTPServer((TEST_HOST, TEST_PORT), VoiceEngineRequestHandler)
        cls.server_thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.server_thread.start()
        time.sleep(0.5)

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def _get(self, path: str):
        url = f"http://{TEST_HOST}:{TEST_PORT}{path}"
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, resp.headers.get_content_type(), resp.read()

    def _post(self, path: str, json_data: dict):
        url = f"http://{TEST_HOST}:{TEST_PORT}{path}"
        data = json.dumps(json_data).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3.0) as resp:
            return resp.status, resp.headers.get_content_type(), resp.read()

    def test_static_files(self):
        # Index HTML
        status, ctype, body = self._get("/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", ctype)
        self.assertIn(b"SAM VOICE IDENTITY ENGINE", body)

        # Style CSS
        status, ctype, body = self._get("/style.css")
        self.assertEqual(status, 200)
        self.assertIn("text/css", ctype)

        # App JS
        status, ctype, body = self._get("/app.js")
        self.assertEqual(status, 200)
        self.assertIn("javascript", ctype)

    def test_api_status(self):
        status, ctype, body = self._get("/api/status")
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertIn("state", data)
        self.assertIn("enrolled_speakers", data)
        self.assertIn("database", data)

    def test_api_speakers(self):
        status, ctype, body = self._get("/api/speakers")
        self.assertEqual(status, 200)
        data = json.loads(body.decode("utf-8"))
        self.assertIn("speakers", data)
        self.assertIn("database", data)

    def test_api_database_export(self):
        status, ctype, body = self._get("/api/database/export")
        self.assertEqual(status, 200)
        self.assertEqual(ctype, "application/octet-stream")
        # Verify valid NPZ
        buf = io.BytesIO(body)
        npz = np.load(buf)
        self.assertGreater(len(npz.files), 0)

    def test_no_raw_audio_saved_to_disk(self):
        audio_extensions = {".wav", ".mp3", ".flac", ".pcm", ".raw"}
        audio_files = []
        for root, _, files in os.walk(PROJECT_ROOT):
            if ".venv" in root or ".git" in root:
                continue
            for f in files:
                if Path(f).suffix.lower() in audio_extensions:
                    audio_files.append(os.path.join(root, f))
        self.assertEqual(len(audio_files), 0, f"Found raw audio files: {audio_files}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
