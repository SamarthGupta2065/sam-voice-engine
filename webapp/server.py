"""Local HTTP Server for SAM Voice Identity Engine Web Application.

Binds exclusively to 127.0.0.1 (local only).
Uses Python standard library (http.server, socketserver, threading, json, cgi/urllib).
"""

from __future__ import annotations

import os
import sys
import json
import time
import queue
import argparse
from pathlib import Path
from http import HTTPStatus
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn

# Add parent directory to sys.path so project modules can be loaded
WEBAPP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = WEBAPP_DIR.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(WEBAPP_DIR) not in sys.path:
    sys.path.insert(0, str(WEBAPP_DIR))

from webapp.engine_adapter import engine_adapter
from webapp import database_adapter


class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Multi-threaded HTTP server allowing concurrent SSE streaming and API requests."""
    daemon_threads = True
    allow_reuse_address = True


class VoiceEngineRequestHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler for SAM Voice Identity Engine."""

    server_version = "SAMVoiceEngineServer/1.0"

    def log_message(self, format: str, *args) -> None:
        """Suppress standard log spam for SSE and polling; display clean API logs."""
        path = getattr(self, "path", "")
        if "/events" not in path:
            sys.stdout.write(f"[{time.strftime('%H:%M:%S')}] {self.command} {path} - {args[1]}\n")
            sys.stdout.flush()

    def _send_json(self, data: Any, status: int = 200) -> None:
        """Send a JSON HTTP response."""
        content = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-cache, no-store, must-revalidate")
        self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1")
        self.end_headers()
        self.wfile.write(content)

    def _send_file(self, file_path: Path, content_type: str) -> None:
        """Serve a static file from webapp directory."""
        if not file_path.is_file():
            self._send_json({"error": "File not found"}, status=404)
            return

        try:
            data = file_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:
            self._send_json({"error": f"Failed to read file: {exc}"}, status=500)

    def _read_json_body(self) -> Dict[str, Any]:
        """Read and parse JSON from request body."""
        content_length = int(self.headers.get("Content-Length", 0))
        if content_length == 0:
            return {}
        body = self.rfile.read(content_length).decode("utf-8")
        return json.loads(body)

    # ------------------------------------------------------------------
    # GET Handlers
    # ------------------------------------------------------------------

    def do_GET(self) -> None:
        clean_path = self.path.split("?")[0]

        # Static files
        if clean_path in ("/", "/index.html"):
            self._send_file(WEBAPP_DIR / "index.html", "text/html; charset=utf-8")
            return
        elif clean_path == "/style.css":
            self._send_file(WEBAPP_DIR / "style.css", "text/css; charset=utf-8")
            return
        elif clean_path == "/app.js":
            self._send_file(WEBAPP_DIR / "app.js", "application/javascript; charset=utf-8")
            return

        # API: Status
        elif clean_path == "/api/status":
            status = engine_adapter.get_status()
            db_status = database_adapter.get_database_status()
            status["database"] = db_status
            self._send_json(status)
            return

        # API: Speaker Database List
        elif clean_path == "/api/speakers":
            speakers = database_adapter.list_speakers()
            db_status = database_adapter.get_database_status()
            self._send_json({"speakers": speakers, "database": db_status})
            return

        # API: Transcript History
        elif clean_path == "/api/history":
            history = engine_adapter.get_transcript_history()
            self._send_json({"history": history})
            return

        # API: Export NPZ Database Backup
        elif clean_path == "/api/database/export":
            try:
                npz_bytes = database_adapter.export_backup_npz()
                filename = f"speaker_profiles_backup_{time.strftime('%Y%m%d_%H%M%S')}.npz"
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
                self.send_header("Content-Length", str(len(npz_bytes)))
                self.end_headers()
                self.wfile.write(npz_bytes)
            except Exception as exc:
                self._send_json({"error": f"Failed to export backup: {exc}"}, status=500)
            return

        # API: SSE Live Transcript Event Stream
        elif clean_path == "/api/conversation/events":
            self._handle_sse()
            return

        else:
            self._send_json({"error": "Endpoint not found"}, status=404)

    # ------------------------------------------------------------------
    # POST Handlers
    # ------------------------------------------------------------------

    def do_POST(self) -> None:
        clean_path = self.path.split("?")[0]

        # API: Start Live Conversation
        if clean_path == "/api/conversation/start":
            try:
                res = engine_adapter.start_conversation()
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        # API: Stop Live Conversation
        elif clean_path == "/api/conversation/stop":
            try:
                res = engine_adapter.stop_conversation()
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        # API: Clear Transcript History
        elif clean_path == "/api/history/clear":
            engine_adapter.clear_transcript_history()
            self._send_json({"success": True})
            return

        # API: Delete Speaker
        elif clean_path == "/api/speakers/delete":
            try:
                body = self._read_json_body()
                name = body.get("name", "").strip()
                if not name:
                    self._send_json({"error": "Speaker name is required"}, status=400)
                    return
                deleted = database_adapter.delete_speaker(name)
                if deleted:
                    self._send_json({"success": True, "deleted_speaker": name})
                else:
                    self._send_json({"error": f"Speaker '{name}' not found"}, status=404)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
            return

        # API: Start Speaker Enrollment
        elif clean_path == "/api/enroll":
            try:
                body = self._read_json_body()
                name = body.get("name", "").strip()
                overwrite = bool(body.get("overwrite", False))
                if not name:
                    self._send_json({"error": "Speaker name cannot be empty"}, status=400)
                    return
                res = engine_adapter.start_enrollment(speaker_name=name, overwrite=overwrite)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
            return

        # API: Import Database Backup (NPZ)
        elif clean_path == "/api/database/import":
            try:
                content_length = int(self.headers.get("Content-Length", 0))
                if content_length == 0:
                    self._send_json({"error": "Empty upload; no backup data received."}, status=400)
                    return

                # Read raw binary data directly
                raw_data = self.rfile.read(content_length)

                # If multipart/form-data, extract file body
                content_type = self.headers.get("Content-Type", "")
                if "multipart/form-data" in content_type:
                    boundary = content_type.split("boundary=")[-1].encode()
                    parts = raw_data.split(b"--" + boundary)
                    extracted = None
                    for part in parts:
                        if b"filename=" in part and b"\r\n\r\n" in part:
                            header, body = part.split(b"\r\n\r\n", 1)
                            # Remove trailing \r\n
                            if body.endswith(b"\r\n"):
                                body = body[:-2]
                            extracted = body
                            break
                    if extracted is not None:
                        raw_data = extracted

                res = database_adapter.import_backup_npz(raw_data, overwrite_existing=True)
                self._send_json(res)
            except Exception as exc:
                self._send_json({"error": f"Import failed: {exc}"}, status=400)
            return

        else:
            self._send_json({"error": "Endpoint not found"}, status=404)

    # ------------------------------------------------------------------
    # Server-Sent Events (SSE) Stream
    # ------------------------------------------------------------------

    def _handle_sse(self) -> None:
        """Stream real-time transcript updates and engine state changes to the browser."""
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("Access-Control-Allow-Origin", "http://127.0.0.1")
        self.end_headers()

        event_queue = engine_adapter.subscribe_events()

        # Send initial connection handshake
        try:
            initial_data = json.dumps({"type": "connected", "status": engine_adapter.get_status()})
            self.wfile.write(f"data: {initial_data}\n\n".encode("utf-8"))
            self.wfile.flush()
        except Exception:
            engine_adapter.unsubscribe_events(event_queue)
            return

        try:
            while True:
                try:
                    payload = event_queue.get(timeout=10.0)
                    msg = json.dumps(payload)
                    self.wfile.write(f"data: {msg}\n\n".encode("utf-8"))
                    self.wfile.flush()
                except queue.Empty:
                    # Keep-alive heartbeat comment
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            engine_adapter.unsubscribe_events(event_queue)


def run_server(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Run the local SAM Voice Identity Engine web server."""
    server_address = (host, port)
    httpd = ThreadedHTTPServer(server_address, VoiceEngineRequestHandler)

    print("=" * 65)
    print(" SAM VOICE IDENTITY ENGINE — LOCAL WEB APPLICATION")
    print("=" * 65)
    print(f" Local Web Server : http://{host}:{port}/")
    print(f" Database Store   : {database_adapter.HUMAN_STORE_PATH.name}")
    print(f" Security Scope   : Strictly bound to {host} (No public internet access)")
    print("-" * 65)
    print(" Opening instructions:")
    print(f" Open your browser to: http://{host}:{port}/")
    print(" Press Ctrl+C in this terminal to shut down the server.")
    print("=" * 65 + "\n")

    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n\nShutting down web server...")
    finally:
        # Stop any active conversation
        engine_adapter.stop_conversation()
        httpd.server_close()
        print("Server stopped.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAM Voice Identity Engine Web Application")
    parser.add_argument("--host", default="127.0.0.1", help="Host binding (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port binding (default: 8000)")
    args = parser.parse_args()

    run_server(host=args.host, port=args.port)
