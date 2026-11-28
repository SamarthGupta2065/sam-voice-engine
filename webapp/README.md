# SAM Voice Identity Engine — Web Application

A local, browser-based interface for the SAM Voice Identity Engine.

---

## 1. Quick Start

Run this command in PowerShell from the project root:

```powershell
Set-Location 'E:\VoiceIdentityEngine'
.\.venv\Scripts\python.exe webapp\server.py
```

Then open your browser to:

👉 **[http://127.0.0.1:8000/](http://127.0.0.1:8000/)**

To use a custom port (e.g. 8080):
```powershell
.\.venv\Scripts\python.exe webapp\server.py --port 8080
```

---

## 2. Features

### A. Live Conversation Dashboard
- **Continuous Microphone Capture**: Non-blocking streaming with real-time VAD.
- **Biometric Speaker Identification**: Real-time matching against enrolled human profiles (`speaker_profiles_human.pkl`) via ECAPA-TDNN.
- **Speech-to-Text**: Local Whisper Base transcription with DC-offset removal and amplitude normalization.
- **Visual Turn Cards**: Formatted as `[MM:SS - MM:SS] speaker: Text`.
- **UNKNOWN Distinction**: Distinct visual styling for unidentified voices.
- **Controls**: Start/Stop streaming, Clear display, Auto-scroll toggle.

### B. Speaker Database Management
- **Profile Inspector**: View enrolled names, vector dimensions (192), and L2 norms.
- **Safe Profile Deletion**: Deletes profiles with automatic pre-deletion safety backups.
- **NPZ Backup Export**: Exports all biometric embeddings into a safe, portable NumPy NPZ file.
- **Validated NPZ Import**: Strictly validates uploaded archives (shape, finite values, unit norm) without dangerous pickle deserialization.

### C. Web-Based Voice Enrollment
- **Interactive Stepper**: Guided 3-recording capture protocol (6 seconds each).
- **Quality Gates**: Automatic validation for audio volume (RMS >= 0.01) and speech duration.
- **Biometric Aggregation**: ECAPA-TDNN embedding extraction, averaging, normalization, and pairwise consistency calculation.
- **Consent Gate**: Requires explicit speaker consent confirmation before recording.

---

## 3. Architecture & File Structure

```
E:\VoiceIdentityEngine\webapp\
├── server.py             # Local Threaded HTTP Server (127.0.0.1 only) & REST/SSE endpoints
├── engine_adapter.py     # Thread-safe bridge to LiveConversationEngine & Enrollment
├── database_adapter.py   # Safe human profile store manager & validated NPZ backup/restore
├── index.html            # Responsive dark-themed UI
├── style.css             # Modern developer/AI styled dark theme
├── app.js                # Frontend EventSource (SSE) consumer and tab controllers
└── README.md             # Documentation and usage guide
```

---

## 4. Security Principles

1. **Localhost Binding**: Binds exclusively to `127.0.0.1`. Never exposed to public interfaces.
2. **Safe Backup Format**: Backups use NumPy `.npz` files (raw numeric arrays). Never deserializes arbitrary untrusted pickle files from the browser.
3. **Automatic Safety Backups**: An automatic timestamped backup copy (`speaker_profiles_human.bak_YYYYMMDD_HHMMSS`) is created before any database modification or replacement.
4. **Isolated Human Storage**: Reads and writes strictly to `speaker_profiles_human.pkl`. The synthetic `speaker_profiles.pkl` (alice/bob) is never touched.
5. **No Audio Disk Writes**: Audio frames, trimmed waveforms, and embeddings are processed strictly in RAM and discarded immediately.
6. **XSS Protection**: All user and transcript strings are HTML-entity escaped before insertion into the DOM.

---

## 5. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/` | Web dashboard |
| `GET` | `/api/status` | Engine and microphone status |
| `GET` | `/api/speakers` | List enrolled speakers and DB metrics |
| `POST` | `/api/speakers/delete` | Delete an enrolled speaker profile |
| `POST` | `/api/conversation/start` | Start live streaming and transcription |
| `POST` | `/api/conversation/stop` | Stop live streaming |
| `GET` | `/api/conversation/events` | SSE real-time transcript stream |
| `GET` | `/api/history` | In-memory conversation history |
| `POST` | `/api/history/clear` | Clear in-memory conversation history |
| `POST` | `/api/enroll` | Start 3-sample voice enrollment |
| `GET` | `/api/database/export` | Download validated NPZ backup |
| `POST` | `/api/database/import` | Upload and validate NPZ backup |
