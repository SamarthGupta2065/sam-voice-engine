"""Database Adapter for SAM Voice Identity Engine Web Application.

Provides safe profile management, backup export, and backup import for
``speaker_profiles_human.pkl``.

Security principles:
- Exclusively touches ``speaker_profiles_human.pkl``; never touches ``speaker_profiles.pkl``.
- Backups use safe NumPy NPZ format (no arbitrary pickle deserialization of untrusted uploads).
- Strict validation of all arrays on import (dimension, dtype, finite values, unit L2 norm).
- Creates an automatic backup copy before modifying or replacing the database.
"""

from __future__ import annotations

import io
import shutil
import time
from pathlib import Path
from typing import Dict, List, Any, Optional
import numpy as np

# Project root resolution
PROJECT_ROOT = Path(__file__).resolve().parents[1]

from audio import speaker_profiles as sp

HUMAN_STORE_PATH = PROJECT_ROOT / "speaker_profiles_human.pkl"
EXPECTED_DIM = 192
NORM_TOLERANCE = 1e-2


def _ensure_human_store() -> None:
    """Ensure the speaker profile module points strictly to the human database."""
    sp._STORE_PATH = HUMAN_STORE_PATH


def get_database_status() -> Dict[str, Any]:
    """Return database status, file size, modification time, and speaker count."""
    _ensure_human_store()
    exists = HUMAN_STORE_PATH.is_file()
    if not exists:
        return {
            "exists": False,
            "path": str(HUMAN_STORE_PATH),
            "speaker_count": 0,
            "file_size_bytes": 0,
            "last_modified": None,
        }

    stat = HUMAN_STORE_PATH.stat()
    profiles = sp.load_profiles()
    return {
        "exists": True,
        "path": str(HUMAN_STORE_PATH),
        "speaker_count": len(profiles),
        "file_size_bytes": stat.st_size,
        "last_modified": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(stat.st_mtime)),
    }


def list_speakers() -> List[Dict[str, Any]]:
    """Return metadata for all enrolled speakers in the human database."""
    _ensure_human_store()
    profiles = sp.load_profiles()
    results = []
    for name, emb in profiles.items():
        norm = float(np.linalg.norm(emb)) if isinstance(emb, np.ndarray) else 0.0
        results.append({
            "name": name,
            "dimension": int(emb.shape[0]) if isinstance(emb, np.ndarray) and emb.ndim == 1 else None,
            "norm": round(norm, 4),
            "is_valid": bool(
                isinstance(emb, np.ndarray)
                and emb.shape == (EXPECTED_DIM,)
                and np.all(np.isfinite(emb))
                and np.isclose(norm, 1.0, atol=NORM_TOLERANCE)
            ),
        })
    return results


def delete_speaker(name: str) -> bool:
    """Delete a speaker from the human database with automatic backup.

    Returns True if the speaker was deleted, False if not found.
    """
    _ensure_human_store()
    profiles = sp.load_profiles()
    if name not in profiles:
        return False

    # Create safety backup before deletion
    create_safety_backup()

    return sp.delete_profile(name)


def create_safety_backup() -> Optional[Path]:
    """Create a timestamped backup copy of speaker_profiles_human.pkl."""
    if not HUMAN_STORE_PATH.is_file():
        return None
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    backup_path = HUMAN_STORE_PATH.with_suffix(f".bak_{timestamp}")
    shutil.copy2(HUMAN_STORE_PATH, backup_path)
    return backup_path


def export_backup_npz() -> bytes:
    """Export all enrolled human profiles as a safe, portable NumPy NPZ archive.

    NPZ archives contain raw named float arrays and do not execute code on load.
    """
    _ensure_human_store()
    profiles = sp.load_profiles()
    buf = io.BytesIO()
    # Save as compressed NPZ mapping name -> float32 array
    np.savez_compressed(buf, **profiles)
    buf.seek(0)
    return buf.getvalue()


def import_backup_npz(data_bytes: bytes, overwrite_existing: bool = True) -> Dict[str, Any]:
    """Validate and import speaker profiles from an NPZ archive.

    Validation rules:
    - Must be a valid NPZ archive.
    - Each key must be a non-empty string.
    - Each array must be 1-D float32 of length 192.
    - All elements must be finite (no NaN or Inf).
    - L2 norm must be approximately 1.0 (within tolerance).

    Before applying changes, creates an automatic backup copy of the current DB.
    """
    try:
        buf = io.BytesIO(data_bytes)
        npz = np.load(buf)
    except Exception as exc:
        raise ValueError(f"Invalid NPZ archive: {exc}") from exc

    if len(npz.files) == 0:
        raise ValueError("Backup archive is empty; no speaker profiles found.")

    validated_profiles: Dict[str, np.ndarray] = {}

    for name in npz.files:
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"Invalid speaker identifier '{name}'. Must be a non-empty string.")

        clean_name = name.strip()
        arr = npz[name]

        if not isinstance(arr, np.ndarray):
            raise ValueError(f"Profile '{clean_name}' contains non-array data.")

        if arr.ndim != 1 or arr.shape != (EXPECTED_DIM,):
            raise ValueError(
                f"Profile '{clean_name}' has invalid shape {arr.shape}; expected ({EXPECTED_DIM},)."
            )

        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Profile '{clean_name}' contains NaN or infinite values.")

        norm = float(np.linalg.norm(arr))
        if norm == 0.0 or not np.isclose(norm, 1.0, atol=NORM_TOLERANCE):
            # Normalize if slightly drifted
            if norm > 0.0:
                arr = (arr / norm).astype(np.float32)
            else:
                raise ValueError(f"Profile '{clean_name}' has zero norm.")
        else:
            arr = arr.astype(np.float32)

        validated_profiles[clean_name] = arr

    # Validation passed. Create safety backup of existing DB before modifying
    create_safety_backup()

    _ensure_human_store()
    current_profiles = sp.load_profiles() if HUMAN_STORE_PATH.is_file() else {}

    imported_names = list(validated_profiles.keys())
    if overwrite_existing:
        merged_profiles = validated_profiles
    else:
        merged_profiles = dict(current_profiles)
        for k, v in validated_profiles.items():
            if k not in merged_profiles:
                merged_profiles[k] = v

    sp.save_profiles(merged_profiles)

    return {
        "success": True,
        "imported_count": len(imported_names),
        "imported_speakers": imported_names,
        "total_speakers_now": len(merged_profiles),
    }
