"""Audio validation, conversion, and temporary-file helpers."""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tempfile
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.logger import get_logger
from app.voice.settings import stt_cfg

logger = get_logger(__name__)

ALLOWED_UPLOAD_TYPES = {
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/webm",
    "audio/ogg",
    "audio/mpeg",
    "audio/mp3",
    "audio/mp4",
    "audio/x-m4a",
    "application/octet-stream",
}
ALLOWED_EXTENSIONS = {".wav", ".webm", ".ogg", ".mp3", ".m4a", ".mp4", ".mpeg"}


@dataclass
class AudioValidation:
    ok: bool
    size_bytes: int
    content_type: str
    error: str | None = None


def max_audio_bytes() -> int:
    mb = float(stt_cfg().get("max_audio_size_mb") or 25)
    return int(mb * 1024 * 1024)


def max_audio_duration_s() -> float:
    return float(stt_cfg().get("max_audio_duration_seconds") or 120)


def validate_upload(
    data: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
) -> AudioValidation:
    size = len(data or b"")
    ctype = (content_type or "application/octet-stream").split(";")[0].strip().lower()
    if size <= 0:
        return AudioValidation(False, size, ctype, "Empty audio upload")
    if size > max_audio_bytes():
        return AudioValidation(
            False, size, ctype, f"Audio exceeds max size ({max_audio_bytes()} bytes)"
        )
    ext = Path(filename or "").suffix.lower()
    if ctype not in ALLOWED_UPLOAD_TYPES and ext not in ALLOWED_EXTENSIONS:
        return AudioValidation(False, size, ctype, f"Unsupported audio type: {ctype or ext}")
    return AudioValidation(True, size, ctype)


def write_temp_audio(data: bytes, *, suffix: str = ".webm") -> Path:
    """Write bytes to a temp file; caller must unlink when done."""
    safe_suffix = suffix if suffix.startswith(".") else f".{suffix}"
    if safe_suffix.lower() not in ALLOWED_EXTENSIONS and safe_suffix != ".bin":
        safe_suffix = ".bin"
    fd, name = tempfile.mkstemp(prefix="okf_voice_", suffix=safe_suffix)
    path = Path(name)
    try:
        with open(fd, "wb") as fh:
            fh.write(data)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return path


def cleanup_path(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        logger.debug("temp audio cleanup failed: %s", exc)


def _ffmpeg_bin() -> str | None:
    """Resolve ffmpeg.exe even if the API process was started before PATH updated."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    # Common Windows install locations (winget Gyan.FFmpeg, chocolatey, manual)
    candidates: list[Path] = []
    local = Path.home() / "AppData" / "Local"
    candidates.extend(
        (local / "Microsoft" / "WinGet" / "Packages").glob(
            "Gyan.FFmpeg*/ffmpeg-*/bin/ffmpeg.exe"
        )
    )
    for root in (
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\ProgramData\chocolatey\bin\ffmpeg.exe"),
    ):
        candidates.append(root)
    for path in candidates:
        if path.is_file():
            return str(path)
    return None


def _unique_wav_out(src: Path, dest: Path | None) -> Path:
    """Return a destination path that is never the same file as *src*."""
    if dest is not None and Path(dest).resolve() != src.resolve():
        return Path(dest)
    fd, name = tempfile.mkstemp(prefix="okf_voice_16k_", suffix=".wav")
    os.close(fd)
    return Path(name)


def convert_to_wav_16k_mono(src: Path, dest: Path | None = None) -> Path:
    """
    Convert arbitrary browser audio (webm/ogg/mp3/…) to 16 kHz mono WAV.

    Prefer ffmpeg when available. WAV inputs that are already PCM are copied/
    rewritten via the stdlib wave module when possible.
    Never writes over *src* in place (ffmpeg fails when -i and output match).
    """
    if src.suffix.lower() == ".wav":
        try:
            return _ensure_wav_mono_16k(src, dest)
        except Exception as exc:  # noqa: BLE001
            logger.debug("native wav normalize failed, trying ffmpeg: %s", exc)

    out = _unique_wav_out(src, dest)
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        cleanup_path(out)
        raise RuntimeError(
            "FFmpeg is required to convert browser audio (webm/ogg/mp3) to WAV. "
            "Install FFmpeg and ensure it is on PATH."
        )
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(out),
    ]
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            timeout=120,
            shell=False,
        )
    except subprocess.TimeoutExpired as exc:
        cleanup_path(out)
        raise RuntimeError("Audio conversion timed out") from exc
    if proc.returncode != 0:
        cleanup_path(out)
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()[:400]
        raise RuntimeError(f"FFmpeg conversion failed: {err or f'exit {proc.returncode}'}")
    return out


def _ensure_wav_mono_16k(src: Path, dest: Path | None = None) -> Path:
    with wave.open(str(src), "rb") as wf:
        channels = wf.getnchannels()
        rate = wf.getframerate()
        sampwidth = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    # Already good — return source; faster-whisper also accepts other mono PCM rates.
    if channels == 1 and sampwidth == 2 and rate == 16000:
        return src
    if channels == 1 and sampwidth == 2 and dest is None:
        # Non-16k mono PCM is fine for Whisper; avoid an unnecessary ffmpeg round-trip.
        return src

    out = _unique_wav_out(src, dest)
    ffmpeg = _ffmpeg_bin()
    if not ffmpeg:
        cleanup_path(out)
        if channels == 1 and sampwidth == 2:
            return src
        raise RuntimeError("Cannot normalize WAV without FFmpeg")
    cmd = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(src),
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(out),
    ]
    proc = subprocess.run(cmd, check=False, capture_output=True, timeout=120, shell=False)
    if proc.returncode != 0:
        cleanup_path(out)
        if channels == 1 and sampwidth == 2:
            # Whisper can resample; prefer a usable transcript over a hard failure.
            return src
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()[:400]
        raise RuntimeError(f"FFmpeg conversion failed: {err or f'exit {proc.returncode}'}")
    return out


def wav_bytes_from_float32(pcm: Any, sample_rate: int = 24000) -> bytes:
    """Encode a float32 mono numpy array (-1..1) as 16-bit PCM WAV bytes."""
    import numpy as np

    arr = np.asarray(pcm, dtype=np.float32).reshape(-1)
    arr = np.clip(arr, -1.0, 1.0)
    pcm16 = (arr * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


def estimate_duration_seconds(path: Path) -> float | None:
    try:
        if path.suffix.lower() == ".wav":
            with wave.open(str(path), "rb") as wf:
                return wf.getnframes() / float(wf.getframerate() or 1)
    except Exception:  # noqa: BLE001
        return None
    return None
