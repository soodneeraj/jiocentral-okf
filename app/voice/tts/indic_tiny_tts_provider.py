"""Indic Tiny TTS via isolated subprocess (ONNX in worker process)."""

from __future__ import annotations

import asyncio
import tempfile
import time
from pathlib import Path
from typing import Any

from app.logger import get_logger
from app.utils import PROJECT_ROOT
from app.voice.settings import tts_cfg
from app.voice.subprocess_runner import run_voice_worker
from app.voice.tts.base import TTSProvider, TTSResult

logger = get_logger(__name__)


class IndicTinyTTSProvider(TTSProvider):
    """
    Indian English TTS via ``python -m app.voice.worker tts``.

    Out-of-process to avoid pymilvus + ONNX Runtime native crashes on Windows.
    """

    name = "indic_tiny_tts"
    supports_streaming_audio = False

    def __init__(self) -> None:
        self._error: str | None = None
        self._cfg = tts_cfg()

    def _cache_dir(self) -> Path:
        path = PROJECT_ROOT / "data" / "voice_models" / "indic-tiny-tts-english"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def warm(self) -> None:
        self._error = None
        logger.info(
            "Indic Tiny TTS configured for subprocess mode model=%s",
            self._cfg.get("model"),
        )

    def is_ready(self) -> bool:
        return True

    def health(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "ready": True,
            "model": self._cfg.get("model"),
            "backend": self._cfg.get("backend"),
            "speaker": self._cfg.get("speaker"),
            "sample_rate": self._cfg.get("sample_rate"),
            "supports_streaming_audio": self.supports_streaming_audio,
            "execution": "subprocess",
            "error": self._error,
            "note": (
                "Full-utterance synthesis in an isolated worker process. "
                "Sentence-level chunking is applied upstream."
            ),
        }

    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        speaker: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> TTSResult:
        options = options or {}
        voice = speaker or str(self._cfg.get("speaker") or "female")
        sample_rate = int(self._cfg.get("sample_rate") or 24000)
        model_id = str(
            self._cfg.get("model") or "sulabhkatiyar/indic-tiny-tts-english"
        )
        if not (text or "").strip():
            return TTSResult(
                audio=b"",
                error="Empty text for TTS",
                provider=self.name,
                model=model_id,
                language=language or str(self._cfg.get("language") or "en-IN"),
                speaker=voice,
            )

        with tempfile.NamedTemporaryFile(prefix="okf_tts_", suffix=".wav", delete=False) as tmp:
            out_path = Path(tmp.name)

        args = [
            "tts",
            "--text",
            text,
            "--out",
            str(out_path),
            "--model-id",
            model_id,
            "--backend",
            str(self._cfg.get("backend") or "onnx"),
            "--cache-dir",
            str(self._cache_dir()),
            "--speaker",
            voice,
            "--language",
            language or str(self._cfg.get("language") or "en-IN"),
            "--sample-rate",
            str(sample_rate),
            "--cpu-threads",
            str(int(self._cfg.get("cpu_threads") or 4)),
            "--speed",
            str(float(options.get("speed", self._cfg.get("speed") or 1.0))),
        ]
        t0 = time.perf_counter()
        try:
            data = await asyncio.to_thread(run_voice_worker, args, timeout_s=300)
            if not data.get("ok"):
                err = str(data.get("error") or "TTS worker failed")
                self._error = err
                return TTSResult(
                    audio=b"",
                    error=err,
                    provider=self.name,
                    model=model_id,
                    language=language or str(self._cfg.get("language") or "en-IN"),
                    speaker=voice,
                    processing_ms=(time.perf_counter() - t0) * 1000,
                )
            audio = out_path.read_bytes()
            self._error = None
            return TTSResult(
                audio=audio,
                sample_rate=sample_rate,
                audio_format="wav",
                content_type="audio/wav",
                language=language or str(self._cfg.get("language") or "en-IN"),
                speaker=voice,
                provider=self.name,
                model=model_id,
                duration_ms=float(data.get("duration_ms") or 0),
                processing_ms=(time.perf_counter() - t0) * 1000,
            )
        finally:
            try:
                out_path.unlink(missing_ok=True)
            except OSError:
                pass
