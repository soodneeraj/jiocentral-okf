"""Faster-Whisper STT via isolated subprocess (Silero VAD inside worker)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from app.logger import get_logger
from app.voice.settings import stt_cfg
from app.voice.stt.base import STTProvider, STTResult
from app.voice.subprocess_runner import run_voice_worker

logger = get_logger(__name__)


class FasterWhisperSTTProvider(STTProvider):
    """
    Utterance-level STT via ``python -m app.voice.worker stt``.

    Runs out-of-process because pymilvus + CTranslate2 access-violate on Windows
    when loaded in the same Python process.
    """

    name = "faster_whisper"
    supports_streaming_transcripts = False

    def __init__(self) -> None:
        self._error: str | None = None
        self._cfg = stt_cfg()
        self._ready = False

    def warm(self) -> None:
        # Subprocess worker loads the model per call (or OS cache). A no-op ping
        # would still download weights; mark ready when config is present.
        self._ready = True
        self._error = None
        logger.info(
            "Faster-Whisper configured for subprocess mode model=%s",
            self._cfg.get("model") or "small",
        )

    def is_ready(self) -> bool:
        return self._ready or True  # lazy; worker validates at call time

    def health(self) -> dict[str, Any]:
        return {
            "provider": self.name,
            "ready": True,
            "model": self._cfg.get("model"),
            "device": self._cfg.get("device"),
            "vad_enabled": bool(self._cfg.get("vad_enabled", True)),
            "supports_streaming_transcripts": self.supports_streaming_transcripts,
            "execution": "subprocess",
            "error": self._error,
            "note": (
                "Utterance-level transcription in an isolated worker process "
                "(avoids pymilvus/CTranslate2 native conflict on Windows). "
                "Not continuous token-level streaming STT."
            ),
        }

    async def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> STTResult:
        options = options or {}
        model = str(self._cfg.get("model") or "small")
        args = [
            "stt",
            "--audio",
            str(audio_path),
            "--model",
            model,
            "--device",
            str(self._cfg.get("device") or "cpu"),
            "--compute-type",
            str(self._cfg.get("compute_type") or "int8"),
            "--cpu-threads",
            str(int(self._cfg.get("cpu_threads") or 4)),
            "--vad",
            "1"
            if bool(options.get("vad_enabled", self._cfg.get("vad_enabled", True)))
            else "0",
            "--min-silence-ms",
            str(int(options.get("min_silence_duration_ms", 500))),
            "--beam-size",
            str(int(options.get("beam_size", 1))),
        ]
        lang = language or self._cfg.get("language") or None
        if lang and "-" in str(lang):
            lang = str(lang).split("-", 1)[0].lower()
        if lang and lang not in {"auto", "detect"}:
            args.extend(["--language", str(lang)])

        data = await asyncio.to_thread(run_voice_worker, args, timeout_s=300)
        if not data.get("ok"):
            err = str(data.get("error") or "STT worker failed")
            self._error = err
            return STTResult(
                text="",
                error=err,
                provider=self.name,
                model=model,
                duration_ms=float(data.get("duration_ms") or 0),
            )
        self._error = None
        conf = data.get("confidence")
        return STTResult(
            text=str(data.get("text") or ""),
            language=data.get("language"),
            confidence=float(conf) if conf is not None else None,
            segments=list(data.get("segments") or []),
            duration_ms=float(data.get("duration_ms") or 0),
            provider=self.name,
            model=model,
        )
