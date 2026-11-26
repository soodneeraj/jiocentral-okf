"""Singleton voice runtime: model lifecycle + concurrency control."""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from app.logger import get_logger
from app.voice.settings import (
    max_concurrent_inferences,
    stt_cfg,
    tts_cfg,
    voice_cfg,
    voice_enabled,
)
from app.voice.stt.base import STTProvider
from app.voice.stt.faster_whisper_provider import FasterWhisperSTTProvider
from app.voice.tts.base import TTSProvider
from app.voice.tts.indic_tiny_tts_provider import IndicTinyTTSProvider

logger = get_logger(__name__)


class VoiceRuntime:
    def __init__(self) -> None:
        self.stt: STTProvider | None = None
        self.tts: TTSProvider | None = None
        self._sem: asyncio.Semaphore | None = None
        self._lock = threading.Lock()
        self._init_error: str | None = None
        self._warmed = False

    def _build_providers(self) -> None:
        stt_name = str(stt_cfg().get("provider") or "faster_whisper")
        tts_name = str(tts_cfg().get("provider") or "indic_tiny_tts")
        if stt_name == "faster_whisper":
            self.stt = FasterWhisperSTTProvider()
        else:
            raise ValueError(f"Unsupported STT provider: {stt_name}")
        if tts_name == "indic_tiny_tts":
            self.tts = IndicTinyTTSProvider()
        else:
            raise ValueError(f"Unsupported TTS provider: {tts_name}")

    def ensure_providers(self) -> None:
        with self._lock:
            if self.stt is None or self.tts is None:
                self._build_providers()

    def warm(self, *, force: bool = False) -> None:
        if not voice_enabled() and not force:
            return
        self.ensure_providers()
        errors: list[str] = []
        if self.stt and bool(stt_cfg().get("enabled", True)):
            try:
                self.stt.warm()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"stt: {exc}")
        if self.tts and bool(tts_cfg().get("enabled", True)):
            try:
                self.tts.warm()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"tts: {exc}")
        self._init_error = "; ".join(errors) if errors else None
        self._warmed = True
        if errors:
            logger.warning("Voice warm completed with errors: %s", self._init_error)
        else:
            logger.info("Voice runtime warmed")

    def semaphore(self) -> asyncio.Semaphore:
        if self._sem is None:
            self._sem = asyncio.Semaphore(max_concurrent_inferences())
        return self._sem

    def health(self) -> dict[str, Any]:
        self.ensure_providers()
        return {
            "enabled": voice_enabled(),
            "warmed": self._warmed,
            "max_concurrent_inferences": max_concurrent_inferences(),
            "stt": self.stt.health() if self.stt else {"ready": False},
            "tts": self.tts.health() if self.tts else {"ready": False},
            "last_init_error": self._init_error,
            "chat": {
                "use_existing_chat_service": bool(
                    (voice_cfg().get("chat") or {}).get("use_existing_chat_service", True)
                ),
            },
        }

    def shutdown(self) -> None:
        self.stt = None
        self.tts = None
        self._warmed = False
        self._sem = None


_RUNTIME: VoiceRuntime | None = None
_RUNTIME_LOCK = threading.Lock()


def get_voice_runtime() -> VoiceRuntime:
    global _RUNTIME
    with _RUNTIME_LOCK:
        if _RUNTIME is None:
            _RUNTIME = VoiceRuntime()
        return _RUNTIME


def shutdown_voice_runtime() -> None:
    global _RUNTIME
    with _RUNTIME_LOCK:
        if _RUNTIME is not None:
            _RUNTIME.shutdown()
        _RUNTIME = None
