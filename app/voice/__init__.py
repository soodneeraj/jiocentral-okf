"""Voice subsystem: STT + TTS layered on the existing OKF chat/RAG pipeline."""

from __future__ import annotations

from app.voice.lifecycle import get_voice_runtime, shutdown_voice_runtime

__all__ = ["get_voice_runtime", "shutdown_voice_runtime"]
