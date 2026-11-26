"""Speech-to-text providers."""

from app.voice.stt.base import STTProvider, STTResult
from app.voice.stt.faster_whisper_provider import FasterWhisperSTTProvider

__all__ = ["STTProvider", "STTResult", "FasterWhisperSTTProvider"]
