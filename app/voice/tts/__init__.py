"""Text-to-speech providers."""

from app.voice.tts.base import TTSProvider, TTSResult
from app.voice.tts.indic_tiny_tts_provider import IndicTinyTTSProvider

__all__ = ["TTSProvider", "TTSResult", "IndicTinyTTSProvider"]
