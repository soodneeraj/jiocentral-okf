"""TTS provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from typing import Any, AsyncIterator


@dataclass
class TTSResult:
    audio: bytes
    sample_rate: int = 24000
    audio_format: str = "wav"
    content_type: str = "audio/wav"
    language: str | None = None
    speaker: str | None = None
    provider: str = ""
    model: str = ""
    duration_ms: float = 0.0
    processing_ms: float = 0.0
    error: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("audio", None)
        d["audio_bytes"] = len(self.audio or b"")
        return d


class TTSProvider(ABC):
    name: str = "base"
    supports_streaming_audio: bool = False

    @abstractmethod
    def warm(self) -> None:
        ...

    @abstractmethod
    def is_ready(self) -> bool:
        ...

    @abstractmethod
    def health(self) -> dict[str, Any]:
        ...

    @abstractmethod
    async def synthesize(
        self,
        text: str,
        *,
        language: str | None = None,
        speaker: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> TTSResult:
        ...

    async def synthesize_stream(
        self,
        text: str,
        *,
        language: str | None = None,
        speaker: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> AsyncIterator[TTSResult]:
        """Default: yield a single full result (sentence chunking is upstream)."""
        result = await self.synthesize(
            text, language=language, speaker=speaker, options=options
        )
        yield result
