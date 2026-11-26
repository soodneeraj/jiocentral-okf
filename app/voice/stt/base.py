"""STT provider interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class STTResult:
    text: str
    language: str | None = None
    confidence: float | None = None
    segments: list[dict[str, Any]] = field(default_factory=list)
    duration_ms: float = 0.0
    provider: str = ""
    model: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class STTProvider(ABC):
    name: str = "base"
    supports_streaming_transcripts: bool = False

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
    async def transcribe(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        options: dict[str, Any] | None = None,
    ) -> STTResult:
        ...
