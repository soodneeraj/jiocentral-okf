"""Central language registry for voice STT/TTS/chat support."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from app.voice.settings import languages_cfg, voice_cfg


@dataclass
class LanguageInfo:
    code: str
    display_name: str
    enabled: bool
    stt: bool
    tts: bool
    chat: bool
    rag: bool
    status: str  # tested | experimental | planned

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def list_languages(*, enabled_only: bool = False) -> list[LanguageInfo]:
    out: list[LanguageInfo] = []
    for code, raw in (languages_cfg() or {}).items():
        if not isinstance(raw, dict):
            continue
        info = LanguageInfo(
            code=str(code),
            display_name=str(raw.get("display_name") or code),
            enabled=bool(raw.get("enabled")),
            stt=bool(raw.get("stt")),
            tts=bool(raw.get("tts")),
            chat=bool(raw.get("chat")),
            rag=bool(raw.get("rag")),
            status=str(raw.get("status") or "planned"),
        )
        if enabled_only and not info.enabled:
            continue
        out.append(info)
    return out


def get_language(code: str | None) -> LanguageInfo | None:
    if not code:
        return None
    key = str(code).strip()
    for lang in list_languages():
        if lang.code.lower() == key.lower():
            return lang
    return None


def default_language() -> str:
    return str(voice_cfg().get("default_language") or "en-IN")


def resolve_language(requested: str | None) -> LanguageInfo:
    """Resolve a requested language or fall back to default; raise if unsupported."""
    code = (requested or "").strip() or default_language()
    lang = get_language(code)
    if lang is None:
        raise ValueError(f"Unknown language: {code}")
    if not lang.enabled:
        raise ValueError(f"Language '{code}' is not enabled")
    return lang
