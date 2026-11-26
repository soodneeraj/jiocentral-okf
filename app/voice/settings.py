"""Voice configuration helpers (reads nested `voice:` from config.yaml)."""

from __future__ import annotations

from typing import Any

from app.utils import load_config


def voice_cfg() -> dict[str, Any]:
    cfg = load_config()
    raw = cfg.get("voice")
    return dict(raw) if isinstance(raw, dict) else {}


def voice_enabled() -> bool:
    return bool(voice_cfg().get("enabled", False))


def stt_cfg() -> dict[str, Any]:
    raw = voice_cfg().get("stt")
    return dict(raw) if isinstance(raw, dict) else {}


def tts_cfg() -> dict[str, Any]:
    raw = voice_cfg().get("tts")
    return dict(raw) if isinstance(raw, dict) else {}


def streaming_cfg() -> dict[str, Any]:
    raw = voice_cfg().get("streaming")
    return dict(raw) if isinstance(raw, dict) else {}


def languages_cfg() -> dict[str, Any]:
    raw = voice_cfg().get("languages")
    return dict(raw) if isinstance(raw, dict) else {}


def max_concurrent_inferences() -> int:
    try:
        return max(1, int(voice_cfg().get("max_concurrent_inferences") or 1))
    except (TypeError, ValueError):
        return 1
