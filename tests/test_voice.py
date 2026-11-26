"""Unit tests for voice text prep, config, and API wiring (mocked providers)."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.voice.language_registry import default_language, list_languages, resolve_language
from app.voice.text_prep import chunk_for_tts, prepare_for_speech


def test_prepare_for_speech_strips_markdown_and_citations():
    raw = (
        "## Steps\n"
        "1. Open **CRM** and check the [booking](https://example.com).\n"
        "```\ncode block\n```\n"
        "Sources:\n"
        "manual.pdf p.12\n"
    )
    out = prepare_for_speech(raw)
    assert "**" not in out
    assert "```" not in out
    assert "https://" not in out
    assert "Sources" not in out
    assert "Open CRM" in out or "CRM" in out


def test_chunk_for_tts_respects_sentences():
    text = "First sentence. Second sentence! Third one?"
    chunks = chunk_for_tts(text, max_chunk_chars=40)
    assert len(chunks) >= 2
    assert all(c.strip() for c in chunks)


def test_language_registry_default_en_in():
    assert default_language() == "en-IN"
    langs = list_languages(enabled_only=True)
    assert any(l.code == "en-IN" for l in langs)
    lang = resolve_language("en-IN")
    assert lang.stt and lang.tts
    with pytest.raises(ValueError):
        resolve_language("hi-IN")  # planned / disabled by default


def test_validate_upload_rejects_empty():
    from app.voice.audio import validate_upload

    bad = validate_upload(b"", filename="x.webm", content_type="audio/webm")
    assert not bad.ok


def test_wav_roundtrip_helper():
    import numpy as np

    from app.voice.audio import wav_bytes_from_float32

    pcm = np.zeros(2400, dtype=np.float32)
    wav = wav_bytes_from_float32(pcm, sample_rate=24000)
    assert wav[:4] == b"RIFF"
    assert len(wav) > 44


def test_public_config_shape():
    from app.voice.service import public_config

    cfg = public_config()
    assert "enabled" in cfg
    assert "stt" in cfg
    assert "tts" in cfg
    assert cfg["stt"]["supports_streaming_transcripts"] is False
    assert cfg["tts"]["supports_streaming_audio"] is False


def test_voice_config_endpoint():
    from fastapi.testclient import TestClient

    from api import app

    client = TestClient(app)
    res = client.get("/api/v1/voice/config")
    assert res.status_code == 200
    body = res.json()
    assert "languages" in body
    assert body["default_language"] == "en-IN"


def test_voice_health_endpoint():
    from fastapi.testclient import TestClient

    from api import app

    client = TestClient(app)
    res = client.get("/api/v1/voice/health")
    assert res.status_code == 200
    body = res.json()
    assert "stt" in body and "tts" in body


def test_synthesize_text_uses_provider_mock():
    import asyncio

    from app.voice.tts.base import TTSResult

    fake = MagicMock()
    fake.synthesize = AsyncMock(
        return_value=TTSResult(
            audio=b"RIFF....",
            content_type="audio/wav",
            provider="mock",
            model="mock",
            speaker="female",
            language="en-IN",
        )
    )
    runtime = MagicMock()
    runtime.ensure_providers = MagicMock()
    runtime.tts = fake
    sem = AsyncMock()
    sem.__aenter__ = AsyncMock(return_value=None)
    sem.__aexit__ = AsyncMock(return_value=None)
    runtime.semaphore = MagicMock(return_value=sem)

    async def _run():
        with patch("app.voice.service.get_voice_runtime", return_value=runtime):
            with patch("app.voice.service.voice_enabled", return_value=True):
                from app.voice.service import synthesize_text

                return await synthesize_text("Hello there.", language="en-IN")

    out = asyncio.run(_run())
    assert out["ok"] is True
    assert out["audio_base64"]
    fake.synthesize.assert_awaited()


def test_voice_chat_reuses_rag_answer():
    import asyncio

    stt_ok = {
        "ok": True,
        "status": "ok",
        "transcript": "How do I book a hold?",
        "provider": "mock",
    }
    chat_ok = {
        "answer": "Open CRM and create a booking.",
        "conversation_id": "c1",
        "sources": [{"source": "manual.pdf", "page": 3}],
        "images": [],
        "warnings": [],
        "message_id": "m1",
    }

    async def _run():
        with (
            patch("app.voice.service.transcribe_bytes", AsyncMock(return_value=stt_ok)),
            patch("app.voice.service.rag_answer", return_value=chat_ok) as rag,
            patch("app.voice.service.voice_enabled", return_value=True),
            patch(
                "app.voice.service.synthesize_text",
                AsyncMock(return_value={"ok": True, "audio_base64": "AA=="}),
            ),
        ):
            from app.voice.service import voice_chat

            out = await voice_chat(b"fake-audio", filename="x.webm", include_audio=True)
            return out, rag

    out, rag = asyncio.run(_run())
    assert out["ok"] is True
    assert out["transcript"] == "How do I book a hold?"
    assert out["answer"].startswith("Open CRM")
    assert out["sources"]
    rag.assert_called_once()
    assert rag.call_args.args[0] == "How do I book a hold?"
