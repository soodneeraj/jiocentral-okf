"""Voice orchestration: STT → existing chat/RAG → TTS."""

from __future__ import annotations

import base64
import time
import uuid
from pathlib import Path
from typing import Any

from app.chat import rag_answer
from app.logger import get_logger
from app.voice.audio import (
    cleanup_path,
    convert_to_wav_16k_mono,
    estimate_duration_seconds,
    max_audio_duration_s,
    validate_upload,
    write_temp_audio,
)
from app.voice.language_registry import (
    default_language,
    list_languages,
    resolve_language,
)
from app.voice.lifecycle import get_voice_runtime
from app.voice.settings import stt_cfg, tts_cfg, voice_cfg, voice_enabled
from app.voice.text_prep import chunk_for_tts, prepare_for_speech

logger = get_logger(__name__)

# In-memory cancel flags for active voice jobs (not persisted).
_CANCELLED: set[str] = set()


def public_config() -> dict[str, Any]:
    runtime = get_voice_runtime()
    stt = stt_cfg()
    tts = tts_cfg()
    return {
        "enabled": voice_enabled(),
        "default_language": default_language(),
        "languages": [lang.to_dict() for lang in list_languages()],
        "stt": {
            "enabled": bool(stt.get("enabled", True)),
            "provider": stt.get("provider"),
            "model": stt.get("model"),
            "vad_enabled": bool(stt.get("vad_enabled", True)),
            "supports_streaming_transcripts": False,
            "max_audio_duration_seconds": stt.get("max_audio_duration_seconds"),
            "max_audio_size_mb": stt.get("max_audio_size_mb"),
            "supported_formats": ["wav", "webm", "ogg", "mp3", "m4a"],
        },
        "tts": {
            "enabled": bool(tts.get("enabled", True)),
            "provider": tts.get("provider"),
            "model": tts.get("model"),
            "speaker": tts.get("speaker"),
            "voices": ["female", "male"],
            "sample_rate": tts.get("sample_rate"),
            "audio_format": tts.get("audio_format"),
            "supports_streaming_audio": False,
            "chunking": "sentence",
        },
        "streaming": {
            "enabled": bool((voice_cfg().get("streaming") or {}).get("enabled", True)),
            "websocket": "/api/v1/voice/ws",
            "note": (
                "WebSocket delivers ordered sentence-level TTS audio chunks and "
                "final STT transcripts. Faster-Whisper processes complete "
                "utterances (VAD-segmented), not continuous token STT."
            ),
        },
        "health": runtime.health(),
    }


def request_cancel(session_id: str) -> dict[str, Any]:
    sid = (session_id or "").strip()
    if not sid:
        return {"cancelled": False, "error": "session_id required"}
    _CANCELLED.add(sid)
    logger.info("voice.cancel session=%s", sid)
    return {"cancelled": True, "session_id": sid}


def is_cancelled(session_id: str | None) -> bool:
    return bool(session_id) and session_id in _CANCELLED


def clear_cancel(session_id: str | None) -> None:
    if session_id:
        _CANCELLED.discard(session_id)


async def transcribe_bytes(
    data: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
    language: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    if not voice_enabled() or not bool(stt_cfg().get("enabled", True)):
        return {"ok": False, "error": "Voice STT is disabled", "status": "disabled"}

    try:
        lang = resolve_language(language)
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "status": "unsupported_language"}

    if not lang.stt:
        return {
            "ok": False,
            "error": f"STT not enabled for language {lang.code}",
            "status": "unsupported_language",
        }

    check = validate_upload(data, filename=filename, content_type=content_type)
    if not check.ok:
        return {"ok": False, "error": check.error, "status": "invalid_audio"}

    suffix = Path(filename or "audio.webm").suffix or ".webm"
    raw_path = write_temp_audio(data, suffix=suffix)
    wav_path: Path | None = None
    try:
        runtime = get_voice_runtime()
        runtime.ensure_providers()
        assert runtime.stt is not None
        async with runtime.semaphore():
            if is_cancelled(session_id):
                return {"ok": False, "error": "Cancelled", "status": "cancelled"}
            wav_path = convert_to_wav_16k_mono(raw_path)
            dur = estimate_duration_seconds(wav_path)
            if dur is not None and dur > max_audio_duration_s():
                return {
                    "ok": False,
                    "error": f"Audio longer than {max_audio_duration_s()}s",
                    "status": "invalid_audio",
                }
            # Whisper language id from BCP-47
            whisper_lang = lang.code.split("-", 1)[0].lower()
            result = await runtime.stt.transcribe(
                wav_path, language=whisper_lang
            )
        if result.error:
            return {
                "ok": False,
                "error": result.error,
                "status": "stt_failed",
                **result.to_dict(),
            }
        if not (result.text or "").strip():
            return {
                "ok": False,
                "error": "Empty transcript",
                "status": "empty_transcript",
                **result.to_dict(),
            }
        return {
            "ok": True,
            "status": "ok",
            "transcript": result.text,
            "detected_language": result.language,
            "configured_language": lang.code,
            "confidence": result.confidence,
            "segments": result.segments,
            "duration_ms": result.duration_ms,
            "provider": result.provider,
            "model": result.model,
            "session_id": session_id,
        }
    except Exception as exc:  # noqa: BLE001
        logger.exception("transcribe_bytes failed: %s", exc)
        return {"ok": False, "error": str(exc), "status": "stt_failed"}
    finally:
        cleanup_path(raw_path)
        if wav_path and wav_path != raw_path:
            cleanup_path(wav_path)


async def synthesize_text(
    text: str,
    *,
    language: str | None = None,
    speaker: str | None = None,
    session_id: str | None = None,
) -> dict[str, Any]:
    if not voice_enabled() or not bool(tts_cfg().get("enabled", True)):
        return {"ok": False, "error": "Voice TTS is disabled", "status": "disabled"}

    try:
        lang = resolve_language(language)
    except ValueError as exc:
        return {"ok": False, "error": str(exc), "status": "unsupported_language"}
    if not lang.tts:
        return {
            "ok": False,
            "error": f"TTS not enabled for language {lang.code}",
            "status": "unsupported_language",
        }

    max_len = int(tts_cfg().get("max_text_length") or 5000)
    speakable = prepare_for_speech(text, max_chars=max_len)
    if not speakable:
        return {"ok": False, "error": "Nothing speakable in text", "status": "empty_text"}

    if is_cancelled(session_id):
        return {"ok": False, "error": "Cancelled", "status": "cancelled"}

    runtime = get_voice_runtime()
    runtime.ensure_providers()
    assert runtime.tts is not None
    voice = speaker or str(tts_cfg().get("speaker") or "female")
    async with runtime.semaphore():
        if is_cancelled(session_id):
            return {"ok": False, "error": "Cancelled", "status": "cancelled"}
        result = await runtime.tts.synthesize(
            speakable, language=lang.code, speaker=voice
        )
    if result.error or not result.audio:
        return {
            "ok": False,
            "error": result.error or "TTS produced no audio",
            "status": "tts_failed",
            **result.to_dict(),
        }
    return {
        "ok": True,
        "status": "ok",
        "audio_base64": base64.b64encode(result.audio).decode("ascii"),
        "content_type": result.content_type,
        "sample_rate": result.sample_rate,
        "audio_format": result.audio_format,
        "language": result.language,
        "speaker": result.speaker,
        "duration_ms": result.duration_ms,
        "processing_ms": result.processing_ms,
        "provider": result.provider,
        "model": result.model,
        "speakable_text": speakable,
        "session_id": session_id,
    }


async def synthesize_chunks(
    text: str,
    *,
    language: str | None = None,
    speaker: str | None = None,
    session_id: str | None = None,
) -> list[dict[str, Any]]:
    """Sentence-chunk TTS for ordered playback / WebSocket streaming."""
    chunks = chunk_for_tts(text, max_chunk_chars=280)
    out: list[dict[str, Any]] = []
    for i, piece in enumerate(chunks):
        if is_cancelled(session_id):
            out.append({"ok": False, "status": "cancelled", "index": i})
            break
        part = await synthesize_text(
            piece, language=language, speaker=speaker, session_id=session_id
        )
        part["index"] = i
        part["text"] = piece
        out.append(part)
        if not part.get("ok"):
            break
    return out


async def voice_chat(
    data: bytes,
    *,
    filename: str | None = None,
    content_type: str | None = None,
    language: str | None = None,
    speaker: str | None = None,
    conversation_id: str | None = None,
    history: list[dict[str, str]] | None = None,
    user_id: str = "anonymous",
    access_scopes: list[str] | None = None,
    top_k: int = 10,
    session_id: str | None = None,
    include_audio: bool = True,
) -> dict[str, Any]:
    """STT → existing rag_answer → optional TTS. Preserves citations/history."""
    sid = session_id or str(uuid.uuid4())
    clear_cancel(sid)
    t0 = time.perf_counter()

    stt = await transcribe_bytes(
        data,
        filename=filename,
        content_type=content_type,
        language=language,
        session_id=sid,
    )
    if not stt.get("ok"):
        return {
            "ok": False,
            "session_id": sid,
            "status": stt.get("status") or "stt_failed",
            "error": stt.get("error"),
            "stt": stt,
            "total_ms": (time.perf_counter() - t0) * 1000,
        }

    transcript = str(stt.get("transcript") or "").strip()
    if is_cancelled(sid):
        return {
            "ok": False,
            "session_id": sid,
            "status": "cancelled",
            "error": "Cancelled",
            "stt": stt,
            "total_ms": (time.perf_counter() - t0) * 1000,
        }

    t_chat = time.perf_counter()
    try:
        chat = rag_answer(
            transcript,
            top_k=top_k,
            history=history,
            conversation_id=conversation_id,
            user_id=user_id,
            access_scopes=access_scopes,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("voice chat RAG failed: %s", exc)
        return {
            "ok": False,
            "session_id": sid,
            "status": "chat_failed",
            "error": str(exc),
            "stt": stt,
            "transcript": transcript,
            "total_ms": (time.perf_counter() - t0) * 1000,
        }
    chat_ms = (time.perf_counter() - t_chat) * 1000
    answer = str(chat.get("answer") or "")

    tts_payload: dict[str, Any] | None = None
    if include_audio and answer and not is_cancelled(sid):
        tts_payload = await synthesize_text(
            answer, language=language, speaker=speaker, session_id=sid
        )

    return {
        "ok": True,
        "status": "ok",
        "session_id": sid,
        "transcript": transcript,
        "stt": stt,
        "answer": answer,
        "conversation_id": chat.get("conversation_id") or conversation_id,
        "message_id": chat.get("message_id"),
        "sources": chat.get("sources") or [],
        "images": chat.get("images") or [],
        "warnings": chat.get("warnings") or [],
        "mode": chat.get("query_mode") or chat.get("mode"),
        "confidence": chat.get("confidence"),
        "tts": tts_payload,
        "chat_ms": chat_ms,
        "total_ms": (time.perf_counter() - t0) * 1000,
    }
