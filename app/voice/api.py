"""REST + WebSocket voice endpoints under /api/v1/voice/*."""

from __future__ import annotations

import asyncio
import base64
import json
import uuid
from typing import Any

from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.chat import rag_answer
from app.logger import get_logger
from app.security import get_current_user
from app.voice.lifecycle import get_voice_runtime
from app.voice.service import (
    clear_cancel,
    is_cancelled,
    public_config,
    request_cancel,
    synthesize_chunks,
    synthesize_text,
    transcribe_bytes,
    voice_chat,
)
from app.voice.settings import voice_enabled

logger = get_logger(__name__)

router = APIRouter(prefix="/api/v1/voice", tags=["voice"])


class TTSRequest(BaseModel):
    text: str
    language: str | None = None
    speaker: str | None = None
    session_id: str | None = None


class CancelRequest(BaseModel):
    session_id: str


class VoiceChatJson(BaseModel):
    """Optional JSON companion fields; audio still uploaded as multipart preferentially."""

    language: str | None = None
    speaker: str | None = None
    conversation_id: str | None = None
    history: list[dict[str, str]] = Field(default_factory=list)
    top_k: int = 10
    session_id: str | None = None
    include_audio: bool = True


def _require_voice_enabled() -> None:
    if not voice_enabled():
        raise HTTPException(status_code=503, detail="Voice subsystem is disabled")


@router.get("/config")
def voice_config(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    _ = user
    return public_config()


@router.get("/health")
def voice_health(user: dict[str, Any] = Depends(get_current_user)) -> dict[str, Any]:
    _ = user
    return get_voice_runtime().health()


@router.post("/stt")
async def voice_stt(
    audio: UploadFile = File(...),
    language: str | None = Form(default=None),
    session_id: str | None = Form(default=None),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    _ = user
    _require_voice_enabled()
    data = await audio.read()
    result = await transcribe_bytes(
        data,
        filename=audio.filename,
        content_type=audio.content_type,
        language=language,
        session_id=session_id,
    )
    if not result.get("ok"):
        status = result.get("status")
        code = 400 if status in {"invalid_audio", "empty_transcript", "unsupported_language"} else 500
        if status == "disabled":
            code = 503
        if status == "cancelled":
            code = 409
        raise HTTPException(status_code=code, detail=result.get("error") or "STT failed")
    return result


@router.post("/tts")
async def voice_tts(
    body: TTSRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> Response:
    _ = user
    _require_voice_enabled()
    result = await synthesize_text(
        body.text,
        language=body.language,
        speaker=body.speaker,
        session_id=body.session_id,
    )
    if not result.get("ok"):
        status = result.get("status")
        code = 400 if status in {"empty_text", "unsupported_language"} else 500
        if status == "disabled":
            code = 503
        if status == "cancelled":
            code = 409
        raise HTTPException(status_code=code, detail=result.get("error") or "TTS failed")
    audio_b64 = result.get("audio_base64") or ""
    raw = base64.b64decode(audio_b64)
    headers = {
        "X-OKF-Voice-Provider": str(result.get("provider") or ""),
        "X-OKF-Voice-Speaker": str(result.get("speaker") or ""),
        "X-OKF-Voice-Language": str(result.get("language") or ""),
        "X-OKF-Voice-Duration-Ms": str(result.get("duration_ms") or 0),
    }
    return Response(
        content=raw,
        media_type=str(result.get("content_type") or "audio/wav"),
        headers=headers,
    )


@router.post("/tts/json")
async def voice_tts_json(
    body: TTSRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    """JSON TTS (base64) for clients that prefer not to handle raw audio blobs."""
    _ = user
    _require_voice_enabled()
    result = await synthesize_text(
        body.text,
        language=body.language,
        speaker=body.speaker,
        session_id=body.session_id,
    )
    if not result.get("ok"):
        raise HTTPException(status_code=400, detail=result.get("error") or "TTS failed")
    return result


@router.post("/chat")
async def voice_chat_endpoint(
    audio: UploadFile = File(...),
    language: str | None = Form(default=None),
    speaker: str | None = Form(default=None),
    conversation_id: str | None = Form(default=None),
    history_json: str | None = Form(default=None),
    top_k: int = Form(default=10),
    session_id: str | None = Form(default=None),
    include_audio: bool = Form(default=True),
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    _require_voice_enabled()
    history: list[dict[str, str]] = []
    if history_json:
        try:
            parsed = json.loads(history_json)
            if isinstance(parsed, list):
                history = parsed
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid history_json") from exc

    data = await audio.read()
    result = await voice_chat(
        data,
        filename=audio.filename,
        content_type=audio.content_type,
        language=language,
        speaker=speaker,
        conversation_id=conversation_id,
        history=history,
        user_id=str(user.get("username") or "anonymous"),
        access_scopes=list(user.get("access_scopes") or []),
        top_k=top_k,
        session_id=session_id,
        include_audio=include_audio,
    )
    if not result.get("ok"):
        status = result.get("status")
        code = 400
        if status in {"chat_failed", "stt_failed", "tts_failed"}:
            code = 500
        if status == "cancelled":
            code = 409
        if status == "disabled":
            code = 503
        raise HTTPException(status_code=code, detail=result.get("error") or "Voice chat failed")
    return result


@router.post("/cancel")
def voice_cancel(
    body: CancelRequest,
    user: dict[str, Any] = Depends(get_current_user),
) -> dict[str, Any]:
    _ = user
    return request_cancel(body.session_id)


@router.websocket("/ws")
async def voice_ws(websocket: WebSocket) -> None:
    """
    Interactive voice session.

    Control frames are JSON text. Audio input may be binary (raw upload bytes)
    after an `audio.input.start` event, or base64 in `audio.input.chunk`.

    STT: utterance-level (final transcript after audio.input.end).
    TTS: sentence-level audio chunks (not sample-continuous streaming).
    """
    await websocket.accept()
    session_id = str(uuid.uuid4())
    language = None
    speaker = None
    conversation_id = None
    history: list[dict[str, str]] = []
    audio_buf = bytearray()
    audio_filename = "audio.webm"
    audio_ctype = "audio/webm"
    receiving_audio = False
    seq_seen: set[int] = set()

    async def send_event(event: str, **payload: Any) -> None:
        await websocket.send_json({"event": event, "session_id": session_id, **payload})

    try:
        if not voice_enabled():
            await send_event("session.error", error="Voice disabled", code="disabled")
            await websocket.close()
            return

        await send_event(
            "session.ready",
            config=public_config(),
            note=(
                "Send session.start, then audio.input.start / binary or base64 chunks / "
                "audio.input.end. STT returns stt.final for the full utterance; TTS "
                "returns ordered tts.audio.chunk events per sentence."
            ),
        )

        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                if not receiving_audio:
                    await send_event(
                        "session.error",
                        error="Binary audio before audio.input.start",
                        code="protocol",
                    )
                    continue
                audio_buf.extend(message["bytes"])
                continue

            raw_text = message.get("text")
            if not raw_text:
                continue
            try:
                data = json.loads(raw_text)
            except json.JSONDecodeError:
                await send_event("session.error", error="Invalid JSON", code="protocol")
                continue

            event = str(data.get("event") or "")
            if event == "session.start":
                language = data.get("language") or language
                speaker = data.get("speaker") or speaker
                conversation_id = data.get("conversation_id") or conversation_id
                if isinstance(data.get("history"), list):
                    history = data["history"]
                clear_cancel(session_id)
                await send_event("session.start", language=language, speaker=speaker)
                continue

            if event == "session.cancel":
                request_cancel(session_id)
                receiving_audio = False
                audio_buf.clear()
                await send_event("session.cancel", ok=True)
                continue

            if event == "audio.input.start":
                receiving_audio = True
                audio_buf.clear()
                seq_seen.clear()
                audio_filename = str(data.get("filename") or "audio.webm")
                audio_ctype = str(data.get("content_type") or "audio/webm")
                await send_event("audio.input.start")
                continue

            if event == "audio.input.chunk":
                if not receiving_audio:
                    await send_event(
                        "session.error",
                        error="chunk without audio.input.start",
                        code="protocol",
                    )
                    continue
                seq = data.get("sequence")
                if isinstance(seq, int):
                    if seq in seq_seen:
                        continue
                    seq_seen.add(seq)
                b64 = data.get("audio_base64") or data.get("data")
                if b64:
                    try:
                        audio_buf.extend(base64.b64decode(b64))
                    except Exception:  # noqa: BLE001
                        await send_event(
                            "session.error", error="Bad audio_base64", code="invalid_audio"
                        )
                continue

            if event == "audio.input.end":
                receiving_audio = False
                blob = bytes(audio_buf)
                audio_buf.clear()
                await send_event("audio.input.end", bytes=len(blob))
                if is_cancelled(session_id):
                    await send_event("session.cancel", ok=True)
                    continue

                stt = await transcribe_bytes(
                    blob,
                    filename=audio_filename,
                    content_type=audio_ctype,
                    language=language,
                    session_id=session_id,
                )
                if not stt.get("ok"):
                    await send_event(
                        "session.error",
                        error=stt.get("error"),
                        code=stt.get("status") or "stt_failed",
                        stt=stt,
                    )
                    continue
                transcript = stt.get("transcript") or ""
                await send_event("stt.final", transcript=transcript, stt=stt)

                await send_event("chat.start", transcript=transcript)
                try:
                    chat = await asyncio.to_thread(
                        rag_answer,
                        transcript,
                        top_k=int(data.get("top_k") or 10),
                        history=history,
                        conversation_id=conversation_id,
                        user_id="anonymous",
                    )
                except Exception as exc:  # noqa: BLE001
                    await send_event(
                        "session.error", error=str(exc), code="chat_failed"
                    )
                    continue

                if is_cancelled(session_id):
                    await send_event("session.cancel", ok=True)
                    continue

                answer = str(chat.get("answer") or "")
                conversation_id = chat.get("conversation_id") or conversation_id
                await send_event(
                    "chat.final",
                    answer=answer,
                    conversation_id=conversation_id,
                    sources=chat.get("sources") or [],
                    images=chat.get("images") or [],
                    warnings=chat.get("warnings") or [],
                    message_id=chat.get("message_id"),
                )

                # Update local history for multi-turn WS sessions
                history = list(history or [])
                history.append({"role": "user", "content": transcript})
                history.append({"role": "assistant", "content": answer})

                await send_event("tts.start")
                parts = await synthesize_chunks(
                    answer, language=language, speaker=speaker, session_id=session_id
                )
                for part in parts:
                    if is_cancelled(session_id):
                        await send_event("session.cancel", ok=True)
                        break
                    if not part.get("ok"):
                        await send_event(
                            "session.error",
                            error=part.get("error"),
                            code=part.get("status") or "tts_failed",
                            index=part.get("index"),
                        )
                        break
                    await send_event(
                        "tts.audio.chunk",
                        index=part.get("index"),
                        text=part.get("text"),
                        audio_base64=part.get("audio_base64"),
                        content_type=part.get("content_type"),
                        sample_rate=part.get("sample_rate"),
                        duration_ms=part.get("duration_ms"),
                    )
                else:
                    await send_event("tts.audio.end", chunks=len(parts))
                continue

            if event == "session.end":
                await send_event("session.end")
                break

            await send_event(
                "session.error",
                error=f"Unknown event: {event}",
                code="protocol",
            )
    except WebSocketDisconnect:
        logger.info("voice ws disconnected session=%s", session_id)
    except Exception as exc:  # noqa: BLE001
        logger.exception("voice ws error: %s", exc)
        try:
            await send_event("session.error", error=str(exc), code="internal")
        except Exception:  # noqa: BLE001
            pass
    finally:
        clear_cancel(session_id)
