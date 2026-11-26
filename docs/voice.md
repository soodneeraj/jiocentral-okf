# Voice-enabled OKF chat

Voice is an **interaction mode** on top of the existing React chat (`/app`) and
`rag_answer` pipeline. It does **not** replace the Ollama chat model, embeddings,
Milvus index, or conversation store.

## Features

| Capability | Implementation |
|---|---|
| Speech-to-text | `faster-whisper` (`small`, CPU `int8`) + Silero VAD filter |
| Text-to-speech | Indic Tiny TTS English ONNX (`sulabhkatiyar/indic-tiny-tts-english`), female voice, 24 kHz |
| Chat / RAG | Existing `app.chat.rag_answer` → orchestrator |
| UI | Mic + Voice mode in React composer; transcript editable before Send |
| Streaming | WebSocket `/api/v1/voice/ws` delivers **sentence-level** TTS chunks |

### Honest streaming limits

- **STT** processes a completed utterance (after stop / `audio.input.end`). It is
  VAD-segmented near-real-time transcription, **not** continuous token-level STT.
- **TTS** synthesizes full sentences/utterances. The UI/WebSocket may play
  ordered sentence chunks as they become ready — that is **chunked delivery**,
  not sample-continuous streaming audio from the model.

## Setup

### System

1. Python 3.11 venv with `pip install -r requirements.txt`
2. **FFmpeg** on `PATH` (required to convert browser `webm`/`ogg` to WAV)
3. Ollama + existing chat model from `config.yaml` (`chat_model`) — unchanged by voice
4. Optional: set `voice.warm_on_startup: true` to preload STT/TTS at API boot

### Models

```bash
# Faster-Whisper downloads on first STT call (or warm_on_startup)
# Indic Tiny TTS caches under data/voice_models/indic-tiny-tts-english/
```

ONNX Runtime is used for Indic Tiny TTS (CPU). No GPU required.

### Run

```bash
uvicorn api:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000/app/
```

Enable **Voice mode**, allow microphone, click 🎙️, speak, stop. Transcript fills
the composer (auto-sends in Voice mode). The assistant answer is spoken when
auto-play is on.

## Configuration

See `voice:` in `config.yaml`. Important keys:

- `voice.enabled`
- `voice.stt.model` / `device` / `compute_type` / `cpu_threads`
- `voice.tts.model` / `speaker` / `backend: onnx`
- `voice.languages.*` — enable future Indic languages only after STT+TTS validation
- `voice.max_concurrent_inferences` (default `1` for CPU test hosts)

Voice never overrides `embedding_model` or document indexing.

## API

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/v1/voice/config` | Client capabilities / languages |
| GET | `/api/v1/voice/health` | Model readiness |
| POST | `/api/v1/voice/stt` | multipart audio → transcript |
| POST | `/api/v1/voice/tts` | JSON text → WAV bytes |
| POST | `/api/v1/voice/tts/json` | JSON text → base64 WAV |
| POST | `/api/v1/voice/chat` | audio → STT → existing RAG → TTS |
| POST | `/api/v1/voice/cancel` | cancel session |
| WS | `/api/v1/voice/ws` | interactive session events |

## CPU deployment notes

Target: 8–16 cores, 16 GB RAM, **one** concurrent voice user.

- Keep `max_concurrent_inferences: 1`
- Prefer Whisper `small` or `base` (config-driven)
- Prefer TTS `backend: onnx`
- Do not warm both models on hosts that rarely use voice (`warm_on_startup: false`)

Measure STT/TTS latency on your hardware before promising SLAs.

## Privacy

- Audio is processed in temp files and deleted after the request
- Raw audio is **not** stored in chat history (transcript is the user message)
- `voice.retain_audio` defaults to false

## Attribution

Indic Tiny TTS English — [sulabhkatiyar/indic-tiny-tts-english](https://huggingface.co/sulabhkatiyar/indic-tiny-tts-english)
(training data: LIMMITS / SYSPIN, IISc). Faster-Whisper / Silero VAD as upstream licenses apply.
