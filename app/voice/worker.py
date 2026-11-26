"""
Isolated voice worker process.

On Windows, importing pymilvus (gRPC native) into the API process then loading
Faster-Whisper (CTranslate2) or ONNX Runtime can access-violate (0xC0000005).
This module is invoked via subprocess and must NOT import pymilvus/app.index.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path


def _stt(args: argparse.Namespace) -> int:
    from faster_whisper import WhisperModel

    t0 = time.perf_counter()
    model = WhisperModel(
        args.model,
        device=args.device,
        compute_type=args.compute_type,
        cpu_threads=args.cpu_threads,
    )
    lang = args.language or None
    if lang in {"auto", "detect", ""}:
        lang = None
    segments_iter, info = model.transcribe(
        args.audio,
        language=lang,
        vad_filter=bool(args.vad),
        vad_parameters={"min_silence_duration_ms": args.min_silence_ms, "speech_pad_ms": 400},
        beam_size=args.beam_size,
    )
    segments = list(segments_iter)
    text = " ".join((s.text or "").strip() for s in segments).strip()
    payload = {
        "ok": True,
        "text": text,
        "language": getattr(info, "language", None),
        "confidence": getattr(info, "language_probability", None),
        "segments": [
            {
                "start": float(getattr(s, "start", 0) or 0),
                "end": float(getattr(s, "end", 0) or 0),
                "text": (s.text or "").strip(),
            }
            for s in segments
        ],
        "duration_ms": (time.perf_counter() - t0) * 1000,
        "provider": "faster_whisper",
        "model": args.model,
    }
    print(json.dumps(payload), flush=True)
    return 0


def _tts(args: argparse.Namespace) -> int:
    import sys as _sys

    from huggingface_hub import snapshot_download

    t0 = time.perf_counter()
    cache = Path(args.cache_dir)
    cache.mkdir(parents=True, exist_ok=True)
    if args.backend == "onnx":
        folder = snapshot_download(
            args.model_id,
            local_dir=str(cache),
            ignore_patterns=["*.safetensors"],
        )
        _sys.path.insert(0, folder)
        from indic_tiny_tts import TinyTTSOnnx

        tts = TinyTTSOnnx.from_pretrained(folder)
    else:
        folder = snapshot_download(
            args.model_id,
            local_dir=str(cache),
            ignore_patterns=["onnx/*"],
        )
        _sys.path.insert(0, folder)
        from indic_tiny_tts import TinyTTS

        tts = TinyTTS.from_pretrained(folder, device="cpu", threads=args.cpu_threads)

    kwargs = {"voice": args.speaker}
    if abs(args.speed - 1.0) > 1e-3:
        kwargs["speed"] = args.speed
    wav = tts.synthesize(args.text, **kwargs)
    out = Path(args.out)
    # Prefer package helper when present
    if hasattr(tts, "save_wav"):
        tts.save_wav(wav, str(out))
    else:
        import numpy as np
        import soundfile as sf

        sf.write(str(out), np.asarray(wav, dtype=np.float32), args.sample_rate)

    payload = {
        "ok": True,
        "out": str(out),
        "sample_rate": args.sample_rate,
        "speaker": args.speaker,
        "language": args.language,
        "provider": "indic_tiny_tts",
        "model": args.model_id,
        "duration_ms": (time.perf_counter() - t0) * 1000,
    }
    print(json.dumps(payload), flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="okf-voice-worker")
    sub = parser.add_subparsers(dest="cmd", required=True)

    stt = sub.add_parser("stt")
    stt.add_argument("--audio", required=True)
    stt.add_argument("--model", default="small")
    stt.add_argument("--device", default="cpu")
    stt.add_argument("--compute-type", default="int8", dest="compute_type")
    stt.add_argument("--cpu-threads", type=int, default=4, dest="cpu_threads")
    stt.add_argument("--language", default=None)
    stt.add_argument("--vad", type=int, default=1)
    stt.add_argument("--min-silence-ms", type=int, default=500, dest="min_silence_ms")
    stt.add_argument("--beam-size", type=int, default=1, dest="beam_size")

    tts = sub.add_parser("tts")
    tts.add_argument("--text", required=True)
    tts.add_argument("--out", required=True)
    tts.add_argument("--model-id", default="sulabhkatiyar/indic-tiny-tts-english")
    tts.add_argument("--backend", default="onnx")
    tts.add_argument("--cache-dir", required=True)
    tts.add_argument("--speaker", default="female")
    tts.add_argument("--language", default="en-IN")
    tts.add_argument("--sample-rate", type=int, default=24000, dest="sample_rate")
    tts.add_argument("--cpu-threads", type=int, default=4, dest="cpu_threads")
    tts.add_argument("--speed", type=float, default=1.0)

    args = parser.parse_args(argv)
    try:
        if args.cmd == "stt":
            return _stt(args)
        if args.cmd == "tts":
            return _tts(args)
        return 2
    except Exception as exc:  # noqa: BLE001
        print(json.dumps({"ok": False, "error": str(exc)}), flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())
