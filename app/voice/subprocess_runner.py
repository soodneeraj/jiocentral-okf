"""Run voice ML work in an isolated Python subprocess (avoids Milvus native conflicts)."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from typing import Any

from app.logger import get_logger

logger = get_logger(__name__)


def run_voice_worker(
    args: list[str],
    *,
    timeout_s: float = 300,
) -> dict[str, Any]:
    """
    Invoke ``python -m app.voice.worker ...`` and parse the JSON line on stdout.

    The worker process must not import pymilvus — see worker.py docstring.
    """
    cmd = [sys.executable, "-m", "app.voice.worker", *args]
    t0 = time.perf_counter()
    logger.info("voice.worker start: %s", " ".join(args[:6]))
    try:
        proc = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            shell=False,
        )
    except subprocess.TimeoutExpired:
        return {
            "ok": False,
            "error": f"Voice worker timed out after {timeout_s}s",
        }
    elapsed = (time.perf_counter() - t0) * 1000
    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()
    if proc.returncode != 0 and not stdout:
        return {
            "ok": False,
            "error": stderr[-800:] or f"Voice worker exited {proc.returncode}",
            "duration_ms": elapsed,
        }
    # Worker prints one JSON object; ignore leading log noise if any
    line = stdout.splitlines()[-1] if stdout else ""
    try:
        data = json.loads(line)
    except json.JSONDecodeError:
        return {
            "ok": False,
            "error": f"Invalid worker output: {line[:400] or stderr[-400:]}",
            "duration_ms": elapsed,
        }
    if isinstance(data, dict):
        data.setdefault("duration_ms", elapsed)
        if proc.returncode != 0:
            data["ok"] = False
            data.setdefault("error", stderr[-400:] or f"exit {proc.returncode}")
        return data
    return {"ok": False, "error": "Worker returned non-object JSON", "duration_ms": elapsed}
