/** Browser voice helpers for OKF chat (MediaRecorder + TTS playback). */

const API = "";

function formatApiError(data, status, fallback) {
  const detail = data?.detail ?? data?.error;
  if (typeof detail === "string" && detail.trim()) return detail;
  if (Array.isArray(detail)) {
    return detail
      .map((d) => d?.msg || d?.message || JSON.stringify(d))
      .filter(Boolean)
      .join("; ");
  }
  if (detail && typeof detail === "object") {
    return detail.msg || detail.message || JSON.stringify(detail);
  }
  return `${fallback} (${status})`;
}

export async function fetchVoiceConfig() {
  const res = await fetch(`${API}/api/v1/voice/config`);
  if (!res.ok) throw new Error(`Voice config failed (${res.status})`);
  return res.json();
}

export async function transcribeBlob(blob, { language, sessionId, filename } = {}) {
  const fd = new FormData();
  fd.append("audio", blob, filename || "recording.webm");
  if (language) fd.append("language", language);
  if (sessionId) fd.append("session_id", sessionId);
  const res = await fetch(`${API}/api/v1/voice/stt`, { method: "POST", body: fd });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(formatApiError(data, res.status, "STT failed"));
  return data;
}

export async function synthesizeSpeech(text, { language, speaker, sessionId } = {}) {
  const res = await fetch(`${API}/api/v1/voice/tts/json`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      text,
      language: language || undefined,
      speaker: speaker || undefined,
      session_id: sessionId || undefined,
    }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(formatApiError(data, res.status, "TTS failed"));
  return data;
}

export async function cancelVoiceSession(sessionId) {
  if (!sessionId) return;
  try {
    await fetch(`${API}/api/v1/voice/cancel`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
  } catch {
    /* ignore */
  }
}

export function base64ToObjectUrl(b64, contentType = "audio/wav") {
  const bin = atob(b64);
  const bytes = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) bytes[i] = bin.charCodeAt(i);
  const blob = new Blob([bytes], { type: contentType });
  return URL.createObjectURL(blob);
}

export function pickRecorderMime() {
  const candidates = [
    "audio/webm;codecs=opus",
    "audio/webm",
    "audio/ogg;codecs=opus",
    "audio/mp4",
  ];
  if (typeof MediaRecorder === "undefined") return "";
  for (const c of candidates) {
    if (MediaRecorder.isTypeSupported?.(c)) return c;
  }
  return "";
}

export class AudioQueuePlayer {
  constructor() {
    this._queue = [];
    this._audio = null;
    this._url = null;
    this._playing = false;
    this.onState = null;
  }

  get playing() {
    return this._playing;
  }

  _emit(state) {
    this.onState?.(state);
  }

  enqueueBase64(b64, contentType = "audio/wav") {
    this._queue.push({ b64, contentType });
    if (!this._playing) this._pump();
  }

  stop() {
    this._queue = [];
    if (this._audio) {
      try {
        this._audio.pause();
        this._audio.src = "";
      } catch {
        /* ignore */
      }
      this._audio = null;
    }
    if (this._url) {
      URL.revokeObjectURL(this._url);
      this._url = null;
    }
    this._playing = false;
    this._emit("idle");
  }

  _pump() {
    if (!this._queue.length) {
      this._playing = false;
      this._emit("idle");
      return;
    }
    const next = this._queue.shift();
    if (this._url) URL.revokeObjectURL(this._url);
    this._url = base64ToObjectUrl(next.b64, next.contentType);
    const audio = new Audio(this._url);
    this._audio = audio;
    this._playing = true;
    this._emit("playing");
    audio.onended = () => this._pump();
    audio.onerror = () => this._pump();
    audio.play().catch(() => this._pump());
  }
}
