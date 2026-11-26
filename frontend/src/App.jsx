import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  AudioQueuePlayer,
  cancelVoiceSession,
  fetchVoiceConfig,
  pickRecorderMime,
  synthesizeSpeech,
  transcribeBlob,
} from "./voice";

const API = "";

const PROGRESS_STEPS = [
  "Understanding your question…",
  "Searching document text…",
  "Searching figures…",
  "Assembling evidence…",
  "Generating grounded answer…",
];

function imageUrl(path) {
  if (!path) return "";
  if (path.startsWith("http") || path.startsWith("/")) return path;
  const name = path.split("/").pop();
  if (name && /\.(png|jpe?g|webp|gif|bmp|svg)$/i.test(name)) {
    return `/static/images/${encodeURIComponent(name)}`;
  }
  return `/static/bundle/${path.split("/").map(encodeURIComponent).join("/")}`;
}

function formatDuration(ms) {
  if (ms == null || Number.isNaN(ms)) return "";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  const sec = ms / 1000;
  if (sec < 60) return `${sec.toFixed(1)} s`;
  const m = Math.floor(sec / 60);
  const s = (sec % 60).toFixed(1);
  return `${m}m ${s}s`;
}

function renderInline(text) {
  if (!text) return null;
  // Minimal markdown: **bold**, *italic*, newlines
  const escaped = text
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;");
  const withMd = escaped
    .replace(/\*\*\*(.+?)\*\*\*/g, "<strong><em>$1</em></strong>")
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/\*([^*\n]+?)\*/g, "<em>$1</em>")
    .replace(/\n/g, "<br/>");
  return <span dangerouslySetInnerHTML={{ __html: withMd }} />;
}

export default function App() {
  const [conversations, setConversations] = useState([]);
  const [messages, setMessages] = useState([]);
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [progressElapsedMs, setProgressElapsedMs] = useState(0);
  const [progressStep, setProgressStep] = useState(0);
  const [conversationId, setConversationId] = useState(null);
  const [selectedIds, setSelectedIds] = useState(() => new Set());
  const [lightbox, setLightbox] = useState(null);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [voiceMode, setVoiceMode] = useState(false);
  const [voiceConfig, setVoiceConfig] = useState(null);
  const [voiceLang, setVoiceLang] = useState("en-IN");
  const [voiceSpeaker, setVoiceSpeaker] = useState("female");
  const [voiceState, setVoiceState] = useState("idle");
  const [voiceError, setVoiceError] = useState("");
  const [autoPlayVoice, setAutoPlayVoice] = useState(true);
  const messagesEndRef = useRef(null);
  const tickRef = useRef(null);
  const stepRef = useRef(null);
  const mediaRecorderRef = useRef(null);
  const mediaChunksRef = useRef([]);
  const mediaStreamRef = useRef(null);
  const voiceSessionRef = useRef(null);
  const playerRef = useRef(null);

  const refreshConversations = useCallback(async () => {
    try {
      const res = await fetch(`${API}/api/v1/chat/conversations`);
      const data = await res.json();
      setConversations(data.conversations || []);
    } catch (e) {
      console.error(e);
    }
  }, []);

  useEffect(() => {
    refreshConversations();
  }, [refreshConversations]);

  useEffect(() => {
    let cancelled = false;
    fetchVoiceConfig()
      .then((cfg) => {
        if (cancelled) return;
        setVoiceConfig(cfg);
        if (cfg?.default_language) setVoiceLang(cfg.default_language);
        if (cfg?.tts?.speaker) setVoiceSpeaker(cfg.tts.speaker);
      })
      .catch(() => {
        if (!cancelled) setVoiceConfig({ enabled: false });
      });
    playerRef.current = new AudioQueuePlayer();
    playerRef.current.onState = (s) => {
      if (s === "playing") setVoiceState("playing");
      if (s === "idle") {
        setVoiceState((prev) => (prev === "playing" ? "idle" : prev));
      }
    };
    return () => {
      cancelled = true;
      playerRef.current?.stop();
      stopMicTracks();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy, progressElapsedMs]);

  function stopMicTracks() {
    try {
      mediaStreamRef.current?.getTracks?.().forEach((t) => t.stop());
    } catch {
      /* ignore */
    }
    mediaStreamRef.current = null;
  }

  function newVoiceSession() {
    const id =
      typeof crypto !== "undefined" && crypto.randomUUID
        ? crypto.randomUUID()
        : `voice-${Date.now()}`;
    voiceSessionRef.current = id;
    return id;
  }

  async function interruptVoice() {
    const sid = voiceSessionRef.current;
    playerRef.current?.stop();
    if (mediaRecorderRef.current && mediaRecorderRef.current.state !== "inactive") {
      try {
        mediaRecorderRef.current.stop();
      } catch {
        /* ignore */
      }
    }
    stopMicTracks();
    await cancelVoiceSession(sid);
    setVoiceState("cancelled");
    setTimeout(() => setVoiceState("idle"), 600);
  }

  async function speakAnswer(text) {
    // Auto Mode (auto-play): speak every assistant reply when enabled.
    // Independent of Voice mode (which only auto-sends after mic STT).
    if (!autoPlayVoice || !voiceConfig?.enabled || !text) return;
    try {
      setVoiceError("");
      setVoiceState("generating_speech");
      const sid = voiceSessionRef.current || newVoiceSession();
      const tts = await synthesizeSpeech(text, {
        language: voiceLang,
        speaker: voiceSpeaker,
        sessionId: sid,
      });
      if (tts?.audio_base64) {
        playerRef.current?.enqueueBase64(
          tts.audio_base64,
          tts.content_type || "audio/wav"
        );
      } else {
        setVoiceState("idle");
      }
    } catch (err) {
      console.error(err);
      setVoiceError(err?.message || "TTS failed — text answer is still available.");
      setVoiceState("error");
    }
  }

  async function startRecording() {
    setVoiceError("");
    if (!voiceConfig?.enabled) {
      setVoiceError("Voice is disabled on the server.");
      return;
    }
    if (typeof MediaRecorder === "undefined" || !navigator.mediaDevices?.getUserMedia) {
      setVoiceError("This browser does not support microphone recording.");
      return;
    }
    try {
      setVoiceState("requesting_permission");
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      mediaStreamRef.current = stream;
      mediaChunksRef.current = [];
      const mime = pickRecorderMime();
      const recorder = mime
        ? new MediaRecorder(stream, { mimeType: mime })
        : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) mediaChunksRef.current.push(ev.data);
      };
      recorder.onstop = async () => {
        stopMicTracks();
        const blob = new Blob(mediaChunksRef.current, {
          type: recorder.mimeType || "audio/webm",
        });
        mediaChunksRef.current = [];
        if (!blob.size) {
          setVoiceError("No audio captured.");
          setVoiceState("error");
          return;
        }
        try {
          setVoiceState("transcribing");
          const sid = newVoiceSession();
          const stt = await transcribeBlob(blob, {
            language: voiceLang,
            sessionId: sid,
            filename: "recording.webm",
          });
          const transcript = (stt.transcript || "").trim();
          if (!transcript) {
            setVoiceError("Empty transcript — try again or type your question.");
            setVoiceState("error");
            return;
          }
          setInput(transcript);
          setVoiceState("idle");
          if (voiceMode) {
            // Auto-submit after brief paint so the transcript is visible
            setTimeout(() => {
              sendWithText(transcript);
            }, 50);
          }
        } catch (err) {
          console.error(err);
          setVoiceError(err?.message || "Transcription failed.");
          setVoiceState("error");
        }
      };
      recorder.start();
      setVoiceState("recording");
    } catch (err) {
      console.error(err);
      setVoiceError(
        err?.name === "NotAllowedError"
          ? "Microphone permission denied."
          : err?.message || "Could not access microphone."
      );
      setVoiceState("error");
      stopMicTracks();
    }
  }

  function stopRecording() {
    const rec = mediaRecorderRef.current;
    if (rec && rec.state !== "inactive") {
      setVoiceState("processing_audio");
      rec.stop();
    } else {
      stopMicTracks();
      setVoiceState("idle");
    }
  }

  function clearProgressTimers() {
    if (tickRef.current) {
      clearInterval(tickRef.current);
      tickRef.current = null;
    }
    if (stepRef.current) {
      clearInterval(stepRef.current);
      stepRef.current = null;
    }
  }

  function startProgressTimers() {
    clearProgressTimers();
    const started = performance.now();
    setProgressElapsedMs(0);
    setProgressStep(0);
    tickRef.current = setInterval(() => {
      setProgressElapsedMs(performance.now() - started);
    }, 200);
    stepRef.current = setInterval(() => {
      setProgressStep((s) => Math.min(s + 1, PROGRESS_STEPS.length - 1));
    }, 4500);
  }

  function newChat() {
    clearProgressTimers();
    interruptVoice();
    setMessages([]);
    setConversationId(null);
    setBusy(false);
    setProgressElapsedMs(0);
    setInput("");
    setSelectedIds(new Set());
    setVoiceError("");
  }

  async function openConversation(id) {
    if (!id || busy) return;
    try {
      const res = await fetch(`${API}/api/v1/chat/conversations/${id}`);
      if (!res.ok) return;
      const data = await res.json();
      setConversationId(data.conversation_id);
      const mapped = (data.messages || []).map((m) => {
        const evidence = m.evidence || {};
        return {
          role: m.role,
          content: m.content || "",
          sources: evidence.sources || [],
          images: evidence.images || [],
        };
      });
      setMessages(mapped);
    } catch (e) {
      console.error(e);
    }
  }

  function toggleSelect(id, e) {
    e?.stopPropagation?.();
    if (!id) return;
    setSelectedIds((prev) => {
      const next = new Set(prev);
      if (next.has(id)) next.delete(id);
      else next.add(id);
      return next;
    });
  }

  async function deleteConversations({ ids = [], deleteAll = false } = {}) {
    try {
      const res = await fetch(`${API}/api/v1/chat/conversations/delete`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          conversation_ids: ids,
          delete_all: !!deleteAll,
        }),
      });
      if (!res.ok) {
        const detail = await res.text().catch(() => "");
        throw new Error(`Delete failed (${res.status})${detail ? `: ${detail}` : ""}`);
      }
      const data = await res.json();
      const deleted = new Set(data.deleted || ids);
      // Optimistic local update so the sidebar clears even if refresh lags
      setConversations((prev) =>
        deleteAll
          ? []
          : prev.filter((c) => !deleted.has(c.conversation_id))
      );
      if (deleteAll || (conversationId && deleted.has(conversationId))) {
        newChat();
      }
      setSelectedIds(new Set());
      await refreshConversations();
    } catch (err) {
      console.error(err);
      window.alert(err?.message || "Could not delete chat(s).");
    }
  }

  async function deleteConversation(id, e) {
    e?.stopPropagation?.();
    if (!id) return;
    if (!window.confirm("Delete this chat?")) return;
    await deleteConversations({ ids: [id] });
  }

  async function deleteSelected(e) {
    e?.stopPropagation?.();
    const ids = Array.from(selectedIds);
    if (!ids.length) {
      window.alert("Select one or more chats first.");
      return;
    }
    if (!window.confirm(`Delete ${ids.length} selected chat${ids.length === 1 ? "" : "s"}?`)) {
      return;
    }
    await deleteConversations({ ids });
  }

  async function deleteAllChats(e) {
    e?.stopPropagation?.();
    if (!conversations.length) return;
    if (!window.confirm("Delete ALL chat history? This cannot be undone.")) return;
    await deleteConversations({ deleteAll: true });
  }

  async function send() {
    await sendWithText(input);
  }

  async function sendWithText(raw) {
    const q = (raw || "").trim();
    if (!q || busy) return;
    playerRef.current?.stop();
    setInput("");
    setMessages((m) => [...m, { role: "user", content: q }]);
    setBusy(true);
    setVoiceState(voiceMode ? "sending_chat" : "idle");
    startProgressTimers();
    const t0 = performance.now();
    try {
      const history = messages
        .filter((m) => m.role === "user" || m.role === "assistant")
        .map((m) => ({ role: m.role, content: m.content }));
      const res = await fetch(`${API}/api/v1/chat/query`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query: q,
          conversation_id: conversationId,
          history,
          top_k: 10,
        }),
      });
      const data = await res.json();
      const elapsedMs = performance.now() - t0;
      if (data.conversation_id) setConversationId(data.conversation_id);
      const assistantMsg = {
        role: "assistant",
        content: data.answer || "",
        sources: data.sources || [],
        images: data.images || [],
        warnings: data.warnings || [],
        elapsedMs,
      };
      setMessages((m) => [...m, assistantMsg]);
      await refreshConversations();
      if (autoPlayVoice && voiceConfig?.enabled && assistantMsg.content) {
        setVoiceState("generating_response");
        await speakAnswer(assistantMsg.content);
      }
    } catch (err) {
      const elapsedMs = performance.now() - t0;
      setMessages((m) => [
        ...m,
        { role: "assistant", content: `Error: ${err.message}`, elapsedMs },
      ]);
      setVoiceError(err?.message || "Chat failed");
    } finally {
      clearProgressTimers();
      setBusy(false);
      setProgressElapsedMs(0);
      setProgressStep(0);
      if (!playerRef.current?.playing) {
        setVoiceState((s) =>
          s === "playing" || s === "generating_speech" ? s : "idle"
        );
      }
    }
  }

  return (
    <div className={`app ${sidebarOpen ? "" : "sidebar-collapsed"}`}>
      <aside className="sidebar">
        <div className="side-top">
          <div className="brand">OKF Chat</div>
          <button className="icon-btn" onClick={() => setSidebarOpen(false)} title="Collapse">
            ‹
          </button>
        </div>
        <button className="new-chat" onClick={newChat}>
          + New chat
        </button>
        <div className="hist-label">Chat history</div>
        {conversations.length > 0 && (
          <div className="hist-toolbar">
            <button
              type="button"
              className="hist-tool"
              onClick={deleteSelected}
              disabled={selectedIds.size === 0}
              title="Delete selected chats"
            >
              Delete selected{selectedIds.size ? ` (${selectedIds.size})` : ""}
            </button>
            <button
              type="button"
              className="hist-tool danger"
              onClick={deleteAllChats}
              title="Delete all chats"
            >
              Delete all
            </button>
          </div>
        )}
        <div className="hist-list">
          {conversations.length === 0 && (
            <div className="hist-empty">No chats yet</div>
          )}
          {conversations.map((c) => (
            <div
              key={c.conversation_id}
              className={`hist-item ${
                c.conversation_id === conversationId ? "active" : ""
              }`}
              onClick={() => openConversation(c.conversation_id)}
            >
              <input
                type="checkbox"
                className="hist-check"
                checked={selectedIds.has(c.conversation_id)}
                onChange={(e) => toggleSelect(c.conversation_id, e)}
                onClick={(e) => e.stopPropagation()}
                title="Select chat"
                aria-label={`Select ${c.title || "chat"}`}
              />
              <span className="hist-title">{c.title || "Untitled"}</span>
              <button
                className="hist-del"
                title="Delete"
                onClick={(e) => deleteConversation(c.conversation_id, e)}
              >
                ×
              </button>
            </div>
          ))}
        </div>
        <div className="side-foot">
          <a href="/admin" target="_blank" rel="noopener">
            Admin
          </a>
        </div>
      </aside>

      {!sidebarOpen && (
        <button className="reopen" onClick={() => setSidebarOpen(true)} title="History">
          ☰
        </button>
      )}

      <main className="main">
        <div className="messages">
          {messages.length === 0 && !busy && (
            <div className="hero">
              <h1>How can I help?</h1>
              <p>Ask about procedures, steps, and figures in your approved documents.</p>
            </div>
          )}
          {messages.map((m, idx) => (
            <React.Fragment key={idx}>
              <div className={`row ${m.role}`}>
                <div className={`bubble ${m.role === "user" ? "user" : "ai"}`}>
                  {renderInline(m.content)}
                  {m.role === "assistant" && m.elapsedMs != null && (
                    <div className="meta-time">
                      {formatDuration(m.elapsedMs)}
                    </div>
                  )}
                  {m.warnings?.length > 0 && (
                    <div className="warn">Warnings: {m.warnings.join(", ")}</div>
                  )}
                </div>
              </div>
              {m.role === "assistant" &&
                (m.sources?.length > 0 || m.images?.length > 0) && (
                  <div className="row assistant">
                    <div className="bubble evidence">
                      <strong>Sources</strong>
                      {(m.sources || []).map((s, i) => (
                        <div key={i}>
                          {s.source} {s.source_loc}
                          {s.page != null ? ` (page ${s.page})` : ""}
                        </div>
                      ))}
                      {(m.images || []).length > 0 && (
                        <div className="thumbs" style={{ marginTop: 8 }}>
                          {(m.images || []).map((img, i) => (
                            <img
                              key={i}
                              src={imageUrl(img.image_path)}
                              alt={img.caption || "figure"}
                              onClick={() => setLightbox(imageUrl(img.image_path))}
                            />
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                )}
            </React.Fragment>
          ))}

          {busy && (
            <div className="row assistant">
              <div className="bubble progress" aria-live="polite" aria-busy="true">
                <div className="progress-row">
                  <span className="spinner" aria-hidden="true" />
                  <div>
                    <div className="progress-title">Generating response…</div>
                    <div className="progress-step">{PROGRESS_STEPS[progressStep]}</div>
                    <div className="progress-timer">
                      Elapsed: {formatDuration(progressElapsedMs)}
                    </div>
                  </div>
                </div>
              </div>
            </div>
          )}
          <div ref={messagesEndRef} />
        </div>

        <div className="composer-wrap">
          {voiceConfig?.enabled && (
            <div className="voice-bar">
              <label className="voice-toggle" title="Use microphone and spoken answers">
                <input
                  type="checkbox"
                  checked={voiceMode}
                  onChange={(e) => {
                    setVoiceMode(e.target.checked);
                    if (!e.target.checked) interruptVoice();
                  }}
                />
                Voice mode
              </label>
              <select
                className="voice-select"
                value={voiceLang}
                onChange={(e) => setVoiceLang(e.target.value)}
                disabled={busy || voiceState === "recording"}
                title="Language"
              >
                {(voiceConfig.languages || [])
                  .filter((l) => l.enabled)
                  .map((l) => (
                    <option key={l.code} value={l.code}>
                      {l.display_name || l.code}
                    </option>
                  ))}
              </select>
              <select
                className="voice-select"
                value={voiceSpeaker}
                onChange={(e) => setVoiceSpeaker(e.target.value)}
                disabled={busy || voiceState === "recording"}
                title="Voice"
              >
                {(voiceConfig.tts?.voices || ["female", "male"]).map((v) => (
                  <option key={v} value={v}>
                    {v}
                  </option>
                ))}
              </select>
              <label
                className="voice-toggle"
                title="Automatically speak each assistant response"
              >
                <input
                  type="checkbox"
                  checked={autoPlayVoice}
                  onChange={(e) => {
                    setAutoPlayVoice(e.target.checked);
                    if (!e.target.checked) playerRef.current?.stop();
                  }}
                />
                Auto Mode
              </label>
              <span className={`voice-status voice-${voiceState}`} aria-live="polite">
                {voiceState === "idle" ? "" : voiceState.replace(/_/g, " ")}
              </span>
            </div>
          )}
          <div className="composer">
            <button
              type="button"
              className={`mic-btn ${voiceState === "recording" ? "recording" : ""}`}
              title={
                voiceState === "recording"
                  ? "Stop recording"
                  : "Speak your question"
              }
              disabled={
                busy ||
                !voiceConfig?.enabled ||
                ["transcribing", "processing_audio", "requesting_permission"].includes(
                  voiceState
                )
              }
              onClick={() => {
                if (voiceState === "recording") stopRecording();
                else startRecording();
              }}
            >
              {voiceState === "recording" ? "■" : "🎙️"}
            </button>
            <textarea
              value={input}
              placeholder={
                busy
                  ? "Waiting for response…"
                  : voiceState === "recording"
                    ? "Listening…"
                    : "Message OKF… (or use the mic)"
              }
              disabled={busy || voiceState === "recording"}
              rows={1}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === "Enter" && !e.shiftKey) {
                  e.preventDefault();
                  send();
                }
              }}
            />
            {(voiceState === "playing" ||
              voiceState === "generating_speech" ||
              voiceState === "recording") && (
              <button
                type="button"
                className="voice-stop"
                title="Stop / interrupt"
                onClick={interruptVoice}
              >
                Stop
              </button>
            )}
            <button onClick={send} disabled={busy || !input.trim()}>
              {busy ? "…" : "Send"}
            </button>
          </div>
          {voiceError && <div className="voice-error">{voiceError}</div>}
          <div className="composer-hint">
            Enter to send · Shift+Enter for newline
            {voiceConfig?.enabled
              ? " · Mic → transcript (auto-sends in Voice mode) · Auto Mode speaks each reply"
              : ""}
          </div>
        </div>
      </main>

      {lightbox && (
        <div className="lightbox" onClick={() => setLightbox(null)}>
          <img src={lightbox} alt="preview" />
        </div>
      )}
    </div>
  );
}
