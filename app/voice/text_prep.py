"""Prepare assistant text for TTS (strip markdown / citations / code)."""

from __future__ import annotations

import re

_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```", re.M)
_INLINE_CODE_RE = re.compile(r"`([^`]+)`")
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_BOLD_ITALIC_RE = re.compile(r"(\*\*\*|___|\*\*|__|\*|_)(.+?)\1")
_HEADING_RE = re.compile(r"(?m)^\s{0,3}#{1,6}\s+")
_BULLET_RE = re.compile(r"(?m)^\s*[-*•]\s+")
_NUMBERED_RE = re.compile(r"(?m)^\s*\d+[.)]\s+")
_CITATION_LINE_RE = re.compile(
    r"(?im)^\s*(sources?|citations?|references?)\s*:?\s*$"
)
_URL_RE = re.compile(r"https?://\S+")
_MULTI_SPACE_RE = re.compile(r"[ \t]{2,}")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def prepare_for_speech(text: str, *, max_chars: int = 5000) -> str:
    """
    Normalize assistant markdown into speakable plain text.

    Chat UI display is unchanged; this only affects TTS input.
    """
    s = text or ""
    if not s.strip():
        return ""

    s = _CODE_FENCE_RE.sub(" ", s)
    s = _MD_IMAGE_RE.sub(r"\1", s)
    s = _MD_LINK_RE.sub(r"\1", s)
    s = _INLINE_CODE_RE.sub(r"\1", s)
    s = _HTML_TAG_RE.sub(" ", s)
    s = _BOLD_ITALIC_RE.sub(r"\2", s)
    s = _HEADING_RE.sub("", s)
    s = _BULLET_RE.sub("", s)
    s = _NUMBERED_RE.sub("", s)
    s = _URL_RE.sub(" ", s)

    # Drop trailing Sources / citation blocks often appended under answers
    lines = []
    for line in s.splitlines():
        if _CITATION_LINE_RE.match(line.strip()):
            break
        # Skip bare citation-looking tails like "doc.pdf p.12"
        if re.match(r"(?i)^[\w.\-]+\.(pdf|docx?)\b.*\bp(age)?\.?\s*\d+", line.strip()):
            continue
        lines.append(line)
    s = "\n".join(lines)

    s = s.replace("|", " ")
    s = _MULTI_SPACE_RE.sub(" ", s)
    s = _MULTI_NL_RE.sub("\n\n", s)
    s = s.strip()
    if max_chars > 0 and len(s) > max_chars:
        s = s[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return s


_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'])")


def chunk_for_tts(text: str, *, max_chunk_chars: int = 280) -> list[str]:
    """Split speakable text on sentence boundaries without mid-word cuts."""
    cleaned = prepare_for_speech(text)
    if not cleaned:
        return []
    sentences = _SENTENCE_SPLIT_RE.split(cleaned)
    chunks: list[str] = []
    buf = ""
    for sent in sentences:
        piece = sent.strip()
        if not piece:
            continue
        if not buf:
            buf = piece
        elif len(buf) + 1 + len(piece) <= max_chunk_chars:
            buf = f"{buf} {piece}"
        else:
            chunks.append(buf)
            buf = piece
        while len(buf) > max_chunk_chars:
            cut = buf.rfind(" ", 0, max_chunk_chars)
            if cut < 40:
                cut = max_chunk_chars
            chunks.append(buf[:cut].strip())
            buf = buf[cut:].strip()
    if buf:
        chunks.append(buf)
    return chunks
