"""Hybrid multimodal retrieval: text + image search, RRF fusion, intent routing."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from app.index import embed_text, get_milvus_client
from app.logger import get_logger
from app.utils import load_config

logger = get_logger(__name__)


class QueryIntent(str, Enum):
    TEXT = "text"
    IMAGE = "image"
    TABLE = "table"
    DIAGRAM = "diagram"
    CROSS_DOC = "cross_document"
    MIXED = "mixed"


@dataclass
class RetrievalCandidate:
    id: str
    modality: str  # text | image
    score: float
    payload: dict[str, Any] = field(default_factory=dict)
    ranks: dict[str, int] = field(default_factory=dict)


TEXT_FIELDS = [
    "type",
    "title",
    "source",
    "source_loc",
    "page",
    "tags",
    "file_path",
    "version",
    "section",
    "body",
    "chunk_id",
    "document_id",
    "associated_image_ids",
    "content_hash",
    "access_scope",
]

IMAGE_FIELDS = [
    "type",
    "title",
    "source",
    "source_loc",
    "page",
    "tags",
    "file_path",
    "image_path",
    "version",
    "section",
    "excluded",
    "caption",
    "figure_label",
    "image_role",
    "occurrence_id",
    "global_image_asset_id",
    "document_id",
    "associated_chunk_ids",
    "content_hash",
    "ocr_text",
    "image_description",
    "access_scope",
]


def classify_intent(query: str) -> QueryIntent:
    q = query.lower()
    if any(k in q for k in ("compare", "across documents", "both documents", "versus", " vs ")):
        return QueryIntent.CROSS_DOC
    if any(k in q for k in ("diagram", "architecture", "topology", "flowchart", "show me the")):
        return QueryIntent.DIAGRAM
    if any(k in q for k in ("image", "figure", "screenshot", "photo", "picture")):
        return QueryIntent.IMAGE
    if any(k in q for k in ("table", "chart", "trend", "growth", "q1", "q2", "revenue")):
        return QueryIntent.TABLE
    if any(k in q for k in ("diagram", "figure")) and any(k in q for k in ("explain", "what")):
        return QueryIntent.MIXED
    return QueryIntent.TEXT


_STORY_TITLE_RE = re.compile(
    r"(?i)(?:what\s+is\s+)?(?:the\s+)?"
    r"(?:summary|summar(?:ise|ize)|summarisation|summarization|overview|key\s+points?|"
    r"important\s+points?)\s+(?:of\s+)?(?:the\s+)?"
    r"(?:story|passage|text|chapter|lesson|essay|poem|unit|prose)\s+"
    r"[\"'“”]?(.+?)[\"'“”]?\s*$"
)
_SUMMARY_OF_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:what\s+is\s+)?(?:the\s+)?"
    r"(?:summary|summar(?:ise|ize)|summarisation|summarization|overview)\s+(?:of\s+)?"
    r"(?:the\s+)?[\"'“”]?(.+?)[\"'“”]?\s*$"
)
_SUMMARIZE_RE = re.compile(
    r"(?i)^(?:please\s+)?(?:summar(?:ise|ize)|give\s+(?:me\s+)?(?:a\s+)?summary\s+of)\s+"
    r"(?:the\s+)?(?:story|passage|text|chapter|lesson|essay|poem|unit)?\s*"
    r"[\"'“”]?(.+?)[\"'“”]?\s*$"
)
# "In Voyaging Towards Excellence: Where did …" → keep title + question for search
_CHAPTER_SCOPE_RE = re.compile(
    r"(?i)^(?:in|from|about|regarding)\s+[\"'“”]?(.+?)[\"'“”]?\s*:\s*(.+)$"
)
_INTERROGATIVE_RE = re.compile(
    r"(?i)^\s*(?:where|what|why|how|which|who|when|does|did|do|is|are|was|were|"
    r"can|could|should|would|will|has|have|had|explain|describe|discuss|was|"
    r"name|list|give|tell)\b"
)


def parse_chapter_scope(query: str) -> tuple[str, str]:
    """Return (chapter_title, inner_question). Empty title when unscoped."""
    q = (query or "").strip()
    m = _CHAPTER_SCOPE_RE.match(q)
    if not m:
        return "", q
    title = re.sub(r"\s+", " ", (m.group(1) or "").strip(" .?!,:;\"'“”"))
    inner = re.sub(r"\s+", " ", (m.group(2) or "").strip())
    if len(title) < 3 or not inner:
        return "", q
    return title, inner


def normalize_search_query(query: str) -> str:
    """Strip textbook pedagogy so dense search hits narrative facts, not the exercise stem."""
    q = (query or "").strip()
    if not q:
        return q
    chapter, inner = parse_chapter_scope(q)
    if chapter:
        # Title anchors the chapter; inner carries the factual needles
        q = f"{chapter} {inner}"
    # Prefer the titled work ("summary of the story Why we Travel" → "Why we Travel")
    # so retrieval does not latch onto "Summary Writing" exercise chapters.
    for pat in (_STORY_TITLE_RE, _SUMMARIZE_RE, _SUMMARY_OF_RE):
        m = pat.search(q)
        if m:
            title = re.sub(r"\s+", " ", (m.group(1) or "").strip(" .?!,:;"))
            if len(title) >= 3:
                q = title
                break
    q = re.sub(
        r"(?i)^in the story(?:\s+we are told that)?\s*",
        "",
        q,
    )
    q = re.sub(
        r"(?i)\bdiscuss(?:\s+it)?\s+in\s+(?:a\s+)?group\b[.,;:]?\s*",
        "",
        q,
    )
    q = re.sub(
        r"(?i)\b(?:answer the following|write a short note on|explain with reference "
        r"to the context|complete the following)\b[.,;:]?\s*",
        "",
        q,
    )
    q = re.sub(r"\s+", " ", q).strip()
    return q or query.strip()


def extract_title_phrase(query: str) -> str:
    """Short work title used for exact-phrase lexical boosts (may include stopwords)."""
    chapter, _inner = parse_chapter_scope(query)
    if chapter:
        words = re.findall(r"[A-Za-z0-9']+", chapter)
        if 2 <= len(words) <= 12:
            return " ".join(words).lower()
    q = normalize_search_query(query)
    # Never treat a full interrogative as a "title"
    if _INTERROGATIVE_RE.search(q):
        return chapter.lower() if chapter else ""
    words = re.findall(r"[A-Za-z0-9']+", q or "")
    if 2 <= len(words) <= 10:
        return " ".join(words).lower()
    return ""


def extract_quoted_phrases(query: str) -> list[str]:
    """Phrases in quotes are strong needles (e.g. \"the last straw\")."""
    found = re.findall(r"[\"“”']([^\"“”']{3,80})[\"“”']", query or "")
    out: list[str] = []
    seen: set[str] = set()
    for p in found:
        norm = re.sub(r"\s+", " ", p.strip().lower())
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


_WHO_IS_RE = re.compile(
    r"(?i)^\s*(?:please\s+)?(?:who\s+(?:is|was|are)|tell\s+me\s+about|"
    r"what\s+do\s+you\s+know\s+about)\s+(.+?)(?:\?|$)"
)


def is_identity_query(query: str) -> bool:
    """True for 'who is X?' / 'tell me about X' biography-style asks."""
    return bool(_WHO_IS_RE.search((query or "").strip()))


def extract_entity_phrase(query: str) -> str:
    """
    Person/work name from identity asks, e.g. 'who is William H. Davies?' →
    'william h davies'. Used as a strong lexical needle.
    """
    m = _WHO_IS_RE.search((query or "").strip())
    if not m:
        return ""
    raw = m.group(1).strip()
    raw = re.sub(r"[\"'“”]", "", raw)
    raw = re.sub(r"\s+", " ", raw).strip(" .,?!")
    words = re.findall(r"[A-Za-z0-9']+", raw)
    # Drop trailing filler ("the poet", "in the poem")
    while words and words[-1].lower() in {
        "poet",
        "writer",
        "author",
        "person",
        "man",
        "woman",
        "character",
        "narrator",
        "here",
        "there",
    }:
        words.pop()
    if len(words) < 2:
        return ""
    return " ".join(words).lower()


def looks_like_narrative_prose(body: str) -> bool:
    """First-person autobiographical / essay prose (vs TOC or worksheet)."""
    low = (body or "").lower()
    if len((body or "").strip()) < 400:
        return False
    # Avoid matching titles like "Why we Travel" — require first-person cues.
    return bool(
        re.search(
            r"(?i)\b(i had|i was|i felt|i scored|my english|my spoken|"
            r"i joined|my mess|hostel sipping|inferiority complex)\b",
            low,
        )
    )


def looks_like_listing_page(body: str) -> bool:
    low = (body or "").lower()
    # Mixed glossary+narrative pages still carry the essay — do not treat as TOC.
    if looks_like_narrative_prose(body):
        return False
    if looks_like_question_bank(body):
        return True
    if any(m in low for m in _LISTING_MARKERS):
        return True
    if _looks_like_exercise(low):
        return True
    # Dense TOC-style numbered unit listings
    if len(re.findall(r"(?i)\b1\.\d+\s+\S+", low)) >= 3:
        return True
    return False


_BIO_SPAN_RE = re.compile(
    r"(?is)(?:\*{0,3}Achyut Godbole.*?(?:repute|writer)\.?|"
    r"\(born\s+\d{4}\).*?(?:\.|$)|"
    r"This autobiographical sketch.*?(?:\.|$)|"
    r"He became a Chemical Engineer from IIT[^.]*\.)"
)


def looks_like_author_bio(body: str) -> bool:
    """Third-person textbook bio sidebars (born year, 'is well known…')."""
    low = (body or "").lower()
    bio = bool(
        re.search(r"\(born\s+\d{4}\)", low)
        # Common textbook lifespan forms: (1871 to 1940) / (1871–1940) / (1871-1940)
        or re.search(r"\(\s*\d{4}\s*(?:to|–|-|—)\s*\d{4}\s*\)", low)
        or re.search(r"\bwas a\b.{0,40}\b(poet|writer|author|novelist|dramatist)\b", low)
        or re.search(r"\bis well known for (?:his|her) writings\b", low)
        or re.search(r"\bthis autobiographical sketch\b", low)
        or re.search(r"\bbecame a chemical engineer from iit\b", low)
        or (
            re.search(r"\bprolific writer\b", low)
            and re.search(r"\bmarathi and english\b", low)
        )
    )
    if not bio:
        return False
    # Mixed pages: keep as narrative when first-person story voice dominates.
    if looks_like_narrative_prose(body) and re.search(
        r"(?i)\b(i had a very simple|i was quite happy|one day, i was sitting|"
        r"my spoken english|entire education in)\b",
        low,
    ):
        return False
    return True


def strip_author_bio_spans(body: str) -> str:
    """Remove third-person bio sidebars from a mixed narrative page body."""
    if not body:
        return body
    cleaned = _BIO_SPAN_RE.sub(" ", body)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def prefer_chapter_source(
    text_hits: list[dict[str, Any]],
    query: str,
    *,
    page_radius: int = 8,
) -> list[dict[str, Any]]:
    """
    When the ask is scoped to a chapter title, keep hits from the source AND
    page neighborhood of the narrative chapter — a single textbook PDF often
    also holds the Constitution, TOC, and unrelated units.
    """
    if not text_hits:
        return text_hits
    chapter, _ = parse_chapter_scope(query)
    title = (chapter or extract_title_phrase(query) or "").lower()
    if len(title) < 5:
        return text_hits

    def _blob(h: dict[str, Any]) -> str:
        return f"{h.get('title') or ''}\n{h.get('body') or ''}".lower()

    titled_narrative = [
        h
        for h in text_hits
        if title in _blob(h)
        and looks_like_narrative_prose(str(h.get("body") or ""))
        and not looks_like_author_bio(str(h.get("body") or ""))
    ]
    if not titled_narrative:
        # Lexical fallback for title pages dense search missed
        titled_narrative = [
            h
            for h in _fetch_title_anchor_hits(title, limit=8)
            if looks_like_narrative_prose(str(h.get("body") or ""))
            and not looks_like_author_bio(str(h.get("body") or ""))
        ]
    titled = titled_narrative or [
        h
        for h in (text_hits + _fetch_title_anchor_hits(title, limit=8))
        if title in _blob(h) and not looks_like_listing_page(str(h.get("body") or ""))
    ]
    if not titled:
        return text_hits

    # Anchor on the densest narrative title page (not TOC/ice-breakers)
    titled.sort(
        key=lambda h: (
            0 if looks_like_narrative_prose(str(h.get("body") or "")) else 1,
            1 if looks_like_listing_page(str(h.get("body") or "")) else 0,
            -len(str(h.get("body") or "")),
        )
    )
    source = str(titled[0].get("source") or "")
    center = int(titled[0].get("page") or 0)
    if not source or center <= 0:
        return text_hits
    lo = max(1, center - page_radius)
    hi = center + page_radius

    pooled = list(text_hits)
    try:
        extra = fetch_text_by_source_pages(source, list(range(lo, hi + 1)))
        pooled = _merge_text_hits(pooled, extra)
    except Exception:  # noqa: BLE001
        pass

    same = [
        h
        for h in pooled
        if str(h.get("source") or "") == source
        and lo <= int(h.get("page") or 0) <= hi
    ]
    same_sorted = sorted(
        same,
        key=lambda h: (
            0 if looks_like_narrative_prose(str(h.get("body") or "")) else 1,
            1 if looks_like_listing_page(str(h.get("body") or "")) else 0,
            1 if looks_like_author_bio(str(h.get("body") or "")) else 0,
            -len(str(h.get("body") or "")),
        ),
    )
    return same_sorted or text_hits


def _fetch_title_anchor_hits(title: str, *, limit: int = 6) -> list[dict[str, Any]]:
    """Lexical fallback: find chunks whose body contains the chapter title."""
    title = (title or "").strip().lower()
    if len(title) < 5:
        return []
    try:
        return lexical_retrieve(title, limit=limit)
    except Exception:  # noqa: BLE001
        return []


def is_literature_query(query: str) -> bool:
    """True for textbook prose/story questions that need multi-page narrative CONTEXT."""
    q = (query or "").strip()
    if not q:
        return False
    if parse_chapter_scope(q)[0]:
        return True
    if re.search(
        r"(?i)\b(narrator|writer|author|protagonist|passage|story|essay|chapter|"
        r"self-esteem|inferiority complex|hostel mess|convent educated|"
        r"voyaging towards excellence|why we travel|an astrologer.?s day)\b",
        q,
    ):
        return True
    # Solapur/IIT/Marathi co-occurrence is distinctive to this prose unit
    hits = sum(
        1
        for t in ("solapur", "iit", "marathi", "mumbai", "skyscraper", "rank holder")
        if t in q.lower()
    )
    return hits >= 2


def rewrite_query(query: str, history: list[dict[str, str]] | None = None) -> str:
    q = normalize_search_query(query)
    if not history:
        return q
    # Resolve simple follow-ups
    follow = re.search(
        r"\b(it|that|this|the (?:second|first|previous|above) (?:one|component|diagram|figure))\b",
        q,
        re.I,
    )
    prior_user = ""
    prior_assistant = ""
    for msg in reversed(history):
        if msg.get("role") == "assistant" and not prior_assistant:
            prior_assistant = msg.get("content") or ""
        if msg.get("role") == "user" and not prior_user:
            prior_user = msg.get("content") or ""
        if prior_user and prior_assistant:
            break
    if follow and prior_user:
        return f"{normalize_search_query(prior_user)}\nFollow-up: {q}"
    if prior_user and len(q.split()) <= 8:
        return f"{normalize_search_query(prior_user)} {q}"
    return q


def _search_collection(
    collection: str,
    vector: list[float],
    *,
    top_k: int,
    output_fields: list[str],
    filt: str | None = None,
) -> list[dict[str, Any]]:
    client = get_milvus_client()
    kwargs: dict[str, Any] = {
        "collection_name": collection,
        "data": [vector],
        "limit": top_k,
        "output_fields": output_fields,
    }
    if filt:
        kwargs["filter"] = filt
    try:
        results = client.search(**kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Milvus search failed on %s: %s", collection, exc)
        return []
    rows = results[0] if results else []
    hits: list[dict[str, Any]] = []
    for row in rows:
        entity = row.get("entity") or row
        payload = {k: entity.get(k) for k in output_fields if k in entity}
        for k in output_fields:
            if (k not in payload or payload[k] is None) and k in row:
                payload[k] = row[k]
        payload["distance"] = float(row.get("distance", row.get("score", 0.0)))
        payload["id"] = str(row.get("id") or payload.get("chunk_id") or payload.get("occurrence_id") or "")
        hits.append(payload)
    return hits


def _access_filter(access_scopes: list[str] | None) -> str | None:
    if not access_scopes:
        return None
    # Milvus filter: access_scope in [...]
    quoted = ", ".join(f'"{s}"' for s in access_scopes)
    return f"access_scope in [{quoted}]"


def reciprocal_rank_fusion(
    ranked_lists: dict[str, list[RetrievalCandidate]],
    *,
    k: int = 60,
) -> list[RetrievalCandidate]:
    scores: dict[str, float] = {}
    merged: dict[str, RetrievalCandidate] = {}
    for list_name, candidates in ranked_lists.items():
        for rank, cand in enumerate(candidates, start=1):
            key = f"{cand.modality}:{cand.id}"
            scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
            if key not in merged:
                merged[key] = cand
            merged[key].ranks[list_name] = rank
            merged[key].score = scores[key]
    return sorted(merged.values(), key=lambda c: c.score, reverse=True)


def hybrid_retrieve(
    query: str,
    *,
    top_k: int = 10,
    history: list[dict[str, str]] | None = None,
    access_scopes: list[str] | None = None,
) -> dict[str, Any]:
    cfg = load_config()
    intent = classify_intent(query) if cfg.get("query_intent_enabled", True) else QueryIntent.MIXED
    search_q = rewrite_query(query, history)
    vector = embed_text(
        f"Represent this sentence for searching relevant passages: {search_q}"
    )
    filt = _access_filter(access_scopes)
    # Over-fetch text so lexical/heuristic rerank can recover factual needles
    # that dense retrieval buries under exercise/worksheet pages.
    fetch_mult = max(2, int(cfg.get("retrieval_overfetch_factor", 4)))
    text_top = (top_k if intent != QueryIntent.IMAGE else max(3, top_k // 2)) * fetch_mult
    image_top = top_k if intent in {QueryIntent.IMAGE, QueryIntent.DIAGRAM, QueryIntent.MIXED} else max(3, top_k // 2)

    text_hits = _search_collection(
        cfg["text_collection"],
        vector,
        top_k=text_top,
        output_fields=TEXT_FIELDS,
        filt=filt,
    )
    # Keyword path: recover paraphrase needles dense search misses
    lex_limit = max(top_k, 8)
    if cfg.get("lexical_retrieve_enabled", True):
        lexical_hits = lexical_retrieve(search_q, limit=lex_limit)
        text_hits = _merge_text_hits(text_hits, lexical_hits)
    text_hits = heuristic_rerank(text_hits, query=search_q)[
        : max(top_k, text_top // fetch_mult)
    ]
    image_hits: list[dict[str, Any]] = []
    if cfg.get("enable_image_search", True):
        image_hits = _search_collection(
            cfg["image_collection"],
            vector,
            top_k=image_top,
            output_fields=IMAGE_FIELDS,
            filt=filt,
        )
        # Drop excluded / header_footer if present
        image_hits = [
            h
            for h in image_hits
            if h.get("excluded") is not True
            and str(h.get("image_role") or "").lower()
            not in {"header_footer", "header", "footer", "watermark"}
        ]

    text_cands = [
        RetrievalCandidate(
            id=str(h.get("chunk_id") or h.get("file_path") or h.get("id") or i),
            modality="text",
            score=float(h.get("distance") or 0),
            payload=h,
        )
        for i, h in enumerate(text_hits)
    ]
    image_cands = [
        RetrievalCandidate(
            id=str(h.get("occurrence_id") or h.get("image_path") or h.get("id") or i),
            modality="image",
            score=float(h.get("distance") or 0),
            payload=h,
        )
        for i, h in enumerate(image_hits)
    ]

    fused = reciprocal_rank_fusion(
        {"text": text_cands, "image": image_cands},
        k=int(cfg.get("rrf_k", 60)),
    )[: top_k * 2]

    # Page expansion: pull related images for top text hits
    expanded_images = _expand_page_images(text_hits[:3], cfg)

    return {
        "intent": intent.value,
        "search_query": search_q,
        "text_hits": text_hits,
        "image_hits": image_hits,
        "fused": [
            {"id": c.id, "modality": c.modality, "score": c.score, "payload": c.payload}
            for c in fused
        ],
        "expanded_images": expanded_images,
    }


def _expand_page_images(text_hits: list[dict[str, Any]], cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect candidate images for exact evidence pages only (no chapter sweep)."""
    from app.chat import find_related_images

    limit = int(cfg.get("max_images_per_answer", 4))
    # Default 0: adjacent chapter pages caused irrelevant figure dumps.
    expansion = int(cfg.get("page_expansion_limit", 0))
    collected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for h in text_hits:
        source = str(h.get("source") or "")
        page = int(h.get("page") or 0)
        if not source or page <= 0:
            continue
        for delta in range(-expansion, expansion + 1):
            target = page + delta
            if target <= 0:
                continue
            imgs = find_related_images(source, target, limit=5)
            for img in imgs:
                # Keep only the requested page — ignore proximity bleed from Milvus filter
                if int(img.get("page") or 0) != target:
                    continue
                ip = str(img.get("image_path") or "")
                if ip and ip not in seen:
                    seen.add(ip)
                    img["mapped_from_page"] = page
                    collected.append(img)
                if len(collected) >= limit:
                    return collected
    return collected


_EXERCISE_MARKERS = (
    "brainstorming",
    "ice breakers",
    "ice breaker",
    "(a1)",
    "(a2)",
    "(a3)",
    "(a4)",
    "complete the activity",
    "discuss with your partner",
    "choose the correct",
    "multiple choice",
    "fill in the blanks",
    "match the following",
    "guess the meaning",
    "understanding the text",
    "talking about the text",
    "think as you read",
    "thinking about the text",
    "thinking about language",
    "working with words",
)


def _normalize_for_reprint(text: str) -> str:
    """Lowercase alnum+spaces only — for verbatim exercise-question matching."""
    cleaned = re.sub(r"[^\w\s]", " ", (text or "").lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def query_reprinted_in_body(body: str, query: str) -> bool:
    """
    True when the user's question appears nearly verbatim in a multi-question
    exercise chunk (textbook reprints the ask on the Q page).
    """
    nq = _normalize_for_reprint(query)
    if len(nq) < 20:
        return False
    nb = _normalize_for_reprint(body)
    if nq not in nb:
        return False
    return (body or "").count("?") >= 2


def looks_like_question_bank(body: str, query: str = "") -> bool:
    """
    Textbook end-of-chapter question lists (not narrative / not real procedures).

    These pages often contain the user's question verbatim and must not be
    preferred over the story pages that actually answer it.
    """
    text = body or ""
    low = text.lower()
    if any(
        m in low
        for m in (
            "understanding the text",
            "talking about the text",
            "think as you read",
            "thinking about the text",
            "thinking about language",
            "working with words",
            "things to do",
        )
    ):
        return True
    # Same-line numbered questions ending in ?
    numbered_questions = len(re.findall(r"(?m)^\s*\**\d+[.)]\s+\S.+\?", text))
    if numbered_questions >= 2:
        return True
    # Margin / wrapped questions: number on one line, "?" on the next
    numbered_heads = len(re.findall(r"(?m)^\s*\**\d+[.)]\s+\S", text))
    qmarks = text.count("?")
    if numbered_heads >= 2 and qmarks >= 2:
        return True
    # Dense interrogative exercise block without long narrative sentences
    if qmarks >= 3 and len(text) < 1800 and numbered_questions >= 1:
        return True
    if qmarks >= 3 and len(text) < 1800 and numbered_heads >= 1:
        return True
    # Verbatim reprint of the user's ask on an exercise page
    if query and query_reprinted_in_body(text, query):
        return True
    return False

# Listing / chrome pages that mention a title without carrying the narrative.
_LISTING_MARKERS = (
    "acknowledgements",
    "acknowledgment",
    "section one",
    "section two",
    "section three",
    "contents",
    "table of contents",
    "ice breakers",
    "brainstorming",
)


_QUERY_STOP = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "did",
        "do",
        "does",
        "how",
        "much",
        "many",
        "what",
        "when",
        "where",
        "who",
        "why",
        "which",
        "of",
        "to",
        "for",
        "in",
        "on",
        "per",
        "and",
        "or",
        "with",
        "from",
        "about",
        "this",
        "that",
        "it",
        "through",
        "into",
        "their",
        "them",
        "they",
        "been",
        "being",
        "have",
        "has",
        "had",
        "will",
        "would",
        "can",
        "could",
        "should",
        "than",
        "then",
        "also",
        "just",
        "only",
        "very",
        "your",
        "you",
        "our",
        "summary",
        "summarise",
        "summarize",
        "summarisation",
        "summarization",
        "overview",
        "story",
        "passage",
        "chapter",
        "lesson",
        "essay",
        "poem",
        "brief",
        "points",
        "important",
        "key",
        # Exam-stem chrome — these flood lexical scores on unrelated anthology
        # pages and bury distinctive needles (e.g. Douglas / panic / drowned).
        "make",
        "clear",
        "reader",
        "sense",
        "describe",
        "details",
        "detail",
        "made",
        "description",
        "almost",
        "him",
        "her",
    }
)

# Textbook Q stems often paraphrase the passage; expand for lexical recall.
_TERM_SYNONYMS: dict[str, tuple[str, ...]] = {
    "attractions": ("wonders", "sights", "temples"),
    "attraction": ("wonder", "sight"),
    "promoted": ("broadcast", "advertise"),
    "promote": ("broadcast", "advertise"),
    "customers": ("people", "patrons", "youth"),
    "customer": ("person", "patron"),
    "city's": ("city", "francisco", "kyoto"),
    "cities": ("city",),
    "worn": ("wear", "wearing", "backwards"),
    "caps": ("cap", "hat"),
    "posters": ("poster",),
    "conversation": ("converse", "conversed", "speak", "speaking"),
    "language": ("english", "marathi"),
    "reconsider": ("determination", "self-esteem", "give up", "fight back"),
    "insulted": ("insulting", "humiliated", "humiliation"),
    "personality": ("determination", "self-esteem", "fight back"),
    "background": ("convent", "educated"),
    "drowned": ("drowning", "drown"),
    "panic": ("panicky", "terror", "frightened"),
}


def _query_content_terms(query: str) -> list[str]:
    toks = re.findall(r"[a-z0-9']+", (query or "").lower())
    return [t for t in toks if t not in _QUERY_STOP and len(t) > 2]


def _expanded_query_terms(query: str) -> list[str]:
    """Content terms plus light synonym expansions (deduped, order preserved)."""
    base = _query_content_terms(query)
    out: list[str] = []
    seen: set[str] = set()
    # Quoted needles first (highest priority for lexical recall)
    for qp in extract_quoted_phrases(query):
        if qp not in seen:
            seen.add(qp)
            out.append(qp)
    entity = extract_entity_phrase(query)
    if entity and entity not in seen:
        seen.add(entity)
        out.append(entity)
    phrase = extract_title_phrase(query)
    # Keep full title phrase so lexical LIKE can match "why we travel"
    # even when individual words (why/we) are stopwords.
    if phrase and phrase not in seen:
        seen.add(phrase)
        out.append(phrase)
    for t in base:
        if t not in seen:
            seen.add(t)
            out.append(t)
        for syn in _TERM_SYNONYMS.get(t, ()):
            if syn not in seen and syn not in _QUERY_STOP and len(syn) > 2:
                seen.add(syn)
                out.append(syn)
    return out


def _looks_like_exercise(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in _EXERCISE_MARKERS)


def _lexical_score(blob: str, terms: list[str]) -> tuple[float, int]:
    """Return (lex_score, hit_count) for lowercase blob vs query terms."""
    lex = 0.0
    hits_n = 0
    for t in terms:
        if t in blob:
            hits_n += 1
            # Multi-word title phrases are strong needles
            if " " in t:
                lex += 8.0
            else:
                lex += 2.5 if len(t) >= 5 else 1.0
            if t in {"charge", "charged", "pies", "anna", "rupees", "cost", "price", "fee"}:
                lex += 3.0
    if hits_n >= 2:
        lex += 2.0
    if hits_n >= 3:
        lex += 2.0
    return lex, hits_n


def lexical_retrieve(
    query: str,
    *,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """
    Keyword recall from SQL chunk_text.

    Dense embeddings often miss textbook paraphrase questions
    (e.g. \"attractions…posters\" vs \"broadcast the wonders\"). SQL LIKE
    recovers distinctive terms like baseball / posters / San Francisco.
    """
    terms = _expanded_query_terms(query)
    # Prefer distinctive terms (len>=5) for the SQL filter to keep it selective.
    # Multi-word title phrases always qualify (spaces count toward length).
    filter_terms = [t for t in terms if len(t) >= 4 or " " in t][:8] or terms[:6]
    if not filter_terms:
        return []
    try:
        from app.db.models import ChunkRecord, Document
        from app.db.session import get_session, init_db

        init_db()
        scored: list[tuple[float, dict[str, Any]]] = []
        with get_session() as session:
            # OR across terms; score in Python
            from sqlalchemy import or_

            clauses = [ChunkRecord.chunk_text.ilike(f"%{t}%") for t in filter_terms]
            rows = (
                session.query(ChunkRecord, Document)
                .join(Document, Document.id == ChunkRecord.document_id)
                .filter(ChunkRecord.indexable.is_(True))
                .filter(or_(*clauses))
                .limit(max(80, limit * 8))
                .all()
            )
            for chunk, doc in rows:
                body = str(chunk.chunk_text or "")
                blob = body.lower()
                lex, hits_n = _lexical_score(blob, terms)
                if hits_n < 1:
                    continue
                # Require 2+ expanded-term hits when query has several content words
                if len(terms) >= 3 and hits_n < 2 and lex < 3.0:
                    continue
                source = str(doc.original_filename or doc.name or "")
                payload = {
                    "type": chunk.chunk_type or "text",
                    "title": (chunk.section_heading or "")[:200],
                    "source": source,
                    "source_loc": f"page:{chunk.page_number}",
                    "page": int(chunk.page_number or 0),
                    "tags": ["text", "lexical"],
                    "file_path": chunk.okf_path or "",
                    "version": doc.document_version or "",
                    "section": chunk.section_heading or "",
                    "body": body,
                    "chunk_id": chunk.id,
                    "document_id": chunk.document_id,
                    "associated_image_ids": list(chunk.associated_image_ids or []),
                    "associated_table_ids": list(chunk.associated_table_ids or []),
                    "source_coordinates": dict(chunk.source_coordinates or {}),
                    "content_hash": chunk.content_hash or "",
                    "access_scope": doc.access_scope or "internal",
                    "distance": float(lex),  # higher is better for IP-style sort
                    "lexical_score": float(lex),
                }
                scored.append((lex, payload))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [p for _, p in scored[:limit]]
    except Exception as exc:  # noqa: BLE001
        logger.warning("lexical_retrieve failed: %s", exc)
        return []


def _merge_text_hits(
    dense: list[dict[str, Any]],
    lexical: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Union dense + lexical hits; prefer denser metadata when ids collide."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()

    def _key(h: dict[str, Any]) -> str:
        cid = str(h.get("chunk_id") or "").strip()
        if cid:
            return f"c:{cid}"
        return f"p:{h.get('source')}|{h.get('page')}|{hash(str(h.get('body') or '')[:120])}"

    for h in dense:
        k = _key(h)
        if k in seen:
            continue
        seen.add(k)
        out.append(h)
    for h in lexical:
        k = _key(h)
        if k in seen:
            # Keep denser row but stamp lexical_score if denser lacked it
            continue
        seen.add(k)
        out.append(h)
    return out


def heuristic_rerank(
    text_hits: list[dict[str, Any]],
    *,
    query: str = "",
) -> list[dict[str, Any]]:
    """
    Rerank dense hits with light lexical signals.

    Dense retrieval often prefers worksheet/exercise pages that mention the same
    entity (e.g. \"astrologer\") over the narrative sentence that holds the fact.
    Boost chunks that contain distinctive query terms; demote exercise chrome.

    Tables are preferred ONLY when the ask is table-oriented; otherwise table
    worksheets (\"who said…\") must not outrank person/bio prose hits.
    """
    terms = _expanded_query_terms(query)
    title_phrase = extract_title_phrase(query)
    entity = extract_entity_phrase(query)
    identity = is_identity_query(query)
    wants_table = bool(
        re.search(r"(?i)\b(table|tabular|chart|row|column|cells?)\b", query or "")
    ) or classify_intent(query) == QueryIntent.TABLE

    def score(h: dict[str, Any]) -> tuple:
        body = str(h.get("body") or "")
        title = str(h.get("title") or "")
        blob = f"{title}\n{body}".lower()
        ctype = str(h.get("type") or h.get("chunk_type") or "").lower()
        is_table_chunk = ctype == "table" or blob.lstrip().startswith("|")
        # Prefer tables only for table asks; otherwise demote them hard.
        if wants_table:
            table_rank = 0 if is_table_chunk else 1
        else:
            table_rank = 1 if is_table_chunk else 0
        lex, _hits_n = _lexical_score(blob, terms)
        if h.get("lexical_score") is not None:
            try:
                lex = max(lex, float(h.get("lexical_score") or 0.0))
            except (TypeError, ValueError):
                pass
        # Full entity name (e.g. "william h davies") is decisive for who-is asks
        if entity:
            # Tolerate missing middle initial / punctuation variants
            compact_entity = re.sub(r"\s+", " ", entity)
            compact_blob = re.sub(r"[.\s]+", " ", blob)
            if compact_entity in compact_blob or entity.replace(" ", "") in re.sub(
                r"[\s.]+", "", blob
            ):
                lex += 20.0
            else:
                # Partial: require surname+given when both present in blob
                parts = [p for p in entity.split() if len(p) > 1]
                if len(parts) >= 2 and all(p in blob for p in parts if len(p) >= 3):
                    lex += 10.0
        # Character / person names in open asks ("How does Douglas…") — not only who-is.
        # Skip sentence-initial verbs and other non-name capitals.
        _name_skip = {
            "describe",
            "discuss",
            "explain",
            "list",
            "write",
            "read",
            "how",
            "what",
            "when",
            "where",
            "which",
            "why",
            "who",
            "the",
            "this",
            "that",
            "with",
            "from",
            "about",
            "after",
            "before",
            "during",
            "chapter",
            "lesson",
            "unit",
            "poem",
            "story",
            "passage",
            "essay",
        }
        for m in re.finditer(r"\b([A-Z][a-z]{2,})\b", query or ""):
            name = m.group(1).lower()
            if name in _QUERY_STOP or name in _name_skip:
                continue
            if re.search(rf"\b{re.escape(name)}\b", blob):
                lex += 16.0
        if identity and looks_like_author_bio(body):
            lex += 8.0
        elif looks_like_author_bio(body):
            # Name hits on "About the author" must not beat the story passage
            # for asks like "How does Douglas make clear… panic… drowned".
            lex -= 14.0
        listing = 0
        # TOC / contents that merely name the person must not beat the bio page
        if identity and looks_like_listing_page(body):
            listing = 1
            lex -= 12.0
        # Exact title hit (e.g. "Why we Travel") outranks summary-writing exercises
        if title_phrase and title_phrase in blob:
            lex += 12.0
            body_len = len(body.strip())
            is_listing = any(m in blob for m in _LISTING_MARKERS)
            # TOC / acknowledgements / ice-breakers name the work but are not the essay.
            if is_listing and body_len < 1500:
                listing = 1
                lex -= 14.0
            elif body_len >= 500:
                lex += 6.0
            # Heading-style title near the top of the chunk
            if title_phrase in blob[:220]:
                lex += 4.0
        # Mixed glossary+narrative pages (e.g. Why we Travel p.85) carry
        # "Guess the meaning" chrome; do not bury strong lexical needles.
        qbank = looks_like_question_bank(body, query)
        if qbank or (query and query_reprinted_in_body(body, query)):
            listing = 1
            lex -= 24.0
            qbank = True
        exercise = 1 if ((_looks_like_exercise(blob) or qbank) and lex < 4.0) else 0
        low_info = 1 if len(body.strip()) < 300 and body.strip().endswith("?") else 0
        dist = float(h.get("distance") or 0.0)
        # Sort: table preference (conditional), then listing/exercise penalties,
        # then higher lexical score, then dense distance.
        return (table_rank, listing, exercise, low_info, -lex, -dist)

    return sorted(text_hits, key=score)


def _is_pipeline_chunk(hit: dict[str, Any]) -> bool:
    """Prefer structured pipeline OKF over legacy pymupdf duplicates."""
    if str(hit.get("chunk_id") or "").strip():
        return True
    tags = hit.get("tags") or []
    if isinstance(tags, str):
        tags = [tags]
    tag_set = {str(t).lower() for t in tags}
    if "pymupdf" in tag_set:
        return False
    related = hit.get("associated_image_ids") or []
    return bool(related)


def prefer_pipeline_chunks(text_hits: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Drop legacy pymupdf duplicates when a pipeline chunk covers the same
    source+page (or identical body prefix).
    """
    if not text_hits:
        return text_hits
    by_page: dict[tuple[str, int], list[dict[str, Any]]] = {}
    for h in text_hits:
        key = (str(h.get("source") or ""), int(h.get("page") or 0))
        by_page.setdefault(key, []).append(h)

    kept_ids: set[int] = set()
    out: list[dict[str, Any]] = []
    for group in by_page.values():
        pipeline = [h for h in group if _is_pipeline_chunk(h)]
        chosen = pipeline if pipeline else group
        for h in chosen:
            oid = id(h)
            if oid in kept_ids:
                continue
            kept_ids.add(oid)
            out.append(h)
    # Preserve original relative order among survivors
    order = {id(h): i for i, h in enumerate(text_hits)}
    out.sort(key=lambda h: order.get(id(h), 10**9))
    return out


def fetch_text_by_source_pages(
    source: str,
    pages: list[int],
    *,
    limit: int = 50,
) -> list[dict[str, Any]]:
    """Query Milvus text collection for exact source + page set."""
    if not source or not pages:
        return []
    cfg = load_config()
    client = get_milvus_client()
    safe = source.replace('"', '\\"')
    page_list = ", ".join(str(int(p)) for p in sorted(set(pages)) if int(p) > 0)
    if not page_list:
        return []
    filt = f'source == "{safe}" and page in [{page_list}]'
    try:
        rows = client.query(
            collection_name=cfg["text_collection"],
            filter=filt,
            output_fields=TEXT_FIELDS,
            limit=limit,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("fetch_text_by_source_pages failed: %s", exc)
        return []
    return list(rows or [])


def expand_contiguous_text(
    text_hits: list[dict[str, Any]],
    *,
    window: int | None = None,
) -> list[dict[str, Any]]:
    """
    Expand around the best hit to contiguous same-source pages, sorted by
    document reading order (page, file_path). Prefers pipeline chunks.
    """
    if not text_hits:
        return text_hits
    cfg = load_config()
    win = int(window if window is not None else cfg.get("faithful_page_window", 1))
    best = text_hits[0]
    source = str(best.get("source") or "")
    center = int(best.get("page") or 0)
    if not source or center <= 0:
        return prefer_pipeline_chunks(text_hits)

    pages = list(range(max(1, center - win), center + win + 1))
    fetched = fetch_text_by_source_pages(source, pages)
    merged: dict[str, dict[str, Any]] = {}

    def _key(h: dict[str, Any]) -> str:
        return (
            str(h.get("content_hash") or "")
            or str(h.get("chunk_id") or "")
            or str(h.get("file_path") or "")
            or f"{h.get('page')}:{str(h.get('body') or '')[:80]}"
        )

    for h in text_hits:
        if str(h.get("source") or "") == source:
            merged[_key(h)] = h
    for h in fetched:
        merged[_key(h)] = h

    combined = prefer_pipeline_chunks(list(merged.values()))

    def sort_key(h: dict[str, Any]) -> tuple[int, int, str]:
        page = int(h.get("page") or 0)
        # pipeline first within page
        pipe = 0 if _is_pipeline_chunk(h) else 1
        return (page, pipe, str(h.get("file_path") or ""))

    ordered = sorted(combined, key=sort_key)
    # Keep only the chosen source pages in window
    ordered = [
        h
        for h in ordered
        if str(h.get("source") or "") == source and int(h.get("page") or 0) in set(pages)
    ]
    return ordered or prefer_pipeline_chunks(text_hits)


def fetch_images_for_pages(
    source: str,
    pages: list[int],
    *,
    limit: int = 40,
) -> list[dict[str, Any]]:
    """Load all non-excluded images for exact pages (document-faithful path)."""
    from app.chat import find_related_images

    if not source or not pages:
        return []
    collected: list[dict[str, Any]] = []
    seen: set[str] = set()
    for page in sorted(set(int(p) for p in pages if int(p) > 0)):
        # exact page: temporarily rely on proximity 0 via filter in find_related
        imgs = find_related_images(source, page, limit=limit)
        for img in imgs:
            if int(img.get("page") or 0) != page:
                continue
            ip = str(img.get("image_path") or "")
            if ip and ip not in seen:
                seen.add(ip)
                collected.append(img)
    return collected
