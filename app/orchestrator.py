"""RAG orchestration: retrieve → assemble → optional VLM → grounded answer."""

from __future__ import annotations

import re
from typing import Any
from uuid import uuid4

import ollama

from app.cache_es import get_cached_answer, put_cached_answer
from app.db.models import Conversation, Message
from app.db.session import get_session, init_db
from app.chat import AMBIGUITY_RULE, _detect_ambiguous_topics
from app.faithful import (
    build_faithful_answer,
    infer_figure_meta_from_text_hits,
    load_okf_images_for_pages,
    looks_like_procedure,
    overlay_figure_labels_from_okf,
    query_wants_procedure,
    select_focused_hits,
)
from app.image_relevance import select_relevant_images, select_relevant_tables
from app.logger import get_logger
from app.models_registry import get_model_registry
from app.query_modes import (
    detect_query_mode,
    estimate_confidence,
    mode_prompt_addendum,
    suggested_questions,
)
from app.retrieval import (
    expand_contiguous_text,
    extract_entity_phrase,
    fetch_images_for_pages,
    heuristic_rerank,
    hybrid_retrieve,
    is_identity_query,
    is_literature_query,
    looks_like_author_bio,
    looks_like_question_bank,
    prefer_chapter_source,
    prefer_pipeline_chunks,
    query_reprinted_in_body,
    strip_author_bio_spans,
)
from app.tables import load_table_asset, table_presentation
from app.utils import load_config, okf_bundle_dir

logger = get_logger(__name__)

SYSTEM_PROMPT_TEMPLATE = """You are an enterprise knowledge assistant. Answer using ONLY the CONTEXT below.

RULES:
1. Answer ONLY from CONTEXT; never substitute general or plausible-sounding knowledge.
2. Preserve markdown tables EXACTLY. When CONTEXT includes a structured table, quote cell values with their headers; never invent rows.
3. Every context passage is pre-tagged with its citation. Copy citation tags verbatim when used.
4. RELATED IMAGES are optional evidence. Cite/include an image ONLY when it is directly needed to answer (same source/page and matching figure/caption). If none are relevant, omit images entirely. Never invent images.
5. Refuse with exactly "Not found in approved OKF bundle" ONLY when CONTEXT has no passage that supports the question. If CONTEXT describes the facts (even without using the question's wording), you MUST answer.
6. For list / discuss / qualities / "remarkable" / "exceptional" questions: synthesize a clear structured answer (short intro + numbered points + brief conclusion) that is fully entailed by CONTEXT. Do not refuse merely because the document does not already print a numbered list.
7. Prefer a ChatGPT-style grounded answer: organize facts from CONTEXT; quote sparingly; do not dump the entire passage unless the user asks for the exact text. Prefer prose narrative pages over contents/ice-breaker worksheets when both appear.
7b. If asked for an exact name / year / campus / numeric rank / exact count that CONTEXT does not state precisely, refuse with the exact line in rule 5 (do not invent).
8. Conversation history is for reference resolution ONLY — facts must come from CONTEXT.
9. Distinguish explicit document facts from visual interpretations marked as [VLM].
10. If sources conflict, state the conflict with citations.
11. Bullet formatting: when the source uses checkbox/tick markers (, ✓, ✔, ☑, □, ■, or similar box/tick glyphs) at the start of list items, render each item as a solid round bullet using "• " (U+2022). Do not keep box or checkmark glyphs in the answer. Keep the item text unchanged.
12. End with a short Reference line using the citation tags (source + page) from CONTEXT.
{mode_addendum}
{ambiguity_rule}

CONTEXT:
{context}
{images_context}
{vlm_context}
"""


_LIT_EXPAND_RE = re.compile(
    r"(?i)\b(story|passage|qualities|exceptional|remarkable|discuss|list the|"
    r"in the (?:story|passage|text)|astrologer|town hall|narrator|writer|"
    r"self-esteem|inferiority|solapur|hostel mess|convent|"
    r"drowned|panic|vivid)\b"
)
_STORY_SUMMARY_RE = re.compile(
    r"(?i)\b(story|passage|essay|chapter|lesson|poem|prose|unit)\b|"
    r"\bwhy we travel\b|\ban astrologer.?s day\b|\bthe cop and the anthem\b|"
    r"\bvoyaging towards excellence\b"
)


def format_citation(payload: dict[str, Any]) -> str:
    source = str(payload.get("source") or "").strip()
    source_loc = str(payload.get("source_loc") or "").strip()
    version = str(payload.get("version") or "").strip()
    section = str(payload.get("section") or "").strip()
    if not version and not section:
        return f"{source} {source_loc}".strip()
    parts = [source]
    if version:
        parts.append(version)
    if source_loc:
        parts.append(source_loc)
    if section:
        parts.append(f"Section {section}")
    return " | ".join(p for p in parts if p)


def _build_context(hits: list[dict[str, Any]], max_chars: int) -> str:
    parts: list[str] = []
    used = 0
    for h in hits:
        citation = format_citation(h)
        block = (
            f"\n---\n[{citation}] Type:{h.get('type') or ''} Title:{h.get('title') or ''}\n"
            f"{str(h.get('body') or '')[:4000]}\n"
        )
        if used + len(block) > max_chars:
            break
        parts.append(block)
        used += len(block)
    return "".join(parts)


def _collect_tables_from_hits(
    text_hits: list[dict[str, Any]],
    *,
    limit: int = 4,
) -> list[dict[str, Any]]:
    """Load structured table assets referenced by retrieved chunks."""
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for h in text_hits:
        coords = h.get("source_coordinates") or {}
        if isinstance(coords, str):
            coords = {}
        paths: list[str] = []
        ap = str(coords.get("asset_path") or coords.get("table_path") or "").strip()
        if ap:
            paths.append(ap)
        # OKF / Milvus payloads may carry table_path at top level
        for key in ("table_path", "asset_path"):
            v = str(h.get(key) or "").strip()
            if v:
                paths.append(v)
        # Infer from associated_table_ids + body markdown when path missing
        body = str(h.get("body") or "")
        m = re.search(r"assets/tables/[^\s`]+?\.json", body)
        if m:
            paths.append(m.group(0))
        is_table = str(h.get("type") or h.get("chunk_type") or "").lower() == "table"
        for p in paths:
            if p in seen:
                continue
            rec = load_table_asset(p)
            if not rec:
                continue
            seen.add(p)
            out.append(table_presentation(rec))
            if len(out) >= limit:
                return out
        # Synthesize presentation from markdown table chunk when no JSON asset
        if is_table and body.strip().startswith("|") and not paths:
            key = f"md:{h.get('page')}:{body[:80]}"
            if key in seen:
                continue
            seen.add(key)
            out.append(
                {
                    "table_id": None,
                    "source": h.get("source"),
                    "page": h.get("page"),
                    "markdown": body,
                    "html": None,
                    "asset_path": None,
                    "confidence": "medium",
                }
            )
            if len(out) >= limit:
                return out
    return out


def _append_tables_to_answer(answer: str, tables: list[dict[str, Any]]) -> str:
    if not tables:
        return answer
    parts = [answer.rstrip(), "", "### Retrieved tables"]
    for t in tables:
        cite = f"{t.get('source') or ''} page {t.get('page')}".strip()
        parts.append(f"\n**{cite}**\n")
        md = str(t.get("markdown") or "").strip()
        if md:
            parts.append(md)
    return "\n".join(parts).strip()


def _build_images_context(images: list[dict[str, Any]]) -> str:
    if not images:
        return ""
    lines = ["\nRELATED IMAGES:"]
    for img in images:
        lines.append(
            f"- image_path: {img.get('image_path')} | source: {img.get('source')} | "
            f"page: {img.get('page')} | figure_label: {img.get('figure_label') or ''} | "
            f"caption: {img.get('caption') or img.get('image_description')}"
        )
    return "\n".join(lines) + "\n"


def _vlm_interpret(images: list[dict[str, Any]], query: str, max_images: int) -> str:
    cfg = load_config()
    if not cfg.get("answer_vlm_enabled", True) or max_images <= 0:
        return ""
    registry = get_model_registry()
    vision = registry.specs()["vision"].name
    if not vision:
        return ""
    client = ollama.Client(host=cfg["ollama_url"])
    blocks: list[str] = []
    for img in images[:max_images]:
        rel = str(img.get("image_path") or "")
        if not rel:
            continue
        abs_path = okf_bundle_dir() / rel
        if not abs_path.exists():
            continue
        prompt = (
            f"User question: {query}\n"
            "Inspect this document figure. Describe only what is visible that helps answer. "
            "Do not invent labels or numbers you cannot read."
        )
        try:
            resp = client.generate(model=vision, prompt=prompt, images=[str(abs_path)])
            text = (
                (resp.get("response") if isinstance(resp, dict) else getattr(resp, "response", ""))
                or ""
            ).strip()
            if text:
                blocks.append(
                    f"[VLM] source={img.get('source')} page={img.get('page')} path={rel}\n{text}"
                )
        except Exception as exc:  # noqa: BLE001
            logger.warning("VLM interpret failed for %s: %s", rel, exc)
    if not blocks:
        return ""
    return "\nVLM INTERPRETATIONS:\n" + "\n\n".join(blocks) + "\n"


_THINK_RE = re.compile(
    r"(?is)<think>.*?</think>|<thinking>.*?</thinking>|^\s*Thinking:.*?(?=\n\n|\Z)"
)
_INCOMPLETE_END_RE = re.compile(
    r"(?i)\b(a|an|the|by|to|of|for|with|and|or|into|from|that|which|who|whom|"
    r"whose|when|where|while|because|as|but|than|then|this|these|those|its|"
    r"his|her|their|our|my)\s*$"
)


def _strip_model_chrome(text: str) -> str:
    """Remove reasoning wrappers some Ollama models emit before the real answer."""
    cleaned = _THINK_RE.sub("", text or "")
    return re.sub(r"\n{3,}", "\n\n", cleaned).strip()


def _looks_incomplete(answer: str) -> bool:
    """True when generation likely hit num_predict mid-sentence."""
    text = (answer or "").strip()
    if len(text) < 40:
        return False
    if text.endswith(("...", "…")):
        return True
    # Ends without sentence punctuation and looks cut off
    if re.search(r"[.!?…\"”)]\s*$", text):
        return False
    if _INCOMPLETE_END_RE.search(text):
        return True
    # Trailing lowercase letter / open quote / dangling comma — usually truncated
    if re.search(r"[,:;]\s*$", text):
        return True
    if re.search(r"[a-z0-9]\s*$", text) and not re.search(
        r"(?i)\b(bundle|reference|sources?|citations?)\s*$", text
    ):
        return True
    return False


def _extract_chat_content(resp: Any) -> tuple[str, str]:
    """Return (content, done_reason) from an Ollama chat response."""
    done_reason = ""
    if isinstance(resp, dict):
        content = str(
            (resp.get("message") or {}).get("content") or resp.get("response") or ""
        )
        done_reason = str(resp.get("done_reason") or resp.get("doneReason") or "")
        return content.strip(), done_reason
    msg = getattr(resp, "message", None)
    content = str(
        (getattr(msg, "content", None) if msg else None)
        or getattr(resp, "response", None)
        or ""
    )
    done_reason = str(getattr(resp, "done_reason", "") or "")
    return content.strip(), done_reason


def _chat(messages: list[dict[str, str]]) -> str:
    cfg = load_config()
    client = ollama.Client(host=cfg["ollama_url"])
    num_predict = int(cfg.get("chat_num_predict", 2048))
    options = {
        "temperature": 0.1,
        "num_ctx": int(cfg.get("chat_num_ctx", 8192)),
        "num_predict": num_predict,
    }
    for model in [cfg.get("chat_model"), cfg.get("chat_model_fallback")]:
        if not model:
            continue
        try:
            resp = client.chat(model=model, messages=messages, options=options)
            content, done_reason = _extract_chat_content(resp)
            answer = _strip_model_chrome(content)
            # Continue once if Ollama stopped for length / mid-sentence cut-off
            if answer and (
                done_reason == "length" or _looks_incomplete(answer)
            ):
                cont_msgs = list(messages) + [
                    {"role": "assistant", "content": answer},
                    {
                        "role": "user",
                        "content": (
                            "Your previous answer was cut off mid-sentence. "
                            "Continue exactly from where you stopped. Do not "
                            "repeat earlier sentences; finish the full answer "
                            "with conclusion and Reference."
                        ),
                    },
                ]
                cont_opts = dict(options)
                cont_opts["num_predict"] = max(num_predict, 1024)
                try:
                    cont_resp = client.chat(
                        model=model, messages=cont_msgs, options=cont_opts
                    )
                    cont_text, _ = _extract_chat_content(cont_resp)
                    cont_text = _strip_model_chrome(cont_text)
                    if cont_text:
                        # If model restarted instead of continuing, prefer longer complete text
                        if cont_text.startswith(answer[:80]):
                            answer = cont_text
                        else:
                            answer = (answer.rstrip() + " " + cont_text.lstrip()).strip()
                except Exception as cont_exc:  # noqa: BLE001
                    logger.warning("Answer continuation failed for %s: %s", model, cont_exc)
            return answer
        except Exception as exc:  # noqa: BLE001
            logger.warning("Chat model %s failed: %s", model, exc)
    return (
        "The chat model is currently unavailable. Please verify Ollama is running "
        "and the configured chat model is pulled, then try again."
    )


def re_find_pdfs(text: str) -> list[str]:
    return re.findall(r"[\w.\-]+\.pdf", text, flags=re.I)


def _validate_citations(
    answer: str, hits: list[dict[str, Any]], images: list[dict[str, Any]]
) -> list[str]:
    warnings: list[str] = []
    known_sources = {str(h.get("source") or "") for h in hits}
    known_sources |= {str(i.get("source") or "") for i in images}
    for m in re_find_pdfs(answer):
        if m not in known_sources and known_sources:
            warnings.append(f"unverified_source:{m}")
    return warnings


def _build_evidence_map(
    text_hits: list[dict[str, Any]],
    images: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    cfg = load_config()
    evidence_map = []
    for h in text_hits[:3]:
        page = int(h.get("page") or 0)
        source = str(h.get("source") or "")
        evidence_map.append(
            {
                "citation": format_citation(h),
                "source": source,
                "page": page,
                "type": h.get("type"),
                "title": h.get("title"),
                "images": [
                    {
                        "image_path": img.get("image_path"),
                        "caption": img.get("caption") or img.get("image_description"),
                        "figure_label": img.get("figure_label"),
                        "page": img.get("page"),
                    }
                    for img in images
                    if str(img.get("source") or "") == source
                    and abs(int(img.get("page") or 0) - page)
                    <= int(cfg.get("page_proximity_range", 1))
                ],
            }
        )
    return evidence_map


def _select_answer_sources(
    text_hits: list[dict[str, Any]],
    *,
    answer: str,
    query: str,
    limit: int = 3,
) -> list[dict[str, Any]]:
    """
    Prefer sources that actually support the answer (cited pages / entity hits),
    not merely dense rank-1 worksheet tables.
    """
    if not text_hits:
        return []
    answer_l = (answer or "").lower()
    entity = extract_entity_phrase(query or "")
    cited_pages: set[int] = set()
    for m in re.finditer(r"(?i)\bpage[:\s]+(\d+)\b", answer or ""):
        cited_pages.add(int(m.group(1)))

    def _support_score(h: dict[str, Any]) -> tuple:
        page = int(h.get("page") or 0)
        body = str(h.get("body") or "").lower()
        ctype = str(h.get("type") or "").lower()
        cited = 0 if page in cited_pages else 1
        entity_hit = 0
        if entity:
            compact = re.sub(r"[\s.]+", " ", body)
            if entity in compact or all(
                p in body for p in entity.split() if len(p) >= 3
            ):
                entity_hit = 0
            else:
                entity_hit = 1
        table_pen = 1 if ctype == "table" and not re.search(r"(?i)\btable\b", query or "") else 0
        return (cited, entity_hit, table_pen, page)

    ranked = sorted(text_hits, key=_support_score)
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    for h in ranked:
        key = (str(h.get("source") or ""), int(h.get("page") or 0))
        if key in seen or not key[0]:
            continue
        seen.add(key)
        out.append({k: h.get(k) for k in h if k != "vector"})
        if len(out) >= limit:
            break
    return out or [{k: text_hits[0].get(k) for k in text_hits[0] if k != "vector"}]


def rag_answer(
    query: str,
    *,
    top_k: int = 10,
    history: list[dict[str, str]] | None = None,
    conversation_id: str | None = None,
    user_id: str = "anonymous",
    access_scopes: list[str] | None = None,
    mode: str | None = None,
    skip_cache: bool = False,
) -> dict[str, Any]:
    init_db()
    if not skip_cache:
        cached = get_cached_answer(query, history)
        if cached is not None:
            return cached

    cfg = load_config()
    max_chars = int(cfg.get("max_context_chars", 24000))
    max_images = int(cfg.get("max_images_per_answer", 4))
    history_turns = int(cfg.get("chat_history_turns", 6))
    faithful_max = int(cfg.get("faithful_max_images", 12))
    mode_detect = bool(cfg.get("query_mode_detection", True))
    force_mode = mode if mode in {"qa", "mcq", "summary", "procedure"} else None
    query_mode = detect_query_mode(query, force=force_mode if mode_detect else "qa")  # type: ignore[arg-type]

    retrieved = hybrid_retrieve(
        query, top_k=top_k, history=history, access_scopes=access_scopes
    )
    search_q = str(retrieved.get("search_query") or query or "")
    text_hits = prefer_pipeline_chunks(
        heuristic_rerank(retrieved["text_hits"], query=search_q)
    )
    # Chapter-scoped literature asks must stay on the titled source + page band
    # (a textbook PDF also holds Constitution / TOC / other units).
    text_hits = prefer_chapter_source(text_hits, query)

    lit_qa = query_mode == "qa" and is_literature_query(query or "")
    identity_qa = query_mode == "qa" and is_identity_query(query or "")
    entity_phrase = extract_entity_phrase(query or "")
    # Re-assert entity-aware ranking after chapter scoping (which can reshuffle).
    if identity_qa or entity_phrase:
        text_hits = heuristic_rerank(text_hits, query=query)
    _exact_probe = bool(
        re.search(
            r"(?i)\b(exact rank|exact number|how many|which (?:iit )?campus|"
            r"what was the name|in which year|what year)\b",
            query or "",
        )
    )
    # Exact campus/year probes must not be answered from author-bio sidebars.
    # Identity asks ("who is X?") intentionally WANT those bio sidebars.
    if lit_qa and _exact_probe and text_hits and not identity_qa:
        narrative_only = [
            h for h in text_hits if not looks_like_author_bio(str(h.get("body") or ""))
        ]
        if narrative_only:
            text_hits = narrative_only

    best_source = str(text_hits[0].get("source") or "") if text_hits else ""
    allowed_sources = {best_source} if best_source else set()
    # Story/essay summaries AND literature prose QA need contiguous narrative pages
    # (TOC / ice-breaker hits must not collapse CONTEXT to a single listing page).
    narrative_focus_page: int | None = None
    if text_hits and (
        (query_mode == "summary" and _STORY_SUMMARY_RE.search(query or ""))
        or lit_qa
    ):
        win = max(int(cfg.get("faithful_page_window", 0)), 4 if lit_qa else 4)
        text_hits = select_focused_hits(text_hits, query, max_pages=2)
        narrative_focus_page = int(text_hits[0].get("page") or 0) if text_hits else None
        text_hits = expand_contiguous_text(text_hits, window=win)
        # Expand re-fetches whole pages; drop/strip bio sidebars for exact probes
        # so sidebar "IIT Mumbai in 1972" cannot answer narrator campus/year.
        if lit_qa and _exact_probe and text_hits:
            cleaned: list[dict] = []
            for h in text_hits:
                if looks_like_author_bio(str(h.get("body") or "")):
                    continue
                body = strip_author_bio_spans(str(h.get("body") or ""))
                if not body.strip():
                    continue
                row = dict(h)
                row["body"] = body
                cleaned.append(row)
            if cleaned:
                text_hits = cleaned
        if text_hits:
            best_source = str(text_hits[0].get("source") or best_source)
            allowed_sources = {best_source} if best_source else allowed_sources
            if narrative_focus_page:
                focused = [
                    h
                    for h in text_hits
                    if int(h.get("page") or 0) == narrative_focus_page
                ]
                others = [
                    h
                    for h in text_hits
                    if int(h.get("page") or 0) != narrative_focus_page
                ]
                if focused:
                    text_hits = focused + others

    def _is_qbank_hit(h: dict[str, Any]) -> bool:
        body = str(h.get("body") or "")
        return looks_like_question_bank(body, query) or query_reprinted_in_body(body, query)

    # Prefer story/prose hits over end-of-chapter question banks that often
    # contain the user's question verbatim (e.g. Deep Water "Understanding the text").
    narrative_rescue = False
    narrative_pool: list[dict[str, Any]] = []
    if text_hits:
        narrative_hits = [h for h in text_hits if not _is_qbank_hit(h)]
        qbank_hits = [h for h in text_hits if _is_qbank_hit(h)]
        if qbank_hits:
            narrative_rescue = True
            # Expand around the exercise page so earlier story pages enter the pool.
            seed = qbank_hits[:1]
            expanded = expand_contiguous_text(seed, window=4)
            seen_keys: set[tuple[str, int, str]] = set()
            merged: list[dict[str, Any]] = []
            for h in list(expanded) + list(text_hits):
                key = (
                    str(h.get("source") or ""),
                    int(h.get("page") or 0),
                    str(h.get("body") or "")[:80],
                )
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                merged.append(h)
            text_hits = merged
            narrative_hits = [h for h in text_hits if not _is_qbank_hit(h)]
            qbank_hits = [h for h in text_hits if _is_qbank_hit(h)]
            if narrative_hits:
                narrative_pool = list(narrative_hits)
                text_hits = narrative_hits + qbank_hits
                best_source = str(text_hits[0].get("source") or best_source)
                allowed_sources = {best_source} if best_source else allowed_sources
            elif qbank_hits and not narrative_hits:
                text_hits = expand_contiguous_text(qbank_hits, window=4)
                narrative_hits = [h for h in text_hits if not _is_qbank_hit(h)]
                if narrative_hits:
                    narrative_pool = list(narrative_hits)
                    text_hits = narrative_hits + qbank_hits
                    best_source = str(text_hits[0].get("source") or best_source)
                    allowed_sources = {best_source} if best_source else allowed_sources

    # Textbook Q reprinted on an exercise page: force narrative CONTEXT for LLM.
    if narrative_rescue and narrative_pool and not lit_qa and not identity_qa:
        focused_narr = select_focused_hits(narrative_pool, query, max_pages=3)
        if focused_narr:
            text_hits = expand_contiguous_text(focused_narr, window=1)
            narr_only = [h for h in text_hits if not _is_qbank_hit(h)]
            if narr_only:
                text_hits = select_focused_hits(narr_only, query, max_pages=3)
                narrative_pool = list(narr_only)
            best_source = str(text_hits[0].get("source") or best_source) if text_hits else best_source
            allowed_sources = {best_source} if best_source else allowed_sources

    # Focused faithful assembly: best page only (optional small window).
    # Skip for literature prose and identity/"who is" asks — those need the
    # bio or multi-page narrative CONTEXT, not a single worksheet page.
    use_faithful = (
        bool(cfg.get("document_faithful_answers", True))
        and bool(text_hits)
        and query_mode in {"procedure", "qa"}
        and not lit_qa
        and not identity_qa
        and not narrative_rescue
    )
    # Never reconstruct textbook question banks as "procedure" answers.
    if use_faithful and text_hits:
        probe = select_focused_hits(text_hits, query, max_pages=1)
        if probe and _is_qbank_hit(probe[0]):
            use_faithful = False
    if use_faithful:
        win = int(cfg.get("faithful_page_window", 0))
        max_pages = int(cfg.get("faithful_max_pages", 1))
        # Literature / list-discuss questions often span a page break (name on p16,
        # qualities on p17) — widen the focus window so CONTEXT is complete.
        if query_mode == "qa" and _LIT_EXPAND_RE.search(query or ""):
            win = max(win, 1)
            max_pages = max(max_pages, 2)
        # Score-focus first so neighboring Advanced Search pages are not pulled in
        text_hits = select_focused_hits(text_hits, query, max_pages=max(1, max_pages))
        if win > 0:
            text_hits = expand_contiguous_text(text_hits, window=win)
            text_hits = select_focused_hits(text_hits, query, max_pages=max(1, max_pages))
        # If focus still landed on a question bank, fall back to LLM with narrative CONTEXT
        if text_hits and _is_qbank_hit(text_hits[0]):
            use_faithful = False
            text_hits = expand_contiguous_text(text_hits, window=4)
            narrative_hits = [h for h in text_hits if not _is_qbank_hit(h)]
            if narrative_hits:
                narrative_pool = list(narrative_hits)
                text_hits = select_focused_hits(narrative_hits, query, max_pages=3)
        if use_faithful:
            pages = sorted(
                {int(h.get("page") or 0) for h in text_hits if int(h.get("page") or 0) > 0}
            )
            images = fetch_images_for_pages(best_source, pages, limit=faithful_max)
            if not images:
                images = load_okf_images_for_pages(best_source, pages)
            else:
                # Fill missing labels/captions from OKF, but do not dump every page figure
                # into the answer until relevance gating runs.
                seen = {str(i.get("image_path") or "") for i in images}
                for extra in load_okf_images_for_pages(best_source, pages):
                    ip = str(extra.get("image_path") or "")
                    if ip and ip not in seen:
                        images.append(extra)
                        seen.add(ip)
    if not use_faithful:
        images = [
            img
            for img in (retrieved.get("expanded_images") or [])
            if str(img.get("source") or "") in allowed_sources
        ]
        for item in retrieved.get("fused") or []:
            if item["modality"] != "image":
                continue
            p = item["payload"]
            if str(p.get("source") or "") not in allowed_sources:
                continue
            ip = str(p.get("image_path") or "")
            if ip and all(str(i.get("image_path")) != ip for i in images):
                images.append(p)
            if len(images) >= max_images:
                break
        images = images[:max_images]

    images = [i for i in images if str(i.get("source") or "") in allowed_sources or not allowed_sources]
    # Recover Fig. labels/captions from page text when Milvus captions are generic.
    images = overlay_figure_labels_from_okf(images)
    images = infer_figure_meta_from_text_hits(images, text_hits)
    # Candidate pool for LLM/VLM: only images with a real query/page/label link.
    # Final display list is gated again after the answer is produced.
    candidate_images = select_relevant_images(
        images,
        query=query,
        text_hits=text_hits,
        answer="",
        tables=None,
        max_images=max_images,
    )

    # Prefer reconstruction for procedures
    faithful = None
    if use_faithful and query_mode == "procedure":
        procedural_evidence = any(
            looks_like_procedure(str(h.get("body") or "")) for h in text_hits
        ) or query_wants_procedure(query)
        if procedural_evidence:
            faithful = build_faithful_answer(text_hits, images, query=query)
    elif use_faithful and query_mode == "qa":
        # Keep prior behavior: faithful when procedural evidence exists
        procedural_evidence = any(
            looks_like_procedure(str(h.get("body") or "")) for h in text_hits
        ) or query_wants_procedure(query)
        if procedural_evidence:
            faithful = build_faithful_answer(text_hits, images, query=query)

    answer_mode = "llm"
    steps: list[dict[str, Any]] = []
    images_interleaved = False

    if faithful and faithful.get("answer"):
        answer = str(faithful["answer"])
        images = list(faithful.get("images") or [])
        steps = list(faithful.get("steps") or [])
        answer_mode = "document_faithful"
        images_interleaved = True
        query_mode = "procedure"
    else:
        context = _build_context(text_hits, max_chars)
        images_context = _build_images_context(candidate_images)
        # Skip VLM on faithful path; for LLM path respect config (default off recommended)
        vlm_context = _vlm_interpret(
            candidate_images, query, int(cfg.get("answer_vlm_max_images", 2))
        )

        ambiguity_rule = ""
        threshold = float(cfg.get("ambiguity_score_gap_threshold", 0.03))
        if query_mode == "qa" and text_hits:
            candidates = _detect_ambiguous_topics(text_hits, threshold)
            if candidates:
                lines = "\n".join(
                    f"- {c.get('source') or ''}: {c.get('title') or ''}" for c in candidates
                )
                ambiguity_rule = AMBIGUITY_RULE.format(candidates=lines)

        addendum = mode_prompt_addendum(query_mode)  # type: ignore[arg-type]
        mode_block = f"\n{addendum}\n" if addendum else ""

        system_prompt = SYSTEM_PROMPT_TEMPLATE.format(
            mode_addendum=mode_block,
            ambiguity_rule=ambiguity_rule,
            context=context or "(no matching passages)",
            images_context=images_context,
            vlm_context=vlm_context,
        )
        messages: list[dict[str, str]] = [{"role": "system", "content": system_prompt}]
        if history:
            trimmed = [m for m in history if m.get("role") in {"user", "assistant"}][
                -history_turns:
            ]
            messages.extend(trimmed)
        messages.append({"role": "user", "content": query})

        answer = _chat(messages)
        answer_mode = query_mode
        # Local models sometimes refuse even when CONTEXT clearly supports a
        # list/discuss / who-is question — one grounded retry with an explicit ask.
        if (
            text_hits
            and query_mode == "qa"
            and not _exact_probe
            and "not found in approved okf bundle" in (answer or "").lower()
            and (
                _LIT_EXPAND_RE.search(query or "")
                or lit_qa
                or identity_qa
                or narrative_rescue
            )
        ):
            # Only retry when CONTEXT likely holds a narrative / entity needle
            ctx_blob = " ".join(str(h.get("body") or "") for h in text_hits).lower()
            from app.retrieval import extract_quoted_phrases

            quotes = extract_quoted_phrases(query)
            entity_hit = bool(entity_phrase) and (
                entity_phrase in ctx_blob
                or all(
                    p in ctx_blob
                    for p in entity_phrase.split()
                    if len(p) >= 3
                )
            )
            has_needle = entity_hit or (not quotes) or any(qp in ctx_blob for qp in quotes)
            if has_needle and (len(ctx_blob) > 200 or entity_hit):
                retry_messages = list(messages) + [
                    {
                        "role": "user",
                        "content": (
                            "CONTEXT does support this question. Using only CONTEXT, write a "
                            "direct grounded answer with a Reference citation. "
                            "Do not answer Not found."
                        ),
                    }
                ]
                retry = _chat(retry_messages)
                if retry and "not found in approved okf bundle" not in retry.lower():
                    answer = retry
        # Soft guard: exercise-page CONTEXT refused, but same-source story exists.
        if (
            query_mode == "qa"
            and not _exact_probe
            and "not found in approved okf bundle" in (answer or "").lower()
            and narrative_pool
        ):
            narr_ctx = _build_context(narrative_pool, max_chars)
            if narr_ctx and len(narr_ctx) > 200:
                retry_system = SYSTEM_PROMPT_TEMPLATE.format(
                    mode_addendum=mode_block,
                    ambiguity_rule=ambiguity_rule,
                    context=narr_ctx,
                    images_context=images_context,
                    vlm_context=vlm_context,
                )
                retry_messages = [
                    {"role": "system", "content": retry_system},
                    {"role": "user", "content": query},
                    {
                        "role": "user",
                        "content": (
                            "CONTEXT contains the story that answers this question. "
                            "Using only CONTEXT, write a direct grounded answer with a "
                            "Reference citation. Do not answer Not found."
                        ),
                    },
                ]
                retry = _chat(retry_messages)
                if retry and "not found in approved okf bundle" not in retry.lower():
                    answer = retry
                    text_hits = narrative_pool
        # Same for story/passage summaries: refuse is wrong when narrative CONTEXT exists.
        if (
            text_hits
            and query_mode == "summary"
            and "not found in approved okf bundle" in (answer or "").lower()
        ):
            retry_messages = list(messages) + [
                {
                    "role": "user",
                    "content": (
                        "CONTEXT contains the requested work. Using only CONTEXT, write a "
                        "100–200 word paragraph summary that covers the context and the "
                        "important points so a reader understands the story/passage. "
                        "Cite sources. Do not answer Not found."
                    ),
                }
            ]
            retry = _chat(retry_messages)
            if retry and "not found in approved okf bundle" not in retry.lower():
                answer = retry
        append_exact = bool(cfg.get("append_exact_source_excerpt", False))
        if (
            append_exact
            and text_hits
            and "not found in approved okf bundle" not in answer.lower()
            and query_mode != "summary"
            and "clarifying" not in answer.lower()
            and not answer.strip().endswith("?")
        ):
            best = text_hits[0]
            answer = (
                f"{answer}\n\n---\n**Exact source text** [{format_citation(best)}]:\n\n"
                f"{str(best.get('body') or '')}"
            )

    try:
        from app.rich_text import normalize_list_markers

        answer = normalize_list_markers(answer)
    except Exception:  # noqa: BLE001
        pass

    tables = select_relevant_tables(
        _collect_tables_from_hits(text_hits, limit=6),
        query=query,
        text_hits=text_hits,
        max_tables=4,
    )
    # Merge candidate + answer-cited images, then gate strictly for UI display.
    # No mandate to show images: empty is correct when nothing is relevant.
    pool = list(images) + list(candidate_images)
    images = select_relevant_images(
        pool,
        query=query,
        text_hits=text_hits,
        answer=answer,
        tables=tables,
        max_images=max_images,
    )
    warnings = _validate_citations(answer, text_hits, images)
    evidence_map = _build_evidence_map(text_hits, images)
    intent = str(retrieved.get("intent") or "")
    if tables and (
        intent == "table"
        or re.search(r"(?i)\btable\b", query or "")
        or any(str(h.get("type") or "").lower() == "table" for h in text_hits)
    ):
        answer = _append_tables_to_answer(answer, tables)
    confidence = estimate_confidence(
        answer=answer, text_hits=text_hits, warnings=warnings, mode=answer_mode
    )
    suggestions = suggested_questions(
        query, text_hits, mode=query_mode, limit=4
    )

    result = {
        "answer": answer,
        "sources": _select_answer_sources(text_hits, answer=answer, query=query, limit=3),
        "images": images,
        "tables": tables,
        "evidence_map": evidence_map,
        "steps": steps,
        "mode": answer_mode,
        "query_mode": query_mode,
        "confidence": confidence,
        "suggested_questions": suggestions,
        "images_interleaved": images_interleaved,
        "intent": retrieved.get("intent"),
        "warnings": warnings,
        "cache": "miss",
        "conversation_id": conversation_id,
    }

    try:
        with get_session() as session:
            conv = None
            if conversation_id:
                conv = session.get(Conversation, conversation_id)
            if conv is None:
                conv = Conversation(
                    id=conversation_id or str(uuid4()), user_id=user_id, title=query[:80]
                )
                session.add(conv)
                session.flush()
            session.add(Message(conversation_id=conv.id, role="user", content=query))
            session.add(
                Message(
                    conversation_id=conv.id,
                    role="assistant",
                    content=answer,
                    evidence={
                        "sources": result["sources"],
                        "images": [
                            {"image_path": i.get("image_path"), "page": i.get("page")}
                            for i in images
                        ],
                        "tables": [
                            {
                                "table_id": t.get("table_id"),
                                "asset_path": t.get("asset_path"),
                                "page": t.get("page"),
                                "source": t.get("source"),
                            }
                            for t in tables
                        ],
                        "mode": answer_mode,
                        "query_mode": query_mode,
                        "confidence": confidence,
                        "suggested_questions": suggestions,
                        "steps": steps,
                    },
                )
            )
            result["conversation_id"] = conv.id
            # Expose last assistant message id for feedback
            result["message_id"] = None
            try:
                last = (
                    session.query(Message)
                    .filter_by(conversation_id=conv.id, role="assistant")
                    .order_by(Message.created_at.desc())
                    .first()
                )
                if last:
                    result["message_id"] = last.id
            except Exception:  # noqa: BLE001
                pass
    except Exception as exc:  # noqa: BLE001
        logger.warning("Conversation persist failed: %s", exc)

    if not skip_cache:
        put_cached_answer(query, result, history)
    return result
