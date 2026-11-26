"""Strict relevance gating for answer images (and light table page coherence).

Images are optional evidence. Same chapter/page alone is NOT enough to show them.
Keep an image only when there is a concrete link to the question, used text,
answer citations, figure labels, captions, or a co-located relevant table.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from app.faithful import extract_figure_refs, query_keywords
from app.utils import load_config

_MD_IMAGE_RE = re.compile(r"!\[[^\]]*\]\(([^)\s]+)\)")
_PATH_HINT_RE = re.compile(
    r"(?i)(?:assets/images/|static/images/|okf-bundle/)[^\s)\"']+\.(?:png|jpe?g|webp|gif)"
)
_FIGURE_ASK_RE = re.compile(
    r"(?i)\b(figure|fig\.?|diagram|screenshot|photo|picture|image|illustration|chart)\b"
)
_WEAK_IMAGE_TOKENS = frozenset(
    {
        "fig",
        "figure",
        "figures",
        "image",
        "images",
        "img",
        "png",
        "jpg",
        "jpeg",
        "diagram",
        "photo",
        "picture",
        "page",
        "assets",
        "illustration",
        "chart",
        "screenshot",
    }
)


def _norm_path(path: str) -> str:
    p = (path or "").strip().replace("\\", "/").lstrip("./")
    # Faithful markdown encodes parentheses in filenames
    return p.replace("%28", "(").replace("%29", ")")


def _basename(path: str) -> str:
    return Path(_norm_path(path)).name.lower()


def _as_id_set(values: Any) -> set[str]:
    if not values:
        return set()
    if isinstance(values, str):
        return {values.strip()} if values.strip() else set()
    out: set[str] = set()
    for v in values:
        s = str(v or "").strip()
        if s:
            out.add(s)
    return out


def _image_text_blob(img: dict[str, Any]) -> str:
    # Do NOT include filename stems — paths like *_fig1.png create false "fig" hits.
    parts = [
        str(img.get("figure_label") or ""),
        str(img.get("caption") or ""),
        str(img.get("image_description") or ""),
        str(img.get("title") or ""),
        str(img.get("ocr_text") or ""),
        str(img.get("section") or ""),
    ]
    return " ".join(parts).lower()


def _figure_labels_in_text(*texts: str) -> set[str]:
    labels: set[str] = set()
    for text in texts:
        for lab in extract_figure_refs(text or ""):
            labels.add(lab)
            # Also accept bare "1.10" style without requiring Fig. prefix later
            labels.add(lab.lower())
    return labels


def _paths_referenced_in_answer(answer: str) -> set[str]:
    found: set[str] = set()
    for m in _MD_IMAGE_RE.finditer(answer or ""):
        p = _norm_path(m.group(1))
        if p:
            found.add(p)
            found.add(_basename(p))
    for m in _PATH_HINT_RE.finditer(answer or ""):
        p = _norm_path(m.group(0))
        if p:
            found.add(p)
            found.add(_basename(p))
    return found


def _label_matches(img: dict[str, Any], wanted: set[str]) -> bool:
    if not wanted:
        return False
    label = str(img.get("figure_label") or "").strip()
    if not label:
        return False
    variants = {
        label,
        label.lower(),
        label.lstrip("0"),
        re.sub(r"(?i)^fig(?:ure)?\.?\s*", "", label).strip(),
    }
    return any(v and v in wanted for v in variants)


def _keyword_overlap_score(query: str, blob: str) -> float:
    if not query or not blob:
        return 0.0
    kws = query_keywords(query)
    if not kws:
        return 0.0
    score = 0.0
    for kw in kws:
        if len(kw) < 3 or kw in _WEAK_IMAGE_TOKENS:
            continue
        # Numeric figure ids alone are handled by label matching
        if re.fullmatch(r"\d+(?:\.\d+)*", kw):
            continue
        if kw in blob:
            score += 1.0 if len(kw) < 6 else 1.5
    return score


def _hit_pages(text_hits: list[dict[str, Any]]) -> set[tuple[str, int]]:
    pages: set[tuple[str, int]] = set()
    for h in text_hits:
        source = str(h.get("source") or "").strip()
        page = int(h.get("page") or 0)
        if source and page > 0:
            pages.add((source, page))
    return pages


def _associated_image_ids(text_hits: list[dict[str, Any]]) -> set[str]:
    ids: set[str] = set()
    for h in text_hits:
        ids |= _as_id_set(h.get("associated_image_ids"))
        related = h.get("related")
        ids |= _as_id_set(related)
    return ids


def _table_pages(tables: list[dict[str, Any]] | None) -> set[tuple[str, int]]:
    pages: set[tuple[str, int]] = set()
    for t in tables or []:
        source = str(t.get("source") or "").strip()
        page = int(t.get("page") or 0)
        if source and page > 0:
            pages.add((source, page))
    return pages


def score_image_relevance(
    img: dict[str, Any],
    *,
    query: str,
    text_hits: list[dict[str, Any]],
    answer: str = "",
    tables: list[dict[str, Any]] | None = None,
    figure_labels: set[str] | None = None,
    answer_paths: set[str] | None = None,
) -> float:
    """Return relevance score; <=0 means do not display."""
    ip = _norm_path(str(img.get("image_path") or ""))
    if not ip:
        return 0.0
    if img.get("excluded") is True:
        return 0.0
    role = str(img.get("image_role") or "").lower()
    if role in {"header_footer", "header", "footer", "watermark"}:
        return 0.0

    source = str(img.get("source") or "").strip()
    page = int(img.get("page") or 0)
    hit_pages = _hit_pages(text_hits)
    if not hit_pages:
        return 0.0

    allowed_sources = {s for s, _ in hit_pages}
    if source and source not in allowed_sources:
        return 0.0

    on_evidence_page = (source, page) in hit_pages
    # Prefer figure numbers named in the question/answer; body refs alone are weak.
    qa_labels = figure_labels if figure_labels is not None else _figure_labels_in_text(
        query, answer
    )
    paths = answer_paths if answer_paths is not None else _paths_referenced_in_answer(answer)
    blob = _image_text_blob(img)
    score = 0.0

    # Hard positive: answer explicitly embedded / cited this image
    if ip in paths or _basename(ip) in paths:
        score += 8.0

    img_label = str(img.get("figure_label") or "").strip()
    label_hit_qa = _label_matches(img, qa_labels)
    if label_hit_qa:
        score += 6.0
        if on_evidence_page:
            score += 1.0
    elif qa_labels and img_label and not label_hit_qa:
        # Ask/answer named a different figure — do not keep this one.
        return 0.0

    # Association from the same evidence chunk (page-linked ids / paths)
    assoc = _associated_image_ids(text_hits)
    img_ids = {
        str(img.get("occurrence_id") or "").strip(),
        str(img.get("global_image_asset_id") or "").strip(),
        str(img.get("chunk_id") or "").strip(),
        ip,
        _basename(ip),
    }
    img_ids = {x for x in img_ids if x}
    if assoc and img_ids & assoc:
        # Association alone is weak (often whole-page); needs another signal
        score += 0.5

    # Caption / OCR / title overlap with the question (place/animal names, etc.)
    overlap = _keyword_overlap_score(query, blob)
    if overlap >= 2.0:
        score += min(4.0, overlap)
    elif overlap >= 1.0 and on_evidence_page:
        # Same-page + distinctive keyword is enough (e.g. Kaziranga / rhino)
        score += 2.0 if overlap >= 1.5 else 1.25
    elif overlap >= 1.0 and _FIGURE_ASK_RE.search(query or ""):
        score += 1.5

    # Co-located with a table that is itself part of the answer evidence
    table_pages = _table_pages(tables)
    if on_evidence_page and (source, page) in table_pages:
        if re.search(r"(?i)\btable\b", query or "") or labels:
            score += 2.0
        elif overlap >= 1.0:
            score += 1.0

    # Same page as evidence is necessary but not sufficient by itself.
    # Drop pure page-neighbor / chapter dumps with no semantic link.
    if score <= 0:
        return 0.0
    if not on_evidence_page and score < 6.0:
        # Off-page only allowed when answer explicitly cites the image or a
        # strong figure-label match exists.
        return 0.0
    return score


def select_relevant_images(
    images: list[dict[str, Any]],
    *,
    query: str,
    text_hits: list[dict[str, Any]],
    answer: str = "",
    tables: list[dict[str, Any]] | None = None,
    max_images: int | None = None,
) -> list[dict[str, Any]]:
    """
    Keep only images that are demonstrably relevant. Empty is a valid outcome.
    """
    cfg = load_config()
    if not images:
        return []
    if not bool(cfg.get("require_image_relevance", True)):
        limit = int(max_images if max_images is not None else cfg.get("max_images_per_answer", 4))
        return list(images)[: max(0, limit)]

    # No evidence / refusal → never attach decorative chapter figures
    if not text_hits:
        return []
    if answer and "not found in approved okf bundle" in answer.lower():
        return []

    limit = int(max_images if max_images is not None else cfg.get("max_images_per_answer", 4))
    min_score = float(cfg.get("image_relevance_min_score", 1.0))
    if limit <= 0:
        return []

    paths = _paths_referenced_in_answer(answer)

    scored: list[tuple[float, dict[str, Any]]] = []
    seen: set[str] = set()
    for img in images:
        ip = _norm_path(str(img.get("image_path") or ""))
        if not ip or ip in seen:
            continue
        sc = score_image_relevance(
            img,
            query=query,
            text_hits=text_hits,
            answer=answer,
            tables=tables,
            figure_labels=None,
            answer_paths=paths,
        )
        if sc < min_score:
            continue
        seen.add(ip)
        scored.append((sc, img))

    scored.sort(
        key=lambda pair: (
            -pair[0],
            abs(int(pair[1].get("page") or 0) - int(text_hits[0].get("page") or 0)),
            str(pair[1].get("image_path") or ""),
        )
    )
    return [img for _, img in scored[:limit]]


def select_relevant_tables(
    tables: list[dict[str, Any]],
    *,
    query: str,
    text_hits: list[dict[str, Any]],
    max_tables: int = 4,
) -> list[dict[str, Any]]:
    """Keep tables only when they sit on evidence pages and are actually needed."""
    if not tables or max_tables <= 0:
        return []
    hit_pages = _hit_pages(text_hits)
    if not hit_pages:
        return []

    wants_table = bool(
        re.search(r"(?i)\b(table|tabular|chart|row|column|cells?)\b", query or "")
    )
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for t in tables:
        source = str(t.get("source") or "").strip()
        page = int(t.get("page") or 0)
        key = str(t.get("asset_path") or t.get("table_id") or f"{source}:{page}:{t.get('markdown') or ''}")[
            :180
        ]
        if key in seen:
            continue
        if (source, page) not in hit_pages:
            continue
        # Always allow when query asks for a table, or the hit itself is a table chunk
        hit_is_table = any(
            str(h.get("type") or h.get("chunk_type") or "").lower() == "table"
            and str(h.get("source") or "") == source
            and int(h.get("page") or 0) == page
            for h in text_hits
        )
        body_has_table = any(
            "|" in str(h.get("body") or "")
            and str(h.get("source") or "") == source
            and int(h.get("page") or 0) == page
            for h in text_hits
        )
        if wants_table or hit_is_table or body_has_table:
            seen.add(key)
            out.append(t)
        if len(out) >= max_tables:
            break
    return out
