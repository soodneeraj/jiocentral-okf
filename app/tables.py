"""PDF table extraction, structured asset storage, and HTML rendering.

Extends OKF without replacing text/image pipelines. Primary extractor is
PyMuPDF ``page.find_tables()`` (pipeline). Docling tables remain supported
via ``ingest.py`` adapters that call ``persist_table_asset``.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from app.logger import get_logger
from app.utils import ensure_parent, tables_dir

logger = get_logger(__name__)


def document_tables_dir(doc_name: str) -> Path:
    """Per-document folder under assets/tables (deterministic, unique)."""
    safe = re.sub(r"[^\w.\-]+", "_", (doc_name or "doc").strip()) or "doc"
    path = tables_dir() / safe
    path.mkdir(parents=True, exist_ok=True)
    return path


def table_asset_filename(page_number: int, table_index: int) -> str:
    return f"page_{int(page_number):03d}_table_{int(table_index):03d}.json"


def make_table_id(doc_name: str, page_number: int, table_index: int, payload: str) -> str:
    digest = hashlib.sha256(payload.encode("utf-8", errors="ignore")).hexdigest()[:12]
    safe = re.sub(r"[^\w.\-]+", "_", (doc_name or "doc").strip()) or "doc"
    return f"tbl_{safe}_p{int(page_number)}_{int(table_index)}_{digest}"


def rows_to_markdown(headers: list[str], rows: list[list[str]]) -> str:
    """Build a GitHub-flavored markdown table; escape pipes in cells."""

    def _cell(v: Any) -> str:
        s = "" if v is None else str(v)
        s = s.replace("\r\n", "\n").replace("\r", "\n")
        s = s.replace("\n", "<br>").replace("|", "\\|")
        return s.strip()

    cols = max(len(headers), max((len(r) for r in rows), default=0))
    if cols <= 0:
        return ""
    hdr = list(headers) + [""] * (cols - len(headers))
    hdr = [_cell(h) or f"Col{i+1}" for i, h in enumerate(hdr[:cols])]
    lines = [
        "| " + " | ".join(hdr) + " |",
        "| " + " | ".join(["---"] * cols) + " |",
    ]
    for row in rows:
        cells = list(row) + [""] * (cols - len(row))
        lines.append("| " + " | ".join(_cell(c) for c in cells[:cols]) + " |")
    return "\n".join(lines)


def rows_to_html(headers: list[str], rows: list[list[str]], *, caption: str = "") -> str:
    """Safe-ish HTML table for Gradio / chat rendering."""

    def _esc(v: Any) -> str:
        s = "" if v is None else str(v)
        return (
            s.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
            .replace('"', "&quot;")
            .replace("\n", "<br>")
        )

    cols = max(len(headers), max((len(r) for r in rows), default=0))
    if cols <= 0:
        return ""
    hdr = list(headers) + [""] * (cols - len(headers))
    parts = ['<div class="okf-table-wrap" style="overflow-x:auto;max-width:100%">']
    parts.append('<table border="1" cellpadding="6" cellspacing="0" style="border-collapse:collapse;width:100%">')
    if caption:
        parts.append(f"<caption>{_esc(caption)}</caption>")
    parts.append("<thead><tr>")
    for i, h in enumerate(hdr[:cols]):
        parts.append(f"<th>{_esc(h) or f'Col{i+1}'}</th>")
    parts.append("</tr></thead><tbody>")
    for row in rows:
        cells = list(row) + [""] * (cols - len(row))
        parts.append("<tr>")
        for c in cells[:cols]:
            parts.append(f"<td>{_esc(c)}</td>")
        parts.append("</tr>")
    parts.append("</tbody></table></div>")
    return "".join(parts)


def _normalize_grid(raw_rows: list[list[Any]]) -> tuple[list[str], list[list[str]], str]:
    """Infer headers from first non-empty row; return confidence."""
    grid: list[list[str]] = []
    for row in raw_rows or []:
        cells = [("" if c is None else str(c)).strip() for c in (row or [])]
        if any(cells):
            grid.append(cells)
    if not grid:
        return [], [], "low"
    # Prefer first row as header when it looks like labels (non-numeric majority)
    header_candidate = grid[0]
    numericish = 0
    for c in header_candidate:
        if re.fullmatch(r"[-+]?\d+(\.\d+)?%?", c.replace(",", "")):
            numericish += 1
    if header_candidate and numericish <= max(1, len(header_candidate) // 2):
        headers = header_candidate
        body = grid[1:]
        conf = "high" if body else "medium"
    else:
        cols = max(len(r) for r in grid)
        headers = [f"Col{i+1}" for i in range(cols)]
        body = grid
        conf = "medium"
    # Pad ragged rows
    width = max(len(headers), max((len(r) for r in body), default=0))
    headers = headers + [f"Col{i+1}" for i in range(len(headers), width)]
    body = [r + [""] * (width - len(r)) for r in body]
    if width < 2 or (not body and conf != "high"):
        conf = "low"
    return headers[:width], body, conf


def build_table_record(
    *,
    doc_name: str,
    source: str,
    page_number: int,
    table_index: int,
    raw_rows: list[list[Any]],
    bbox: dict[str, float] | None = None,
    extraction_method: str = "pymupdf_find_tables",
    continued_from: str | None = None,
    spans_pages: bool = False,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    headers, rows, confidence = _normalize_grid(raw_rows)
    md = rows_to_markdown(headers, rows)
    payload = json.dumps({"h": headers, "r": rows}, ensure_ascii=False, sort_keys=True)
    table_id = make_table_id(doc_name, page_number, table_index, payload)
    rec: dict[str, Any] = {
        "table_id": table_id,
        "document_name": doc_name,
        "source": source,
        "page": int(page_number),
        "table_index": int(table_index),
        "bbox": bbox or {},
        "headers": headers,
        "rows": rows,
        "row_count": len(rows),
        "column_count": len(headers),
        "markdown": md,
        "extraction_method": extraction_method,
        "confidence": confidence,
        "spans_pages": bool(spans_pages),
        "continued_from": continued_from,
        "table_type": "structured",
    }
    if extra:
        rec.update(extra)
    return rec


def persist_table_asset(record: dict[str, Any], *, doc_name: str | None = None) -> Path:
    """Write structured JSON under assets/tables/<doc>/page_XXX_table_YYY.json."""
    name = doc_name or str(record.get("document_name") or "doc")
    page = int(record.get("page") or 0)
    idx = int(record.get("table_index") or 0)
    out = document_tables_dir(name) / table_asset_filename(page, idx)
    ensure_parent(out)
    # Relative path for OKF / API
    rel = f"assets/tables/{out.parent.name}/{out.name}".replace("\\", "/")
    record = dict(record)
    record["asset_path"] = rel
    out.write_text(json.dumps(record, indent=2, ensure_ascii=False), encoding="utf-8")
    return out


def load_table_asset(rel_or_abs: str | Path) -> dict[str, Any] | None:
    path = Path(rel_or_abs)
    if not path.is_file():
        # Try relative to bundle assets
        from app.utils import okf_bundle_dir

        cand = okf_bundle_dir() / str(rel_or_abs).replace("\\", "/")
        if cand.is_file():
            path = cand
        else:
            return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to load table asset %s: %s", path, exc)
        return None


def extract_tables_from_page(
    page: Any,
    *,
    doc_name: str,
    source: str,
    page_number: int,
) -> list[dict[str, Any]]:
    """Extract tables from a PyMuPDF page. Returns structured records (not yet persisted)."""
    out: list[dict[str, Any]] = []
    try:
        finder = page.find_tables()
    except Exception as exc:  # noqa: BLE001
        logger.debug("find_tables unavailable on page %s: %s", page_number, exc)
        return out
    tables = getattr(finder, "tables", None) or []
    for idx, tab in enumerate(tables):
        try:
            raw = tab.extract() if hasattr(tab, "extract") else None
            if not raw:
                continue
            bbox_dict: dict[str, float] = {}
            bbox = getattr(tab, "bbox", None)
            if bbox is not None:
                try:
                    bbox_dict = {
                        "x0": float(bbox[0]),
                        "y0": float(bbox[1]),
                        "x1": float(bbox[2]),
                        "y1": float(bbox[3]),
                    }
                except Exception:  # noqa: BLE001
                    bbox_dict = {}
            rec = build_table_record(
                doc_name=doc_name,
                source=source,
                page_number=page_number,
                table_index=idx,
                raw_rows=raw,
                bbox=bbox_dict,
                extraction_method="pymupdf_find_tables",
            )
            if rec["confidence"] == "low" and rec["row_count"] == 0:
                continue
            if rec["column_count"] < 2 and rec["row_count"] < 2:
                continue
            out.append(rec)
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "Skipping table %s on %s p%s: %s", idx, source, page_number, exc
            )
    return out


def link_continued_tables(page_tables: dict[int, list[dict[str, Any]]]) -> None:
    """Mark likely multi-page continuations when headers match the prior page."""
    pages = sorted(page_tables.keys())
    for i, page in enumerate(pages):
        if i == 0:
            continue
        prev = pages[i - 1]
        if page != prev + 1:
            continue
        prev_tabs = page_tables.get(prev) or []
        cur_tabs = page_tables.get(page) or []
        if not prev_tabs or not cur_tabs:
            continue
        # Compare last table of prev with first of current
        a, b = prev_tabs[-1], cur_tabs[0]
        ha = [str(x).strip().lower() for x in (a.get("headers") or [])]
        hb = [str(x).strip().lower() for x in (b.get("headers") or [])]
        if ha and ha == hb:
            b["spans_pages"] = True
            b["continued_from"] = a.get("table_id")
            a["spans_pages"] = True


def searchable_table_text(record: dict[str, Any]) -> str:
    """Flatten headers + cells for embedding / lexical index (keeps markdown too)."""
    parts: list[str] = []
    title = f"Table p{record.get('page')} #{int(record.get('table_index') or 0) + 1}"
    parts.append(title)
    headers = [str(h) for h in (record.get("headers") or []) if str(h).strip()]
    if headers:
        parts.append("Headers: " + " | ".join(headers))
    md = str(record.get("markdown") or "").strip()
    if md:
        parts.append(md)
    else:
        for row in record.get("rows") or []:
            parts.append(" | ".join("" if c is None else str(c) for c in row))
    return "\n".join(parts)


def table_presentation(record: dict[str, Any]) -> dict[str, Any]:
    """Payload for RAG/UI: markdown + html + metadata."""
    headers = list(record.get("headers") or [])
    rows = list(record.get("rows") or [])
    caption = (
        f"{record.get('source') or ''} page {record.get('page')} "
        f"table {int(record.get('table_index') or 0) + 1}"
    ).strip()
    return {
        "table_id": record.get("table_id"),
        "source": record.get("source"),
        "page": record.get("page"),
        "table_index": record.get("table_index"),
        "asset_path": record.get("asset_path"),
        "headers": headers,
        "rows": rows,
        "row_count": record.get("row_count"),
        "column_count": record.get("column_count"),
        "markdown": record.get("markdown") or rows_to_markdown(headers, rows),
        "html": rows_to_html(headers, rows, caption=caption),
        "confidence": record.get("confidence"),
        "bbox": record.get("bbox") or {},
        "spans_pages": record.get("spans_pages"),
        "continued_from": record.get("continued_from"),
    }
