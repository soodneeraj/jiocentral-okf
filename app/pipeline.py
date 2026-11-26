"""Page-aware multimodal ingestion pipeline (Phases 2–3)."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

from app.assets import pixmap_to_pil, register_image
from app.image_chrome import chrome_skip_reason
from app.chunking import (
    associate_images_to_chunks,
    associate_tables_to_chunks,
    chunk_table_markdown,
    link_chunks,
    pack_paragraphs,
)
from app.tables import (
    extract_tables_from_page,
    link_continued_tables,
    persist_table_asset,
    searchable_table_text,
)
from app.classification import (
    DocumentType,
    PageType,
    classify_document,
    classify_page,
    page_signals_from_pymupdf,
)
from app.db.models import ChunkRecord, Document
from app.db.session import get_session, init_db
from app.logger import get_logger
from app.manifest import build_completeness_report, ensure_page_rows, update_page
from app.models_registry import get_model_registry
from app.ocr import ocr_page_image
from app.okf_spec import create_index_file
from app.utils import (
    concepts_dir,
    ensure_parent,
    file_sha256,
    images_dir,
    load_config,
    okf_bundle_dir,
    source_pdfs_dir,
    tables_dir,
)

logger = get_logger(__name__)

VERSION_RE = re.compile(r"\b[Vv](\d+(?:\.\d+)?)\b")
MIN_REFERENCE_STD = 3.0


def _extract_version(filename: str) -> str:
    matches = list(VERSION_RE.finditer(filename))
    if not matches:
        return ""
    return f"V{matches[-1].group(1)}"


def _render_okf(meta: dict[str, Any], body: str) -> str:
    fm = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True).strip()
    return f"---\n{fm}\n---\n\n{body.strip()}\n"


def _grayscale_stats(img: Image.Image) -> tuple[float, float]:
    gray = img.convert("L")
    pixels = list(gray.getdata())
    if not pixels:
        return 0.0, 0.0
    mean = sum(pixels) / len(pixels)
    std = (sum((p - mean) ** 2 for p in pixels) / len(pixels)) ** 0.5
    return mean, std


def _grayscale_std(img: Image.Image) -> float:
    return _grayscale_stats(img)[1]


def is_blank_image(img: Image.Image, *, max_std: float = 5.0) -> bool:
    """True for empty/near-empty XObjects (blank plates, rules, spacer pixels)."""
    if img is None:
        return True
    w, h = img.size
    if w < 24 or h < 24:
        return True
    mean, std = _grayscale_stats(img)
    if std < max_std:
        return True
    if mean >= 250.0 or mean <= 5.0:
        return True
    # Almost entirely white page plate
    gray = img.convert("L")
    pixels = list(gray.getdata())
    near_white = sum(1 for p in pixels if p >= 248) / max(1, len(pixels))
    if near_white >= 0.985:
        return True
    return False


def _dhash(img: Image.Image) -> int:
    gray = img.convert("L").resize((9, 8), Image.Resampling.LANCZOS)
    pixels = list(gray.getdata())
    bits = 0
    for row in range(8):
        for col in range(8):
            bits = (bits << 1) | (1 if pixels[row * 9 + col] > pixels[row * 9 + col + 1] else 0)
    return bits


def _hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


class PageAwareIngestor:
    """Process every page; write manifests, asset registry, OKF, and chunk rows."""

    def __init__(self) -> None:
        self.cfg = load_config()
        self._reference_hashes: list[int] = []
        self._load_reference_hashes()
        init_db()

    def _load_reference_hashes(self) -> None:
        ref_dir = Path(__file__).resolve().parent / "reference_images"
        if not ref_dir.is_dir():
            return
        for path in sorted(ref_dir.glob("*")):
            if path.suffix.lower() not in {".png", ".jpg", ".jpeg", ".webp"}:
                continue
            try:
                img = Image.open(path)
                if _grayscale_std(img) < MIN_REFERENCE_STD:
                    continue
                self._reference_hashes.append(_dhash(img))
            except Exception as exc:  # noqa: BLE001
                logger.warning("Reference image load failed %s: %s", path, exc)

    def _skip_reason(
        self,
        img: Image.Image,
        *,
        bbox: dict[str, Any] | None = None,
        page_width: float = 0.0,
        page_height: float = 0.0,
        is_cross_page_repeat: bool = False,
        is_duplicate_hash: bool = False,
    ) -> str | None:
        # Non-negotiable: headers/footers/decorative chrome never enter OKF
        band = float(self.cfg.get("header_footer_band_ratio", 0.18))
        chrome = chrome_skip_reason(
            img,
            bbox=bbox,
            page_width=page_width,
            page_height=page_height,
            band_ratio=max(0.12, band),
            is_cross_page_repeat=is_cross_page_repeat,
            is_duplicate_hash=is_duplicate_hash,
        )
        if chrome:
            return chrome
        if self.cfg.get("low_info_filter_enabled", True):
            max_std = float(self.cfg.get("low_info_max_std", 5.0))
            if is_blank_image(img, max_std=max_std):
                return "blank"
        if self.cfg.get("brand_image_filter_enabled", True) and self._reference_hashes:
            max_ham = int(self.cfg.get("brand_image_max_hamming", 10))
            h = _dhash(img)
            for ref_h in self._reference_hashes:
                if _hamming(h, ref_h) <= max_ham:
                    return "brand"
        return None

    def _render_page(self, page: Any) -> Image.Image:
        dpi = int(self.cfg.get("page_render_dpi", 150))
        zoom = dpi / 72.0
        import fitz

        pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
        return Image.frombytes("RGB", (pix.width, pix.height), pix.samples)

    def ingest_pdf(self, pdf_path: Path | str, *, force: bool = False) -> dict[str, Any]:
        import fitz

        pdf_path = Path(pdf_path)
        checksum = file_sha256(pdf_path)
        pdf_name = pdf_path.name
        doc_name = pdf_path.stem
        version = _extract_version(pdf_name)
        registry = get_model_registry()

        with get_session() as session:
            existing = (
                session.query(Document)
                .filter_by(file_checksum=checksum)
                .order_by(Document.upload_timestamp.desc())
                .first()
            )
            if existing and existing.processing_status == "completed" and not force:
                logger.info("Duplicate checksum — skipping reprocessing: %s", pdf_name)
                return {
                    "document_id": existing.id,
                    "skipped": True,
                    "reason": "checksum_duplicate",
                    "report": existing.reports[-1].summary if existing.reports else None,
                }

            document = Document(
                name=doc_name,
                original_filename=pdf_name,
                file_checksum=checksum,
                file_size=pdf_path.stat().st_size,
                document_version=version,
                storage_path=str(pdf_path),
                processing_status="processing",
                access_scope=str(self.cfg.get("default_access_scope", "internal")),
                model_versions={
                    "embedding": registry.specs()["embedding"].name,
                    "vision": registry.specs()["vision"].name,
                    "ocr": registry.specs()["ocr"].name,
                },
            )
            session.add(document)
            session.flush()

            pdf = fitz.open(pdf_path)
            try:
                page_count = len(pdf)
                ensure_page_rows(session, document, page_count)
                out_dir = concepts_dir() / doc_name
                if force and out_dir.exists():
                    import shutil

                    shutil.rmtree(out_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                images_dir().mkdir(parents=True, exist_ok=True)
                tables_dir().mkdir(parents=True, exist_ok=True)

                page_types: list[PageType] = []
                page_image_occ_ids: dict[int, list[str]] = {}
                page_table_ids: dict[int, list[str]] = {}
                tables_by_page: dict[int, list[dict[str, Any]]] = {}
                hash_pages: dict[str, set[int]] = {}
                # Pass 1: classify + collect image hashes for HF detection
                page_meta: list[dict[str, Any]] = []
                for idx in range(page_count):
                    page = pdf[idx]
                    page_no = idx + 1
                    signals = page_signals_from_pymupdf(page, page_no)
                    ptype = classify_page(signals)
                    page_types.append(ptype)
                    update_page(
                        session,
                        document.id,
                        page_no,
                        page_type=ptype.value,
                        text_extraction_status="pending",
                        ocr_status="pending",
                        image_extraction_status="pending",
                    )
                    page_meta.append({"signals": signals, "ptype": ptype, "page": page})

                document.document_type = classify_document(page_types).value

                # Non-negotiable: HF/chrome filters are always enforced
                band = float(self.cfg.get("header_footer_band_ratio", 0.18))
                hf_enabled = True
                min_pages = int(self.cfg.get("header_footer_min_pages", 2))
                index_hf = False
                drop_dupes = True
                skip_blank_renders = bool(self.cfg.get("skip_blank_page_renders", True))

                # Collect all images first for cross-page HF / duplicate detection
                candidates_by_page: dict[int, list[dict[str, Any]]] = {}
                hash_counts: dict[str, int] = {}
                for idx in range(page_count):
                    page = pdf[idx]
                    page_no = idx + 1
                    page_h = float(page.rect.height) or 1.0
                    cands: list[dict[str, Any]] = []
                    for img_idx, img_info in enumerate(page.get_images(full=True) or []):
                        try:
                            xref = img_info[0]
                            pix = fitz.Pixmap(pdf, xref)
                            img = pixmap_to_pil(pix)
                            reason = self._skip_reason(img)
                            if reason in {"blank", "brand"}:
                                continue
                            in_band = False
                            bbox = {}
                            try:
                                rects = page.get_image_rects(xref)
                                for r in rects:
                                    bbox = {
                                        "x0": r.x0,
                                        "y0": r.y0,
                                        "x1": r.x1,
                                        "y1": r.y1,
                                    }
                                    if r.y1 <= page_h * band or r.y0 >= page_h * (1.0 - band):
                                        in_band = True
                                        break
                            except Exception:  # noqa: BLE001
                                pass
                            ph = f"{_dhash(img):016x}"
                            hash_pages.setdefault(ph, set()).add(page_no)
                            hash_counts[ph] = hash_counts.get(ph, 0) + 1
                            cands.append(
                                {
                                    "img": img,
                                    "img_idx": img_idx,
                                    "phash": ph,
                                    "in_band": in_band,
                                    "bbox": bbox,
                                }
                            )
                        except Exception as exc:  # noqa: BLE001
                            logger.warning(
                                "Image extract fail %s p%s #%s: %s",
                                pdf_name,
                                page_no,
                                img_idx,
                                exc,
                            )
                    candidates_by_page[page_no] = cands

                # Strict: repeated across pages ⇒ header/footer/watermark — never upload
                hf_hashes = {
                    h
                    for h, pages in hash_pages.items()
                    if hf_enabled and len(pages) >= min_pages
                }
                # Strict: any duplicate hash in the PDF ⇒ upload none of those copies
                dup_hashes = {
                    h for h, count in hash_counts.items() if drop_dupes and count > 1
                }
                banned_hashes = hf_hashes | dup_hashes
                logger.info(
                    "Image ban list for %s: repeated_pages=%d duplicates=%d total_banned=%d",
                    pdf_name,
                    len(hf_hashes),
                    len(dup_hashes),
                    len(banned_hashes),
                )

                all_chunk_ids: list[str] = []

                # Pass 2: per-page processing — never skip a page silently
                for idx in range(page_count):
                    page = pdf[idx]
                    page_no = idx + 1
                    ptype = page_types[idx]
                    content_count = 0
                    errors: list[str] = []
                    try:
                        # Prefer formatting-preserving extract (bold/italic/underline)
                        try:
                            from app.rich_text import page_dict_to_markdown

                            text = (page_dict_to_markdown(page) or "").strip()
                        except Exception:  # noqa: BLE001
                            text = (page.get_text("text") or "").strip()
                        chunks_for_page = []

                        # Text extraction
                        if text and len(text) >= 3:
                            paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
                            chunks_for_page = pack_paragraphs(
                                paras or [text],
                                page_number=page_no,
                                section_heading="",
                                max_chars=1500,
                            )
                            update_page(
                                session,
                                document.id,
                                page_no,
                                text_extraction_status="ok",
                            )
                        else:
                            update_page(
                                session,
                                document.id,
                                page_no,
                                text_extraction_status="empty",
                            )

                        # OCR / page render for scanned or image-only
                        ocr_text = ""
                        page_cands = candidates_by_page.get(page_no, [])
                        page_has_objects = bool(page_cands) or bool((text or "").strip())
                        if ptype in {PageType.SCANNED, PageType.IMAGE, PageType.EMPTY} or (
                            ptype == PageType.TEXT_IMAGE and len(text) < 40
                        ):
                            try:
                                rendered = self._render_page(page)
                                page_blank = skip_blank_renders and is_blank_image(
                                    rendered,
                                    max_std=float(self.cfg.get("low_info_max_std", 5.0)),
                                )
                                if page_blank and not page_has_objects:
                                    update_page(
                                        session,
                                        document.id,
                                        page_no,
                                        ocr_status="empty",
                                        image_extraction_status="skipped_blank",
                                    )
                                    logger.info(
                                        "Skipping blank page render %s p%s (no objects)",
                                        pdf_name,
                                        page_no,
                                    )
                                else:
                                    ocr = ocr_page_image(rendered)
                                    ocr_text = ocr.text
                                    if ocr_text:
                                        ocr_chunks = pack_paragraphs(
                                            [ocr_text],
                                            page_number=page_no,
                                            section_heading="OCR",
                                            chunk_type="ocr",
                                            max_chars=2000,
                                        )
                                        chunks_for_page.extend(ocr_chunks)
                                        asset, occ, _ = register_image(
                                            session,
                                            image=rendered,
                                            document_id=document.id,
                                            page_number=page_no,
                                            image_role="page_scan",
                                            indexable=True,
                                            caption=f"Page {page_no} scan",
                                            ocr_text=ocr_text,
                                        )
                                        page_image_occ_ids.setdefault(page_no, []).append(occ.id)
                                        content_count += 1
                                        update_page(
                                            session,
                                            document.id,
                                            page_no,
                                            ocr_status="ok"
                                            if ocr.confidence >= 0.4
                                            else "low_confidence",
                                        )
                                    elif not page_blank:
                                        asset, occ, _ = register_image(
                                            session,
                                            image=rendered,
                                            document_id=document.id,
                                            page_number=page_no,
                                            image_role="page_render",
                                            indexable=True,
                                            caption=f"Page {page_no} render",
                                        )
                                        page_image_occ_ids.setdefault(page_no, []).append(occ.id)
                                        content_count += 1
                                        update_page(
                                            session,
                                            document.id,
                                            page_no,
                                            ocr_status="empty",
                                        )
                                    else:
                                        update_page(
                                            session,
                                            document.id,
                                            page_no,
                                            ocr_status="empty",
                                        )
                            except Exception as exc:  # noqa: BLE001
                                errors.append(f"ocr:{exc}")
                                update_page(
                                    session,
                                    document.id,
                                    page_no,
                                    ocr_status="failed",
                                    error=str(exc),
                                )
                        else:
                            update_page(
                                session,
                                document.id,
                                page_no,
                                ocr_status="n/a",
                            )

                        # Embedded images — non-negotiable: never upload HF / chrome / blanks
                        page_w = float(page.rect.width) or 1.0
                        page_h = float(page.rect.height) or 1.0
                        for cand in candidates_by_page.get(page_no, []):
                            ph = cand["phash"]
                            is_repeat = ph in hf_hashes
                            is_dup = ph in dup_hashes
                            reason = self._skip_reason(
                                cand["img"],
                                bbox=cand.get("bbox") or {},
                                page_width=page_w,
                                page_height=page_h,
                                is_cross_page_repeat=is_repeat,
                                is_duplicate_hash=is_dup,
                            )
                            if reason in {
                                "blank",
                                "brand",
                                "header_footer",
                            }:
                                continue
                            if ph in banned_hashes and not index_hf:
                                continue
                            role = "content"
                            try:
                                asset, occ, created = register_image(
                                    session,
                                    image=cand["img"],
                                    document_id=document.id,
                                    page_number=page_no,
                                    image_role=role,
                                    indexable=True,
                                    caption="",
                                    bbox=cand.get("bbox") or {},
                                )
                                page_image_occ_ids.setdefault(page_no, []).append(occ.id)
                                content_count += 1
                                conv = images_dir() / f"{doc_name}_p{page_no}_fig{cand['img_idx']}.png"
                                cand["img"].save(conv, format="PNG")
                                rel = f"assets/images/{conv.name}"
                                body = (
                                    f"# Figure p{page_no} fig{cand['img_idx']} - {doc_name}\n\n"
                                    f"![{conv.name}]({rel})\n\n"
                                    f"Caption: [NEEDS_CAPTION]\n\n"
                                    f"Asset: `{asset.id}` occurrence: `{occ.id}`\n"
                                    f"Page mapping: source=`{pdf_name}` page=`{page_no}`\n"
                                )
                                meta = {
                                    "type": "figure",
                                    "title": f"Figure p{page_no} fig{cand['img_idx']} - {doc_name}",
                                    "source": pdf_name,
                                    "source_loc": f"page:{page_no}",
                                    "tags": ["figure", doc_name, f"page-{page_no}", role],
                                    "business_unit": "general",
                                    "owner": "system",
                                    "related": [],
                                    "created": "",
                                    "confidentiality": "internal",
                                    "version": version,
                                    "section": "",
                                    "image_path": rel,
                                    "excluded": False,
                                    "image_role": role,
                                    "page": page_no,
                                    "global_image_asset_id": asset.id,
                                    "occurrence_id": occ.id,
                                    "content_hash": asset.content_hash,
                                }
                                from datetime import date

                                meta["created"] = str(date.today())
                                fig_path = out_dir / f"figure_p{page_no}_{cand['img_idx']}.md"
                                ensure_parent(fig_path)
                                fig_path.write_text(_render_okf(meta, body), encoding="utf-8")
                            except Exception as exc:  # noqa: BLE001
                                errors.append(f"image:{exc}")

                        # Tables — extend pipeline; never fail the whole page on extract errors
                        table_status = "empty"
                        try:
                            page_tables = extract_tables_from_page(
                                page,
                                doc_name=doc_name,
                                source=pdf_name,
                                page_number=page_no,
                            )
                            tables_by_page[page_no] = page_tables
                            for trec in page_tables:
                                path = persist_table_asset(trec, doc_name=doc_name)
                                rel = str(trec.get("asset_path") or "")
                                tid = str(trec.get("table_id") or "")
                                page_table_ids.setdefault(page_no, []).append(tid)
                                md = str(trec.get("markdown") or "")
                                title = (
                                    f"Table p{page_no} "
                                    f"#{int(trec.get('table_index') or 0) + 1} - {doc_name}"
                                )
                                search_body = searchable_table_text(trec)
                                table_chunks = chunk_table_markdown(
                                    md or search_body,
                                    page_number=page_no,
                                    title=title,
                                    max_chars=3000,
                                )
                                for tc in table_chunks:
                                    tc.associated_table_ids = [tid]
                                    tc.source_coordinates = {
                                        "table_id": tid,
                                        "asset_path": rel,
                                        "bbox": trec.get("bbox") or {},
                                        "row_count": trec.get("row_count"),
                                        "column_count": trec.get("column_count"),
                                        "confidence": trec.get("confidence"),
                                    }
                                chunks_for_page.extend(table_chunks)
                                content_count += 1
                                body = (
                                    f"# {title}\n\n"
                                    f"{md}\n\n"
                                    f"## Machine Readable\n\n"
                                    f"JSON asset: `{rel}`\n"
                                    f"table_id: `{tid}`\n"
                                    f"Page mapping: source=`{pdf_name}` page=`{page_no}`\n"
                                )
                                meta = {
                                    "type": "table",
                                    "title": title,
                                    "source": pdf_name,
                                    "source_loc": f"page:{page_no}",
                                    "tags": ["table", doc_name, f"page-{page_no}"],
                                    "business_unit": "general",
                                    "owner": "system",
                                    "related": [],
                                    "created": "",
                                    "confidentiality": "internal",
                                    "version": version,
                                    "section": "",
                                    "table_id": tid,
                                    "table_path": rel,
                                    "page": page_no,
                                    "row_count": trec.get("row_count"),
                                    "column_count": trec.get("column_count"),
                                }
                                from datetime import date

                                meta["created"] = str(date.today())
                                tbl_path = (
                                    out_dir
                                    / f"table_p{page_no}_{int(trec.get('table_index') or 0)}.md"
                                )
                                ensure_parent(tbl_path)
                                tbl_path.write_text(_render_okf(meta, body), encoding="utf-8")
                            table_status = "ok" if page_tables else "empty"
                        except Exception as exc:  # noqa: BLE001
                            errors.append(f"table:{exc}")
                            table_status = "failed"
                            logger.warning(
                                "Table extraction failed %s p%s: %s", pdf_name, page_no, exc
                            )

                        update_page(
                            session,
                            document.id,
                            page_no,
                            image_extraction_status="ok",
                            duplicate_detection_status="ok",
                            table_extraction_status=table_status,
                            diagram_analysis_status="n/a",
                        )

                        # Associate images/tables and persist chunks
                        chunks_for_page = associate_images_to_chunks(
                            chunks_for_page, page_image_occ_ids
                        )
                        chunks_for_page = associate_tables_to_chunks(
                            chunks_for_page, page_table_ids
                        )
                        page_chunk_ids: list[str] = []
                        for draft in chunks_for_page:
                            # Skip repetitive short headers (simple heuristic)
                            if draft.chunk_type == "text" and len(draft.text) < 40:
                                # still record but mark non-indexable if looks like page number only
                                if re.fullmatch(r"\d+", draft.text.strip()):
                                    continue
                            rec = ChunkRecord(
                                document_id=document.id,
                                page_number=draft.page_number,
                                section_heading=draft.section_heading,
                                parent_section=draft.parent_section,
                                chunk_type=draft.chunk_type,
                                chunk_text=draft.text[:12000],
                                content_hash=draft.content_hash,
                                associated_image_ids=draft.associated_image_ids,
                                associated_table_ids=draft.associated_table_ids,
                                source_coordinates=draft.source_coordinates,
                                indexable=True,
                            )
                            session.add(rec)
                            session.flush()
                            page_chunk_ids.append(rec.id)
                            all_chunk_ids.append(rec.id)
                            content_count += 1

                            # OKF text concept
                            text_hash = draft.content_hash[:10]
                            body = draft.text[:8000]
                            if len(body.strip()) <= 20:
                                body = body + f"\n\n(Extracted from {pdf_name}, page {page_no})"
                            is_table_chunk = draft.chunk_type == "table"
                            meta = {
                                "type": "table" if is_table_chunk else "document",
                                "title": (
                                    draft.section_heading
                                    or body.replace("\n", " ").strip()[:80]
                                ),
                                "source": pdf_name,
                                "source_loc": f"page:{page_no}",
                                "tags": [
                                    "table" if is_table_chunk else "text",
                                    draft.chunk_type,
                                    doc_name,
                                    f"page-{page_no}",
                                ],
                                "business_unit": "general",
                                "owner": "system",
                                "related": list(draft.associated_image_ids or [])
                                + list(draft.associated_table_ids or []),
                                "created": "",
                                "confidentiality": "internal",
                                "version": version,
                                "section": draft.section_heading,
                                "chunk_id": rec.id,
                                "document_id": document.id,
                                "content_hash": draft.content_hash,
                            }
                            coords = draft.source_coordinates or {}
                            if is_table_chunk:
                                meta["table_id"] = coords.get("table_id")
                                meta["table_path"] = coords.get("asset_path")
                                meta["page"] = page_no
                            from datetime import date

                            meta["created"] = str(date.today())
                            prefix = "table" if is_table_chunk else "text"
                            okf_path = out_dir / f"{prefix}_p{page_no}_{text_hash}.md"
                            ensure_parent(okf_path)
                            okf_path.write_text(_render_okf(meta, body), encoding="utf-8")
                            rec.okf_path = str(okf_path.relative_to(okf_bundle_dir())).replace("\\", "/")

                        # Link prev/next
                        for (prev_id, next_id), cid in zip(
                            link_chunks(page_chunk_ids), page_chunk_ids
                        ):
                            row = session.get(ChunkRecord, cid)
                            if row:
                                row.previous_chunk_id = prev_id
                                row.next_chunk_id = next_id

                        update_page(
                            session,
                            document.id,
                            page_no,
                            chunking_status="ok" if page_chunk_ids or content_count else "empty",
                            extracted_content_count=content_count,
                        )

                        # Outcome
                        if errors and content_count == 0:
                            outcome = "failed"
                        elif content_count == 0:
                            outcome = "empty"
                        elif ocr_text and not text:
                            outcome = "ocr_ok"
                        elif page_image_occ_ids.get(page_no) and not text:
                            outcome = "image_ok"
                        else:
                            outcome = "text_ok"
                        update_page(
                            session,
                            document.id,
                            page_no,
                            outcome=outcome,
                            error="; ".join(errors) if errors else None,
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("Page %s failed for %s", page_no, pdf_name)
                        update_page(
                            session,
                            document.id,
                            page_no,
                            outcome="failed",
                            error=str(exc),
                        )

                # Multi-page table continuity (header match across adjacent pages)
                try:
                    link_continued_tables(tables_by_page)
                    for _p, trecs in tables_by_page.items():
                        for trec in trecs:
                            if trec.get("spans_pages") or trec.get("continued_from"):
                                persist_table_asset(trec, doc_name=doc_name)
                except Exception as exc:  # noqa: BLE001
                    logger.warning("Table continuity linking failed for %s: %s", pdf_name, exc)

                report = build_completeness_report(session, document)
                create_index_file(okf_bundle_dir())
                logger.info(
                    "Pipeline ingest %s complete=%s pages=%s type=%s tables=%s",
                    pdf_name,
                    report.get("complete"),
                    page_count,
                    document.document_type,
                    sum(len(v) for v in tables_by_page.values()),
                )
                return {
                    "document_id": document.id,
                    "skipped": False,
                    "report": report,
                    "document_type": document.document_type,
                    "chunks": len(all_chunk_ids),
                }
            finally:
                pdf.close()

    def ingest_all(self, *, force: bool = False) -> dict[str, Any]:
        src = source_pdfs_dir()
        src.mkdir(parents=True, exist_ok=True)
        pdfs = sorted(src.glob("*.pdf"))
        results = []
        for pdf in pdfs:
            try:
                results.append(self.ingest_pdf(pdf, force=force))
            except Exception as exc:  # noqa: BLE001
                logger.error("Failed ingest %s: %s", pdf.name, exc)
                results.append({"file": pdf.name, "error": str(exc)})
        return {"processed": len(results), "results": results}
