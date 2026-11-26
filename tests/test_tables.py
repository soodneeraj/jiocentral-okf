"""Unit tests for structured table extraction helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.chunking import associate_tables_to_chunks, chunk_table_markdown, pack_paragraphs
from app.retrieval import QueryIntent, classify_intent
from app.tables import (
    build_table_record,
    document_tables_dir,
    link_continued_tables,
    persist_table_asset,
    rows_to_html,
    rows_to_markdown,
    searchable_table_text,
    table_presentation,
)


def test_rows_to_markdown_and_html():
    headers = ["Name", "Qty"]
    rows = [["Alpha", "2"], ["Beta", "3"]]
    md = rows_to_markdown(headers, rows)
    assert "| Name | Qty |" in md
    assert "Alpha" in md
    html = rows_to_html(headers, rows, caption="demo")
    assert "<table" in html and "<th>Name</th>" in html and "Alpha" in html


def test_build_and_persist_table(tmp_path, monkeypatch):
    from app import tables as tables_mod
    from app import utils as utils_mod

    monkeypatch.setattr(utils_mod, "tables_dir", lambda: tmp_path)
    monkeypatch.setattr(tables_mod, "tables_dir", lambda: tmp_path)

    rec = build_table_record(
        doc_name="DemoDoc",
        source="DemoDoc.pdf",
        page_number=2,
        table_index=0,
        raw_rows=[["Item", "Cost"], ["Widget", "10"], ["Gadget", "20"]],
    )
    assert rec["row_count"] == 2
    assert rec["column_count"] == 2
    assert rec["confidence"] in {"high", "medium"}
    path = persist_table_asset(rec, doc_name="DemoDoc")
    assert path.is_file()
    assert "page_002_table_000.json" in path.name
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["headers"] == ["Item", "Cost"]
    assert data["asset_path"].endswith("page_002_table_000.json")
    pres = table_presentation(data)
    assert pres["html"] and "Widget" in (pres["markdown"] or "")
    assert "Headers:" in searchable_table_text(data)


def test_chunk_table_and_associate():
    md = rows_to_markdown(["A", "B"], [["1", "2"], ["3", "4"]])
    drafts = chunk_table_markdown(md, page_number=5, title="T1")
    assert drafts and drafts[0].chunk_type == "table"
    text_drafts = pack_paragraphs(["nearby text"], page_number=5)
    linked = associate_tables_to_chunks(text_drafts, {5: ["tbl_x"]})
    assert linked[0].associated_table_ids == ["tbl_x"]


def test_link_continued_tables():
    a = build_table_record(
        doc_name="D",
        source="D.pdf",
        page_number=1,
        table_index=0,
        raw_rows=[["H1", "H2"], ["a", "b"]],
    )
    b = build_table_record(
        doc_name="D",
        source="D.pdf",
        page_number=2,
        table_index=0,
        raw_rows=[["H1", "H2"], ["c", "d"]],
    )
    by_page = {1: [a], 2: [b]}
    link_continued_tables(by_page)
    assert b.get("spans_pages") is True
    assert b.get("continued_from") == a.get("table_id")


def test_table_intent():
    assert classify_intent("show the revenue table for Q1") == QueryIntent.TABLE


def test_document_tables_dir(tmp_path, monkeypatch):
    from app import tables as tables_mod
    from app import utils as utils_mod

    monkeypatch.setattr(utils_mod, "tables_dir", lambda: tmp_path)
    monkeypatch.setattr(tables_mod, "tables_dir", lambda: tmp_path)
    d = document_tables_dir("My Doc (v1)")
    assert d.is_dir()
    assert "My_Doc" in d.name or "My" in d.name
