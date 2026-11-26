"""Relevance gating: images only when linked to query/page/figure/table."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.image_relevance import select_relevant_images, select_relevant_tables


def _hit(source: str, page: int, body: str = "", **extra):
    row = {"source": source, "page": page, "body": body, "type": "text"}
    row.update(extra)
    return row


def test_same_page_alone_is_not_enough():
    hits = [_hit("Book.pdf", 12, "The narrator arrives in the city.")]
    images = [
        {
            "source": "Book.pdf",
            "page": 12,
            "image_path": "assets/images/Book_p12_fig0.png",
            "caption": "Decorative banner",
            "figure_label": "",
        }
    ]
    assert select_relevant_images(images, query="Who is the narrator?", text_hits=hits) == []


def test_figure_label_in_query_keeps_image():
    hits = [_hit("Book.pdf", 25, "See Fig. 1.10 for the dialog box.")]
    images = [
        {
            "source": "Book.pdf",
            "page": 25,
            "image_path": "assets/images/Book_p25_fig0.png",
            "caption": "Insert Chart dialog",
            "figure_label": "1.10",
        },
        {
            "source": "Book.pdf",
            "page": 25,
            "image_path": "assets/images/Book_p25_fig1.png",
            "caption": "Unrelated icon strip",
            "figure_label": "1.11",
        },
    ]
    kept = select_relevant_images(
        images, query="Explain Fig. 1.10", text_hits=hits, max_images=4
    )
    assert [i["image_path"] for i in kept] == ["assets/images/Book_p25_fig0.png"]


def test_answer_markdown_keeps_cited_image():
    hits = [_hit("Book.pdf", 10, "Procedure steps.")]
    images = [
        {
            "source": "Book.pdf",
            "page": 10,
            "image_path": "assets/images/Book_p10_fig0.png",
            "caption": "Step screenshot",
            "figure_label": "2.1",
        }
    ]
    answer = "Follow the step.\n\n![Step](assets/images/Book_p10_fig0.png)\n"
    kept = select_relevant_images(
        images, query="How do I configure this?", text_hits=hits, answer=answer
    )
    assert len(kept) == 1


def test_off_page_chapter_images_dropped():
    hits = [_hit("Book.pdf", 40, "Summary of the chapter.")]
    images = [
        {
            "source": "Book.pdf",
            "page": 38,
            "image_path": "assets/images/Book_p38_fig0.png",
            "caption": "Earlier chapter illustration",
            "figure_label": "3.1",
        }
    ]
    assert (
        select_relevant_images(
            images, query="Summarize the chapter", text_hits=hits
        )
        == []
    )


def test_tables_require_evidence_page_and_need():
    hits = [_hit("Book.pdf", 4, "| A | B |\n|---|---|\n| 1 | 2 |", type="table")]
    tables = [
        {"source": "Book.pdf", "page": 4, "asset_path": "assets/tables/t.json", "markdown": "| A | B |"},
        {"source": "Book.pdf", "page": 9, "asset_path": "assets/tables/other.json", "markdown": "| X |"},
    ]
    kept = select_relevant_tables(
        tables, query="Show the table of values", text_hits=hits, max_tables=4
    )
    assert len(kept) == 1
    assert kept[0]["page"] == 4
