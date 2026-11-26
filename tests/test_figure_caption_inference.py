"""Recover Fig. captions from page text so relevant images can be shown."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.faithful import extract_figure_captions, infer_figure_meta_from_text_hits
from app.image_relevance import select_relevant_images


def test_extract_kaziranga_caption():
    body = (
        "Madhya Pradesh has the largest area.\n"
        "**Fig. 2.2:**  *Rhino and deer in Kaziranga National Park* equal importance "
        "as a means of preserving biotypes."
    )
    caps = extract_figure_captions(body)
    assert caps[0][0] == "2.2"
    assert "Kaziranga" in caps[0][1]
    assert "Rhino" in caps[0][1]


def test_infer_and_select_kaziranga_image():
    body = "**Fig. 2.2:**  *Rhino and deer in Kaziranga National Park* equal importance"
    hits = [{"source": "jess102.pdf", "page": 3, "body": body}]
    images = [
        {
            "source": "jess102.pdf",
            "page": 3,
            "image_path": "assets/images/jess102_p3_fig3.png",
            "caption": "Figure from jess102_p3_fig3.png",
            "figure_label": "",
        },
        {
            "source": "jess102.pdf",
            "page": 3,
            "image_path": "assets/images/jess102_p3_fig4.png",
            "caption": "Figure from jess102_p3_fig4.png",
            "figure_label": "",
        },
    ]
    inferred = infer_figure_meta_from_text_hits(images, hits)
    assert inferred[0]["figure_label"] == "2.2"
    assert "Kaziranga" in (inferred[0].get("caption") or "")

    kept = select_relevant_images(
        inferred,
        query="Tell me about Rhino and deer National Park in Kaziranga.",
        text_hits=hits,
        max_images=4,
    )
    assert len(kept) == 1
    assert kept[0]["image_path"].endswith("jess102_p3_fig3.png")
