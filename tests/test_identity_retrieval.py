"""Identity / who-is asks must surface bio prose, not worksheet tables."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.retrieval import (
    extract_entity_phrase,
    heuristic_rerank,
    is_identity_query,
)


def test_extract_entity_phrase_who_is():
    assert extract_entity_phrase("who is William H. Davies?") == "william h davies"
    assert is_identity_query("Who is William H. Davies?")


def test_heuristic_prefers_bio_over_tables_for_who_is():
    q = "who is William H. Davies?"
    hits = [
        {
            "type": "table",
            "source": "English.pdf",
            "page": 232,
            "title": "Dialogue table",
            "body": "| Dialogue | Speaker |\n| --- | --- |\n| Who said this? | Holmes |",
            "distance": 0.9,
        },
        {
            "type": "text",
            "source": "English.pdf",
            "page": 136,
            "title": "Money",
            "body": (
                "William H. Davies (1871 to 1940) William H. Davies was a "
                "Welsh poet and writer. He spent a significant part of his life "
                "as a tramp or hobo."
            ),
            "distance": 0.4,
            "lexical_score": 12.0,
        },
    ]
    ranked = heuristic_rerank(hits, query=q)
    assert ranked[0]["page"] == 136
    assert ranked[0]["type"] == "text"
