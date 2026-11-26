"""Textbook exercise pages must not beat the story that answers them."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.faithful import score_body_for_query, select_focused_hits
from app.retrieval import looks_like_question_bank, query_reprinted_in_body


_EXERCISE_FRAGMENT = """
e to fear is fear itself”. Have you ever had a fear that you have
now overcome? Share your experience with your partner.

2.	 Find and narrate other stories about conquest of fear.

**1**.	 Why was Douglas determined to
get over his fear of water?
**2**.	 How did the instructor “build a
swimmer” out of Douglas?
**3**.	 How did Douglas make sure that
he conquered the old terror?
"""

_UNDERSTANDING_PAGE = """
**Understanding** **the text**

1.	 How does Douglas make clear to the reader the sense of panic that gripped
him as he almost drowned? Describe the details that have made the
description vivid.

2.	 How did Douglas overcome his fear of water?

3.	 Why does Douglas as an adult recount a childhood experience of terror
and his conquering of it?
"""

_STORY_PAGE = """
and learn to swim. I went to a pool and practiced five days a week, an
hour each day. The instructor put a belt around me. A rope attached
to the belt went through a pulley that ran on an overhead cable.
Thus, piece by piece, he built a swimmer. So I went to Lake Wentworth
in New Hampshire, dived off a dock at Triggs Island, and swam two miles.
I had conquered my fear of water.
"""


def test_qbank_detects_understanding_header():
    assert looks_like_question_bank(_UNDERSTANDING_PAGE)


def test_qbank_detects_margin_question_fragment():
    assert looks_like_question_bank(_EXERCISE_FRAGMENT)


def test_qbank_verbatim_reprint_with_query():
    q = "How did Douglas overcome his fear of water?"
    assert query_reprinted_in_body(_UNDERSTANDING_PAGE, q)
    assert looks_like_question_bank(_UNDERSTANDING_PAGE, q)
    assert not looks_like_question_bank(_STORY_PAGE, q)


def test_verbatim_penalty_ranks_story_above_exercise():
    q = "How did Douglas overcome his fear of water?"
    story = score_body_for_query(_STORY_PAGE, q)
    exercise = score_body_for_query(_UNDERSTANDING_PAGE, q)
    assert story > exercise


def test_select_focused_prefers_narrative_over_qbank():
    q = "How did Douglas overcome his fear of water?"
    hits = [
        {
            "source": "lefl103.pdf",
            "page": 7,
            "body": _UNDERSTANDING_PAGE,
            "lexical_score": 13.5,
        },
        {
            "source": "lefl103.pdf",
            "page": 6,
            "body": _STORY_PAGE,
            "lexical_score": 8.0,
        },
    ]
    focused = select_focused_hits(hits, q, max_pages=1)
    assert focused
    assert focused[0]["page"] == 6
