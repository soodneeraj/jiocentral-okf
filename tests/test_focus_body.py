"""Tests for query-time FAQ/issue block scoping in document-faithful answers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.faithful import focus_body_on_query
from app.rich_text import (
    _FULLY_WRAPPED_RE,
    _LIST_OR_HEADING_START_RE,
    _SECTION_LABEL_RE,
    _SENTENCE_END_RE,
    _join_page_blocks,
    _prev_block_complete,
)


FAQ_PAGE = """\
1. AF Hold/Booking — Wrong building or address
Issue Description:
Customer's AF hold shows the wrong building or address on the booking screen.
Resolution Process:
1. Open the booking in CRM.
2. Verify address against the connection form.
3. Correct the building field and save.

2. AF Hold/Booking — Duplicate connection request
Issue Description:
Two connection requests were raised for the same customer on the same day.
Resolution Process:
1. Check CRM for duplicate IDs.
2. Cancel the older request and keep the latest.
3. Notify the field team.

3. Activation delay — SIM not provisioned
Issue Description:
SIM card remains unprovisioned after activation request.
Resolution Process:
1. Check HLR status.
2. Re-trigger provisioning.
"""


STEPS_PAGE = """\
**STEPS TO FOLLOW**
1. Select the file.
2. Choose Copy from the Edit menu.

**STEPS TO FOLLOW**
1. Open the destination folder.
2. Choose Paste.
"""


def test_faq_scopes_to_matched_issue_only():
    out = focus_body_on_query(FAQ_PAGE, "duplicate connection request")
    assert "Duplicate connection request" in out
    assert "Wrong building" not in out
    assert "SIM not provisioned" not in out
    assert "Cancel the older request" in out


def test_faq_scopes_to_first_issue():
    out = focus_body_on_query(FAQ_PAGE, "wrong building or address")
    assert "Wrong building or address" in out
    assert "Duplicate connection request" not in out
    assert "Verify address against the connection form" in out


def test_faq_scopes_to_last_issue():
    out = focus_body_on_query(FAQ_PAGE, "SIM not provisioned")
    assert "SIM not provisioned" in out
    assert "Duplicate connection request" not in out
    assert "Re-trigger provisioning" in out


def test_faq_no_keyword_returns_first_block():
    out = focus_body_on_query(FAQ_PAGE, "zzzznotinhere")
    assert "Wrong building or address" in out
    assert "Duplicate connection request" not in out


def test_faq_keeps_numbered_heading_with_issue_description():
    out = focus_body_on_query(FAQ_PAGE, "duplicate connection")
    # Heading must stay — not stripped as belonging to previous block
    assert out.lstrip().startswith("2. AF Hold/Booking — Duplicate connection request")
    assert "Issue Description:" in out


def test_bare_issue_description_sub_blocks():
    page = """\
Common AF Hold issues

Issue Description:
Wrong building shown on hold.

Resolution Process:
1. Fix the address.

Issue Description:
Duplicate connection request raised twice.

Resolution Process:
1. Cancel the older ID.
"""
    out = focus_body_on_query(page, "duplicate connection request")
    assert "Duplicate connection request raised twice" in out
    assert "Wrong building shown on hold" not in out
    assert out.lstrip().startswith("Issue Description:")


def test_steps_family_preferred_over_issue_family():
    # When STEPS TO FOLLOW is present, Family A wins (Issue Description ignored)
    mixed = """\
**STEPS TO FOLLOW**
1. Do the copy step near clipboard.

Issue Description:
This should not become a boundary when STEPS exist.

**STEPS TO FOLLOW**
1. Unrelated paste block.
"""
    out = focus_body_on_query(mixed, "clipboard")
    assert "Do the copy step" in out
    assert "Unrelated paste block" not in out


def test_steps_scopes_between_blocks():
    out = focus_body_on_query(STEPS_PAGE, "paste destination folder")
    assert "Open the destination folder" in out
    assert "Select the file" not in out


def test_continuation_from_prior_page_cuts_at_first_heading():
    # Query hit with no preceding heading → start_at_heading=False;
    # first heading in the crop is already the next unrelated block.
    page = """\
...continued resolution from previous page about duplicate IDs.
2. Cancel the older request.

3. Activation delay — SIM not provisioned
Issue Description:
SIM card remains unprovisioned.
"""
    out = focus_body_on_query(page, "duplicate IDs")
    assert "Cancel the older request" in out
    assert "SIM not provisioned" not in out


def test_empty_query_returns_full_body():
    assert focus_body_on_query(FAQ_PAGE, "") == FAQ_PAGE.strip()


def test_markdown_wrapped_issue_labels():
    page = """\
**2. Duplicate connection request**
**Issue Description:**
Two requests for the same customer.

**Resolution Process:**
1. Cancel older.

**3. Wrong building**
**Issue Description:**
Address mismatch.
"""
    out = focus_body_on_query(page, "duplicate connection")
    assert "Two requests for the same customer" in out
    assert "Wrong building" not in out


def test_join_merges_mid_sentence_blocks():
    joined = _join_page_blocks(
        [
            "Customer's AF hold shows the wrong",
            "building on the booking screen.",
        ]
    )
    assert joined == "Customer's AF hold shows the wrong building on the booking screen."


def test_join_rejoins_wrapped_list_item_line():
    """Exact failure mode from the PDF block-split bug: mid-item soft wrap."""
    joined = _join_page_blocks(
        [
            "1. Ask the building supervisor for the",
            "residents, if asked for.",
        ]
    )
    assert joined == "1. Ask the building supervisor for the residents, if asked for."
    assert "\n\n" not in joined


def test_join_keeps_hard_break_after_finished_sentence():
    joined = _join_page_blocks(
        [
            "First paragraph ends here.",
            "Second paragraph starts here.",
        ]
    )
    assert joined == "First paragraph ends here.\n\nSecond paragraph starts here."


def test_join_keeps_hard_break_before_next_list_item():
    joined = _join_page_blocks(
        [
            "1. First item continues without a period",
            "2. Second item starts here.",
        ]
    )
    assert "1. First item continues without a period\n\n2. Second item starts here." == joined


def test_join_keeps_hard_break_after_fully_wrapped_heading():
    joined = _join_page_blocks(
        [
            "**2. Some Heading**",
            "Body text under the heading.",
        ]
    )
    assert joined.startswith("**2. Some Heading**\n\n")
    assert _FULLY_WRAPPED_RE.match("**2. Some Heading**")
    assert _prev_block_complete("**2. Some Heading**")


def test_sentence_end_tolerates_trailing_quotes_and_markdown():
    assert _SENTENCE_END_RE.search('done."')
    assert _SENTENCE_END_RE.search('done."**')
    assert _SENTENCE_END_RE.search("done.)")
    assert _prev_block_complete('The residents, if asked for."**')
    assert not _prev_block_complete("for the")


def test_section_label_re_matches_label_only_line():
    assert _SECTION_LABEL_RE.match("Issue Description:")
    assert _SECTION_LABEL_RE.match("**Resolution Process:**")
    assert _SECTION_LABEL_RE.match("  resolution process  ")
    # Must NOT match when the phrase is part of a longer sentence
    assert not _SECTION_LABEL_RE.match(
        "contact the customer for further details Resolution Process:"
    )
    assert not _SECTION_LABEL_RE.match("STEPS TO FOLLOW")
    assert _LIST_OR_HEADING_START_RE.match("STEPS TO FOLLOW")
    assert _LIST_OR_HEADING_START_RE.match("1. Open the booking")
    assert _LIST_OR_HEADING_START_RE.match("• Bullet item")


def test_join_keeps_issue_description_on_own_line():
    joined = _join_page_blocks(
        [
            "Two connection requests were raised for the same customer",
            "Issue Description:",
            "Details here.",
        ]
    )
    # Without the hard-boundary fix, the label would be swallowed onto the prior line
    assert "customer Issue Description:" not in joined
    assert "\n\nIssue Description:\n\n" in joined


def test_join_keeps_resolution_process_on_own_line():
    """Exact failure mode: unterminated prose + bare label → must not swallow."""
    joined = _join_page_blocks(
        [
            "contact the customer for further details",
            "Resolution Process:",
            "1. Open the booking",
        ]
    )
    assert "details Resolution Process:" not in joined
    assert "\n\nResolution Process:\n\n" in joined
    assert "1. Open the booking" in joined


def test_join_keeps_markdown_wrapped_resolution_label():
    joined = _join_page_blocks(
        [
            "The hold shows incorrect data",
            "**Resolution Process:**",
            "1. Open CRM.",
        ]
    )
    assert "data **Resolution Process:**" not in joined
    assert "**Resolution Process:**" in joined
