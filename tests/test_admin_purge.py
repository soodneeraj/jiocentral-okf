"""Admin purge-all requires an explicit confirmation phrase."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.admin import PURGE_ALL_CONFIRM_PHRASE, purge_all_documents


def test_purge_all_rejects_missing_confirm():
    result = purge_all_documents(confirm="")
    assert result["ok"] is False
    assert result["required_confirm"] == PURGE_ALL_CONFIRM_PHRASE


def test_purge_all_rejects_wrong_confirm():
    result = purge_all_documents(confirm="yes")
    assert result["ok"] is False
