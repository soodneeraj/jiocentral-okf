"""Conversation list/delete helpers shared by Gradio UI and API."""

from __future__ import annotations

from typing import Any

from app.db.models import Conversation
from app.db.session import get_session, init_db
from app.logger import get_logger

logger = get_logger(__name__)


def delete_conversation_ids(
    conversation_ids: list[str],
    *,
    user_id: str = "anonymous",
) -> dict[str, Any]:
    """Delete specific conversations owned by user_id. Cascades messages."""
    ids = [str(i).strip() for i in (conversation_ids or []) if str(i).strip()]
    if not ids:
        return {"deleted": [], "count": 0}
    init_db()
    deleted: list[str] = []
    with get_session() as session:
        rows = (
            session.query(Conversation)
            .filter(Conversation.user_id == user_id)
            .filter(Conversation.id.in_(ids))
            .all()
        )
        for c in rows:
            deleted.append(c.id)
            session.delete(c)
    logger.info("Deleted %d conversation(s) for user=%s", len(deleted), user_id)
    return {"deleted": deleted, "count": len(deleted)}


def delete_all_conversations(*, user_id: str = "anonymous") -> dict[str, Any]:
    """Delete every conversation for user_id."""
    init_db()
    deleted: list[str] = []
    with get_session() as session:
        rows = (
            session.query(Conversation)
            .filter(Conversation.user_id == user_id)
            .all()
        )
        for c in rows:
            deleted.append(c.id)
            session.delete(c)
    logger.info("Deleted all %d conversation(s) for user=%s", len(deleted), user_id)
    return {"deleted": deleted, "count": len(deleted)}
