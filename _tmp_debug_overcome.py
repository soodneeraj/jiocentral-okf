from app.retrieval import (
    hybrid_retrieve,
    heuristic_rerank,
    prefer_pipeline_chunks,
    looks_like_question_bank,
    query_reprinted_in_body,
    looks_like_author_bio,
    expand_contiguous_text,
)
from app.faithful import select_focused_hits, score_body_for_query

q = "How did Douglas overcome his fear of water?"

def is_qbank(h):
    b = str(h.get("body") or "")
    return looks_like_question_bank(b, q) or query_reprinted_in_body(b, q)

r = hybrid_retrieve(q, top_k=12)
hits = prefer_pipeline_chunks(heuristic_rerank(r["text_hits"], query=q))
print("RERANK")
for i, h in enumerate(hits[:10]):
    b = str(h.get("body") or "")
    print(
        i,
        h.get("page"),
        "qbank",
        is_qbank(h),
        "bio",
        looks_like_author_bio(b),
        "focus",
        round(score_body_for_query(b, q), 1),
        b[:70].replace("\n", " "),
    )

qbank = [h for h in hits if is_qbank(h)]
print("qbank pages", [h.get("page") for h in qbank])
seed = qbank[:1] or hits[:1]
expanded = expand_contiguous_text(seed, window=4)
print("expanded pages", sorted({int(h.get("page") or 0) for h in expanded}))
narr = [h for h in expanded if not is_qbank(h)]
print("NARR after expand")
for h in narr:
    b = str(h.get("body") or "")
    print(
        h.get("page"),
        "bio",
        looks_like_author_bio(b),
        "focus",
        round(score_body_for_query(b, q), 1),
        b[:80].replace("\n", " "),
    )
focused = select_focused_hits(narr, q, max_pages=3)
print("FOCUSED", [(h.get("page"), looks_like_author_bio(str(h.get("body") or ""))) for h in focused])
