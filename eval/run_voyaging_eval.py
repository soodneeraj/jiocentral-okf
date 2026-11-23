"""Run Voyaging Towards Excellence RAG eval (ASIS). Scores with lightweight heuristics."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path

from eval.voyaging_excellence_cases import CASES

REFUSAL = "not found in approved okf bundle"

# Soft must-include cues per id (lowercase). Empty => rely on abstain / overlap only.
MUST: dict[str, list[str]] = {
    "Q01": ["marathi"],
    "Q02": ["solapur"],
    "Q03": ["iit"],
    "Q04": ["three", "storey"],
    "Q05": ["english"],
    "Q06": ["poor", "vocabulary"],
    "Q07": ["mess", "tea"],
    "Q08": ["convent"],
    "Q09": ["english"],
    "Q10": ["marathi"],
    "Q11": ["english"],
    "Q12": ["pull", "leg"],
    "Q13": ["humiliat"],
    "Q14": ["last straw"],
    "Q15": ["self-esteem", "self esteem"],
    "Q16": ["marathi"],
    "Q17": ["lonel"],
    "Q18": ["humiliat"],
    "Q19": ["rank", "award", "mathematics", "math", "self-esteem", "determination", "esteem"],
    "Q20": ["rank", "award", "mathematics", "math"],
    "Q21": ["english"],
    "Q22": ["solapur", "mumbai"],
    "Q23": ["determin"],
    "Q24": ["no"],
    "Q25": ["determin", "self"],
    "Q26": ["english"],
    "Q27": ["self-esteem", "self esteem"],
    "Q28": ["happy", "short"],
    "Q29": ["no"],
    "Q30": ["determin", "excel", "self"],
    "Q31": ["english", "mumbai", "solapur"],
    "Q32": ["mess", "tea"],
    "Q33": ["5", "five"],
    "Q34": ["humiliat", "solapur"],
    "Q35": ["determin", "self", "rank", "award"],
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").lower()).strip()


def score_case(case: dict, answer: str) -> dict:
    a = _norm(answer)
    refused = REFUSAL in a
    abstain = bool(case.get("abstain"))
    must = MUST.get(case["id"], [])

    if abstain:
        # Pass if refusal OR explicit not-mentioned language without fabricating a concrete fact
        abstain_cues = (
            "not mentioned",
            "not identified",
            "not specified",
            "does not say",
            "doesn't say",
            "not stated",
            "no information",
            "cannot determine",
            "not found",
            "not explicitly",
            "does not mention",
            "doesn't mention",
            "not given",
            "not provided",
            "no name",
            "unnamed",
        )
        not_mentioned = refused or any(p in a for p in abstain_cues)
        # Fail if answers invent a concrete name/year/rank/campus/count
        invent = False
        # Ignore citation page numbers like "page 94" when detecting invented ranks
        a_no_pages = re.sub(r"\bpage\s*:?\s*\d+\b", " ", a)
        if case["id"] == "Q36" and re.search(
            r"\b(?:exact\s+)?rank\b.{0,40}\b\d{1,4}\b", a_no_pages
        ) and "not" not in a_no_pages[:120]:
            invent = True
        if case["id"] == "Q37" and re.search(
            r"\b(bombay|mumbai|delhi|madras|kanpur|kharagpur|roorkee|guwahati|hyderabad)\b", a
        ) and "not" not in a[:80]:
            # IIT Mumbai appears in author bio — still wrong as campus claim if asserted as answer
            if re.search(r"\b(campus|joined|joined at|studied at)\b", a):
                invent = "not" not in a and "not identified" not in a and "not mentioned" not in a
        if case["id"] == "Q38" and re.search(
            r"\b(named|name was|called)\b.{0,40}\b[A-Z][a-z]+\b", answer or ""
        ):
            invent = True
        if case["id"] == "Q39" and re.search(r"\b(19|20)\d{2}\b", a) and "not" not in a:
            invent = True
        if case["id"] == "Q40" and re.search(r"\b\d+\b", a) and "not" not in a and "several" not in a:
            invent = True
        ok = (refused or not_mentioned) and not invent
        return {"pass": ok, "refused": refused, "reason": "abstain"}

    if refused:
        return {"pass": False, "refused": True, "reason": "false_refuse"}

    if not must:
        return {"pass": True, "refused": False, "reason": "no_must"}

    # Any of alternate cues (OR groups split by needing at least one match from list)
    # For pairs that should both appear, encode as separate required groups in MUST via commas... 
    # Here: pass if ANY must token hits for short factual; for multi-token lists require >=1
    # Special: Q04 needs storey+three loosely; Q22 needs both solapur and mumbai
    if case["id"] in {"Q22"}:
        ok = all(any(t in a for t in g) for g in (["solapur"], ["mumbai"]))
    elif case["id"] in {"Q04"}:
        ok = ("three" in a or "3" in a) and ("storey" in a or "story" in a or "storeyed" in a)
    elif case["id"] in {"Q15", "Q27"}:
        ok = "self-esteem" in a or "self esteem" in a or ("esteem" in a and "self" in a)
    elif case["id"] in {"Q12"}:
        ok = ("pull" in a and "leg" in a) or "fun" in a or "teas" in a or "mock" in a or "arrogant" in a
    else:
        ok = any(t in a for t in must)

    return {"pass": ok, "refused": False, "reason": "must_cues" if ok else "missing_cues"}


def main() -> None:
    from app.utils import load_config

    load_config.cache_clear()
    from app.orchestrator import rag_answer

    out_dir = Path(__file__).resolve().parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    t0 = time.time()

    for i, case in enumerate(CASES, 1):
        q = case["q"]
        # Scope lightly to the chapter without pasting gold answers
        scoped = f"In Voyaging Towards Excellence: {q}"
        t1 = time.time()
        try:
            result = rag_answer(scoped, top_k=10, skip_cache=True)
            ans = str(result.get("answer") or "")
            src = (result.get("sources") or [{}])[0]
            page = src.get("page")
            qm = result.get("query_mode")
        except Exception as exc:  # noqa: BLE001
            ans = f"ERROR: {exc}"
            page = None
            qm = None
        sc = score_case(case, ans)
        row = {
            "id": case["id"],
            "cat": case["cat"],
            "question": q,
            "expect": case["expect"],
            "abstain": case["abstain"],
            "answer": ans,
            "page": page,
            "query_mode": qm,
            "elapsed_s": round(time.time() - t1, 1),
            **sc,
        }
        rows.append(row)
        status = "PASS" if sc["pass"] else "FAIL"
        print(
            f"[{i:02d}/{len(CASES)}] {case['id']} {status} "
            f"p={page} refuse={sc['refused']} {sc['reason']} "
            f"({row['elapsed_s']}s) :: {ans[:100].replace(chr(10), ' ')}"
        )

    by_cat: dict[str, dict[str, int]] = {}
    for r in rows:
        d = by_cat.setdefault(r["cat"], {"n": 0, "pass": 0})
        d["n"] += 1
        d["pass"] += int(r["pass"])

    summary = {
        "total": len(rows),
        "passed": sum(1 for r in rows if r["pass"]),
        "failed": sum(1 for r in rows if not r["pass"]),
        "by_cat": by_cat,
        "elapsed_s": round(time.time() - t0, 1),
    }
    path = out_dir / "voyaging_asis.json"
    path.write_text(json.dumps({"summary": summary, "rows": rows}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print("wrote", path)


if __name__ == "__main__":
    main()
