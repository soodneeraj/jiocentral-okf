from app.orchestrator import rag_answer

cases = [
    (
        "overcome",
        "How did Douglas overcome his fear of water?",
        {
            "not_found": False,
            "need_any": ["instructor", "lake", "swim", "belt", "wentworth", "warm"],
            "forbid": ["Understanding the text"],
            "source_sub": "lefl103",
        },
    ),
    (
        "panic",
        (
            "How does Douglas make clear to the reader the sense of panic that gripped "
            "him as he almost drowned? Describe the details that have made the description vivid."
        ),
        {
            "not_found": False,
            "need_any": ["yellow", "panic", "terror", "water"],
            "forbid": ["Understanding the text", "Not found"],
            "source_sub": "lefl103",
        },
    ),
    (
        "davies",
        "Who is William H. Davies?",
        {
            "not_found": False,
            "need_any": ["poet", "welsh", "tramp", "writer"],
            "forbid": ["Not found"],
            "source_sub": "English",
        },
    ),
]

for name, q, rules in cases:
    r = rag_answer(q)
    a = (r.get("answer") or "")
    sources = [(s.get("source"), s.get("page")) for s in (r.get("sources") or [])[:4]]
    low = a.lower()
    ok = True
    if rules["not_found"] is False and "not found in approved okf bundle" in low:
        ok = False
        print(name, "FAIL not_found")
    if not any(rules["source_sub"].lower() in str(s[0] or "").lower() for s in sources):
        # sources may be empty-ish; also accept mention in answer
        if rules["source_sub"].lower() not in a.lower():
            ok = False
            print(name, "FAIL source", sources)
    if not any(t.lower() in low for t in rules["need_any"]):
        ok = False
        print(name, "FAIL need_any", rules["need_any"])
    for f in rules["forbid"]:
        if f.lower() in low and f.lower() != "not found":
            ok = False
            print(name, "FAIL forbid", f)
    print(name, "OK" if ok else "BAD", "sources", sources)
    print(a[:350].replace("\n", " "))
    print("---")
