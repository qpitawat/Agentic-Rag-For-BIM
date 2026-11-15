import re
RELATIONSHIP_SIGNALS = [
    "same floor as", "same brand as", "same manufacturer as", "same refrigerant as",
    "share", "shared",
    "both",
    "served by",
    "also contain", "also contains",
    "located on the same", "on the same floor",
]

SAME_X_AS_RE = re.compile(r"same\s+\w+\s+as", re.IGNORECASE)

JOIN_RE = re.compile(r"\b(?:that|which|who)\s+(?:uses|use|has|have|is|are|contains|contain)\b.*\band\b", re.IGNORECASE)


def route(question: str) -> str:
    q_lower = question.lower()

    if SAME_X_AS_RE.search(q_lower):
        return "hybrid"
    if JOIN_RE.search(q_lower):
        return "hybrid"
    for signal in RELATIONSHIP_SIGNALS:
        if signal in q_lower:
            return "hybrid"
    return "vector"
