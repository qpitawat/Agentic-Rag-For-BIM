import random
import re
from collections import Counter

# readable names for common IFC types
TYPE_WORDS = {"IfcDoor": "doors", "IfcWindow": "windows", "IfcSpace": "spaces", "IfcWall": "walls",
              "IfcWallStandardCase": "walls", "IfcSlab": "slabs", "IfcBeam": "beams", "IfcColumn": "columns",
              "IfcStair": "stairs", "IfcFurnishingElement": "furniture items", "IfcFlowTerminal": "terminals",
              "IfcRailing": "railings", "IfcCovering": "coverings"}
KNOWN_WORDS = set(TYPE_WORDS.values())
SKIP = {"IfcOpeningElement", "IfcBuildingElementProxy", "IfcStairFlight", "IfcMember"}


def _word(t: str) -> str:
    return TYPE_WORDS.get(t, re.sub(r"^Ifc", "", t).lower() + " elements")


def _next_storey_name(storeys: list[dict]) -> str:
    nums = [(int(m.group(1)), s["name"]) for s in storeys if (m := re.search(r"(\d+)\s*$", s["name"] or ""))]
    if nums:
        n, name = max(nums)
        return re.sub(r"\d+\s*$", str(n + 1), name)
    return f"Level {len(storeys) + 1}"


def _fake_id(index: dict, rng: random.Random) -> str:
    tags = [e["tag"] for e in index.values() if e.get("tag")]
    used = {t.lower() for t in tags}
    while True:
        cand = f"{rng.choice(['AHU', 'FCU', 'PMP', 'EF'])}-{rng.randint(10, 99)}-{rng.randint(100, 999)}"
        if cand.lower() not in used:
            return cand


# types that are easy to see in the 3D view, most preferred first
VISIBLE = ["IfcDoor", "IfcWindow", "IfcStair", "IfcRailing", "IfcFurnishingElement"]
# furniture words to look for in element names, most preferred first
FURNITURE = [("bed", "beds"), ("sofa", "sofas"), ("toilet", "toilets"), ("chair", "chairs"), ("desk", "desks"),
             ("table", "tables"), ("sink", "sinks"), ("cabinet", "cabinets")]


def _rank(word: str) -> int:
    for i, t in enumerate(VISIBLE):
        if TYPE_WORDS.get(t) == word:
            return i
    return len(VISIBLE)


def demo_questions(manifest: dict, index: dict, seed: int = 7) -> list[dict]:
    """Questions from the model's real data, with the answer the data gives. Prefers doors, windows and furniture."""
    rng = random.Random(seed)
    els = [e for e in index.values() if e["ifc_type"] not in SKIP and e.get("storey") and e.get("name")]
    if not els:
        return []
    counts = Counter((_word(e["ifc_type"]), e["storey"]) for e in els)  # IfcWall and IfcWallStandardCase are both "walls"
    name_count = Counter(e["name"] for e in els)
    unique = [e for e in els if name_count[e["name"]] == 1] or els
    words = sorted({w for w, _ in counts if w in KNOWN_WORDS}, key=lambda w: (_rank(w), -sum(n for (x, _), n in counts.items() if x == w)))
    t = words[0] if words else counts.most_common(1)[0][0][0]
    out = []

    # factual: which storey is one named element on
    pool = [e for e in unique if _word(e["ifc_type"]) == t] or unique
    pick = rng.choice(sorted(pool, key=lambda e: e["global_id"]))
    out.append({"kind": "factual", "question": f'Which storey is "{pick["name"]}" on?',
                "expected": pick["storey"], "expected_ids": [pick["global_id"]]})

    # relational: how many of one type on a storey (the storey with the fewest, so the highlight is easy to check)
    storey, n = min(((st, v) for (w, st), v in counts.items() if w == t), key=lambda kv: (kv[1] < 2, kv[1], kv[0]))
    ids = [e["global_id"] for e in els if _word(e["ifc_type"]) == t and e["storey"] == storey]
    out.append({"kind": "relational", "question": f"How many {t} are on {storey}?",
                "expected": str(n), "expected_ids": ids})

    # furniture in the whole building, found by name (furniture often has no storey in IFC)
    furn = [e for e in index.values() if e["ifc_type"] == "IfcFurnishingElement" and e.get("name")]
    for key, plural in FURNITURE:
        hit = [e for e in furn if re.search(rf"(?<![a-z]){key}", e["name"], re.I)]
        if len(hit) >= 2:
            out.append({"kind": "furniture", "question": f"How many {plural} are in the building?",
                        "expected": str(len(hit)), "expected_ids": [e["global_id"] for e in hit]})
            break

    # multi-hop: anchor element -> its storey -> elements of another type there
    t2 = next((w for w in words if w != t), None)
    anchors = [e for e in unique if _word(e["ifc_type"]) == t and counts.get((t2, e["storey"]))] if t2 else []
    if anchors:
        a = min(sorted(anchors, key=lambda e: e["global_id"]), key=lambda e: counts[(t2, e["storey"])])
        ids = [e["global_id"] for e in els if _word(e["ifc_type"]) == t2 and e["storey"] == a["storey"]]
        out.append({"kind": "multi-hop", "question": f'How many {t2} are on the same storey as "{a["name"]}"?',
                    "expected": f'{len(ids)} (on {a["storey"]})', "expected_ids": ids})

    # storeys of the building
    st = manifest.get("storeys", [])
    if st:
        out.append({"kind": "storeys", "question": "How many storeys does this building have?",
                    "expected": f'{len(st)} ({", ".join(x["name"] for x in st)})', "expected_ids": []})

    # storey above the top one: the agent should decline
    missing = _next_storey_name(manifest.get("storeys", []))
    out.append({"kind": "storey not in building", "question": f"How many {t} are on {missing}?",
                "expected": f"No answer: {missing} does not exist", "expected_ids": []})

    # asset id that is not in the model
    fake = _fake_id(index, rng)
    out.append({"kind": "fake asset id", "question": f"Which storey is asset {fake} located on?",
                "expected": f"No answer: {fake} is not in the model", "expected_ids": []})
    return out
