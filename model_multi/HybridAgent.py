"""HybridAgent ที่ค้นได้หลายอาคาร: vector ค้นแยกต่ออาคาร (ติดป้ายอาคารทุก chunk) + Cypher เดียวครอบทุกอาคาร แล้วตอบครั้งเดียว

state: {"query", "workspace_ids": [...]} — ไม่ระบุ = ทุกอาคารใน campus.BUILDINGS · ส่งอาคารเดียวก็ได้
"""

import os
import sys
import time
import threading
import uuid
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_neo4j import Neo4jGraph
from dotenv import load_dotenv
from google import genai
from google.genai import types, errors

load_dotenv()

_src_dir = str(Path(__file__).parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from model_multi.campus import building_name, buildings_named_in, catalog_text, vector_path_of, workspace_ids_of  # noqa: E402

MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_MODEL_NAME = "models/gemini-embedding-2"

MAX_CYPHER_FIX_ATTEMPTS = 3
gemini_api_key = os.getenv("Gemini_key")

CACHE_MARKER = '\nUser Query: "'
CACHE_TTL_SECONDS = int(os.getenv("GRAPH_CACHE_TTL_SECONDS", "1800"))

DEFAULT_TOP_K = 50

VECTOR_HINT_CHAR_LIMIT = 400

_embedding = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL_NAME,
    google_api_key=gemini_api_key
)

llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    temperature=0.0,
    google_api_key=gemini_api_key,
)

_genai_client = genai.Client(api_key=gemini_api_key)

_workspace_states: dict[str, dict] = {}
_workspace_locks: dict[str, threading.Lock] = {}
_workspace_locks_meta = threading.Lock()


def _get_workspace_lock(workspace_id: str) -> threading.Lock:
    lock = _workspace_locks.get(workspace_id)
    if lock is None:
        with _workspace_locks_meta:
            lock = _workspace_locks.setdefault(workspace_id, threading.Lock())
    return lock


try:
    GRAPH_DB = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
    )
    print("Neo4j Connected.")
except Exception as e:
    GRAPH_DB = None
    print(f"Neo4j Connection Failed: {e}")


def _get_live_values(workspace_ids: list[str]) -> str:

    if not GRAPH_DB:
        return ""
    try:
        rel_types = sorted(
            r["t"] for r in
            GRAPH_DB.query("CALL db.relationshipTypes() YIELD relationshipType AS t RETURN t")
        )
    except Exception as e:
        print(f"Warning: Could not fetch relationship types: {e}")
        rel_types = []

    try:
        prop_keys = sorted(
            r["k"] for r in
            GRAPH_DB.query("CALL db.propertyKeys() YIELD propertyKey AS k RETURN k")
        )
    except Exception as e:
        print(f"Warning: Could not fetch property keys: {e}")
        prop_keys = []
    grounding_keys = sorted(
        k for k in prop_keys
        if any(s in k.lower() for s in ("floor", "type", "system_category", "refrigerant_type", "brand", "unit_role"))
    )

    try:

        bricks = GRAPH_DB.query(
            "MATCH (a:Asset) WHERE a.workspace_id IN $w AND a.brick_class IS NOT NULL AND a.brick_class <> '' "
            "RETURN a.brick_class AS k, count(*) AS n ORDER BY n DESC, k ASC LIMIT 30",
            params={"w": workspace_ids},
        )
    except Exception as e:
        print(f"Warning: Could not fetch brick_class values: {e}")
        bricks = []

    floor_lines = []
    for key in grounding_keys:
        try:
            rows = GRAPH_DB.query(
                f"MATCH (a:Asset) WHERE a.workspace_id IN $w AND a.`{key}` IS NOT NULL "
                f"RETURN DISTINCT a.`{key}` AS v ORDER BY v LIMIT 40",
                params={"w": workspace_ids},
            )
        except Exception as e:
            print(f"Warning: Could not fetch values for {key}: {e}")
            continue
        vals = sorted(str(r["v"]) for r in rows if r.get("v") is not None)
        if vals:
            floor_lines.append(f"a.{key} values: " + " | ".join(vals))

    lines = ["\n=== LIVE VALUES ACROSS THESE BUILDINGS (use these exact names/strings — do not invent new ones) ==="]
    if rel_types:
        lines.append("Relationship types that ACTUALLY exist in this graph: " + ", ".join(rel_types))
    if prop_keys:
        lines.append("ALL property keys that exist on nodes in this graph: " + ", ".join(prop_keys))
    if bricks:
        lines.append("brick_class values: " + ", ".join(f"{r['k']}({r['n']})" for r in bricks if r.get("k")))
    lines.extend(floor_lines)

    return "\n".join(lines) if len(lines) > 1 else ""


_FEW_SHOT_EXAMPLES = """
=== EXAMPLES (illustrate WHICH FIELD to search / HOW to walk the spatial
    hierarchy — not what the answer is. Re-derive exact field names and
    values from GRAPH SCHEMA / LIVE VALUES above. Every example searches building by
    building: `ws` is carried through every WITH and returned as the first column) ===

Q: "What brand is FCU-6-22?" (the same code can exist in several buildings as DIFFERENT physical
    units — one row per building)
Cypher: UNWIND $workspace_ids AS ws
  MATCH (a:Asset) WHERE a.workspace_id = ws
  AND (a.tag = 'FCU-6-22' OR a.Fused_ExcelData_equipment_name = 'FCU-6-22' OR a.Fused_ExcelData_ac_id = 'FCU-6-22')
  RETURN ws AS Building, a.tag AS Asset, a.Fused_ExcelData_brand AS Brand LIMIT 50

Q: "How many indoor AC units does each building have on floor 8?" (every building must produce a row,
    so use OPTIONAL MATCH; AssetsRecordedOnFloor8 tells "no such floor" apart from "none on this floor")
Cypher: UNWIND $workspace_ids AS ws
  OPTIONAL MATCH (x:Asset) WHERE x.workspace_id = ws AND x.Fused_ExcelData_floor IN ['8', 'ระดับพื้นชั้น 8']
  WITH ws, count(x) AS AssetsRecordedOnFloor8
  OPTIONAL MATCH (a:Asset) WHERE a.workspace_id = ws AND a.Fused_ExcelData_floor IN ['8', 'ระดับพื้นชั้น 8']
    AND a.Fused_ExcelData_hvac_unit_role = 'indoor'
  RETURN ws AS Building, AssetsRecordedOnFloor8, count(DISTINCT a.Fused_ExcelData_ac_id) AS IndoorACUnitsOnFloor8

Q: "Which has more indoor AC units on floor 11: Building A or Building B, and how many more?" (the question
    names buildings, so search ONLY those, using their workspace_id from the BUILDINGS list; the answer
    step does the comparison)
Cypher: UNWIND ['<workspace_id of A>', '<workspace_id of B>'] AS ws
  OPTIONAL MATCH (x:Asset) WHERE x.workspace_id = ws AND x.Fused_ExcelData_floor IN ['11', 'ระดับพื้นชั้น 11']
  WITH ws, count(x) AS AssetsRecordedOnFloor11
  OPTIONAL MATCH (a:Asset) WHERE a.workspace_id = ws AND a.Fused_ExcelData_floor IN ['11', 'ระดับพื้นชั้น 11']
    AND a.Fused_ExcelData_hvac_unit_role = 'indoor'
  RETURN ws AS Building, AssetsRecordedOnFloor11, count(DISTINCT a.Fused_ExcelData_ac_id) AS IndoorACUnitsOnFloor11

Q: "Which building has the largest total indoor AC cooling capacity (BTU) on floor 16, and what is it?" (a ranking
    between buildings: return EVERY building's value and let the answer step pick. Never ORDER BY ... LIMIT 1 here:
    a single row hides what was compared, and the answer step refuses it)
Cypher: UNWIND $workspace_ids AS ws
  OPTIONAL MATCH (x:Asset) WHERE x.workspace_id = ws AND x.Fused_ExcelData_floor IN ['16', 'ระดับพื้นชั้น 16']
  WITH ws, count(x) AS AssetsRecordedOnFloor16
  OPTIONAL MATCH (a:Asset) WHERE a.workspace_id = ws AND a.Fused_ExcelData_floor IN ['16', 'ระดับพื้นชั้น 16']
    AND a.Fused_ExcelData_hvac_unit_role = 'indoor'
  WITH ws, AssetsRecordedOnFloor16, a.Fused_ExcelData_ac_id AS id, max(toInteger(a.Fused_ExcelData_cooling_capacity_btu)) AS btu
  RETURN ws AS Building, AssetsRecordedOnFloor16, sum(btu) AS TotalIndoorBTUOnFloor16InBuilding, count(id) AS IndoorUnitsOnFloor16

Q: "What is the total cooling capacity (BTU) of all TRANE indoor AC units across all buildings?" (dedupe by
    code WITHIN a building only, then report each building's subtotal; the same code in another building
    is another machine, so a campus-wide DISTINCT on the code would undercount)
Cypher: UNWIND $workspace_ids AS ws
  OPTIONAL MATCH (a:Asset) WHERE a.workspace_id = ws AND trim(a.Fused_ExcelData_brand) = 'TRANE'
    AND a.Fused_ExcelData_hvac_unit_role = 'indoor'
  WITH ws, a.Fused_ExcelData_ac_id AS id, max(toInteger(a.Fused_ExcelData_cooling_capacity_btu)) AS btu
  RETURN ws AS Building, count(id) AS TraneIndoorUnits, sum(btu) AS TraneIndoorBTUInBuilding,
    sum(CASE WHEN id IS NOT NULL AND btu IS NULL THEN 1 ELSE 0 END) AS UnitsWithUnknownBTU

Q: "Which floor is Drainage Sump Pump 4 on?"
Cypher: UNWIND $workspace_ids AS ws
  MATCH (a:Asset) WHERE a.workspace_id = ws
  AND (a.tag = 'Drainage Sump Pump 4' OR a.Fused_ExcelData_equipment_name = 'Drainage Sump Pump 4')
  RETURN ws AS Building, a.tag AS Asset, a.Fused_ExcelData_floor AS Floor LIMIT 50

Q: "Which storey is Drainage Sump Pump 4 attached to in the spatial hierarchy?"
Cypher: UNWIND $workspace_ids AS ws
  MATCH (a:Asset) WHERE a.workspace_id = ws
  AND (a.tag = 'Drainage Sump Pump 4' OR a.Fused_ExcelData_equipment_name = 'Drainage Sump Pump 4')
  OPTIONAL MATCH (storey:BuildingStorey)-[:CONTAINS_ELEMENT]->(a)
  OPTIONAL MATCH (bldg:Building)-[:CONTAINS_UNASSIGNED_ELEMENT]->(a)
  RETURN ws AS Building, a.tag AS Asset, coalesce(storey.name, bldg.name) AS Location, (storey IS NOT NULL) AS OnASpecificStorey
  LIMIT 50

Q: "What brand is the camera on the same floor as FCU-6-22?" (multi-hop: floor of one entity used to
    find another — stay inside the anchor's building by keeping `ws` in the WITH: floor 6 of another
    building is a different place. The anchor's identity MUST be echoed back in the RETURN, or the
    answer step can't see that the two facts are connected and will refuse a correct answer)
Cypher: UNWIND $workspace_ids AS ws
  MATCH (fcu:Asset) WHERE fcu.workspace_id = ws AND fcu.tag = 'FCU-6-22'
  WITH ws, fcu.Fused_ExcelData_floor AS sharedFloor
  MATCH (cam:Asset) WHERE cam.workspace_id = ws
    AND cam.Fused_ExcelData_floor = sharedFloor AND cam.Fused_ExcelData_camera_id IS NOT NULL
  RETURN ws AS Building, 'FCU-6-22' AS AnchorAsset, sharedFloor AS SharedFloor,
    cam.Fused_ExcelData_camera_id AS CameraID, cam.Fused_ExcelData_brand AS Brand LIMIT 50

Q: "Which FCU units are installed on floor 6?" (LIST question — collect into ONE row per building instead
    of one row per unit; returning 30 near-identical rows reliably makes the answer step refuse)
Cypher: UNWIND $workspace_ids AS ws
  MATCH (a:Asset) WHERE a.workspace_id = ws
  AND a.Fused_ExcelData_floor = '6' AND toLower(a.Fused_ExcelData_ac_id) CONTAINS 'fcu'
  RETURN ws AS Building, '6' AS Floor, collect(DISTINCT a.tag) AS FCUUnits, count(DISTINCT a.tag) AS UnitCount

Q: "How many cameras are installed on floors that have at least one TRANE air conditioner?"
    (aggregate-then-filter: collect the qualifying floors in a WITH FIRST — an aggregating
    function can NEVER be called again inside a later WHERE, that is a Neo4j syntax error. A shared ID
    field like camera_id can be set on non-camera equipment — filter on what the equipment actually IS.
    Name the AGGREGATE'S OWN column after the full condition, or the answer step won't trust it)
Cypher: UNWIND $workspace_ids AS ws
  MATCH (ac:Asset) WHERE ac.workspace_id = ws AND ac.Fused_ExcelData_brand = 'TRANE'
  WITH ws, collect(DISTINCT ac.Fused_ExcelData_floor) AS traneFloors
  MATCH (cam:Asset) WHERE cam.workspace_id = ws
    AND cam.Fused_ExcelData_floor IN traneFloors
    AND cam.Fused_ExcelData_camera_id IS NOT NULL
    AND toLower(cam.Fused_ExcelData_equipment_name) CONTAINS 'camera'
  RETURN ws AS Building, traneFloors AS TraneFloors, count(DISTINCT cam.Fused_ExcelData_camera_id) AS TotalCamerasOnTraneFloors

Q: "What is the total cooling capacity of all VRV INDOOR units on floor M2?" (a system_category can bundle
    several physical subtypes — filter on `hvac_unit_role`, never guess from the tag string)
Cypher: UNWIND $workspace_ids AS ws
  MATCH (a:Asset) WHERE a.workspace_id = ws
  AND a.Fused_ExcelData_floor = 'M2' AND a.Fused_ExcelData_system_category = 'AC_VRV'
  AND a.Fused_ExcelData_hvac_unit_role = 'indoor'
  RETURN ws AS Building, 'M2' AS Floor, 'VRV Indoor (FCU)' AS EquipmentType,
    sum(toInteger(a.Fused_ExcelData_cooling_capacity_btu)) AS TotalBTU, count(a) AS UnitCount

Q: "How many AC units are on the same floor as camera CEN88-CAM-L-08?" (generic "units" means the indoor
    fan-coils, NOT their paired outdoor condensers, which share the same floor value)
Cypher: UNWIND $workspace_ids AS ws
  MATCH (cam:Asset) WHERE cam.workspace_id = ws AND cam.Fused_ExcelData_camera_id = 'CEN88-CAM-L-08'
  WITH ws, cam.Fused_ExcelData_floor AS sharedFloor
  MATCH (a:Asset) WHERE a.workspace_id = ws
    AND a.Fused_ExcelData_floor = sharedFloor AND a.Fused_ExcelData_hvac_unit_role = 'indoor'
  RETURN ws AS Building, sharedFloor AS SharedFloor, collect(DISTINCT a.tag) AS IndoorACUnits,
    count(DISTINCT a.tag) AS UnitCount

Q: "What is the brand of the transformer with model G9F212B?" (Excel-sourced values can carry stray
    whitespace — wrap BOTH sides of an exact-equality lookup in trim(), and OR across every plausible field)
Cypher: UNWIND $workspace_ids AS ws
  MATCH (a:Asset) WHERE a.workspace_id = ws
  AND (trim(a.Fused_ExcelData_model) = 'G9F212B'
       OR trim(a.Fused_ExcelData_specification) = 'G9F212B'
       OR trim(a.Fused_ExcelData_type_mark) = 'G9F212B'
       OR trim(a.Fused_ExcelData_equipment_number) = 'G9F212B'
       OR a.tag = 'G9F212B' OR a.name CONTAINS 'G9F212B')
  RETURN ws AS Building, a.tag AS Asset, coalesce(a.Fused_ExcelData_model, a.Fused_ExcelData_specification) AS Model,
    a.Fused_ExcelData_brand AS Brand LIMIT 50

Q: "Where are the Hot Water Circulation Pumps located?" (plural — CONTAINS the base name, collect all matches)
Cypher: UNWIND $workspace_ids AS ws
  MATCH (a:Asset) WHERE a.workspace_id = ws
  AND toLower(a.Fused_ExcelData_equipment_name) CONTAINS 'hot water circulation pump'
  RETURN ws AS Building, collect(DISTINCT a.tag) AS Units, collect(DISTINCT a.Fused_ExcelData_floor) AS Floors

Q: "Does the floor where FCU-6-22 is located have any DAIKIN units?" (YES/NO — RETURN the matching items'
    identifiers, never a bare boolean, or the answer step says "Yes" without saying which units)
Cypher: UNWIND $workspace_ids AS ws
  MATCH (fcu:Asset) WHERE fcu.workspace_id = ws AND fcu.tag = 'FCU-6-22'
  WITH ws, fcu.Fused_ExcelData_floor AS sharedFloor
  OPTIONAL MATCH (a:Asset) WHERE a.workspace_id = ws
    AND a.Fused_ExcelData_floor = sharedFloor AND trim(a.Fused_ExcelData_brand) = 'DAIKIN'
  RETURN ws AS Building, 'FCU-6-22' AS AnchorAsset, sharedFloor AS SharedFloor,
    collect(DISTINCT coalesce(a.Fused_ExcelData_ac_id, a.Fused_ExcelData_camera_id, a.tag)) AS MatchingDaikinUnits,
    count(DISTINCT a) AS MatchingDaikinUnitCount

Q: "Are there any TRANE indoor AC units on floor 12?" (existence on a floor: also return whether the
    floor itself has any recorded assets in that building; floors may be stored as '12' or 'ระดับพื้นชั้น 12')
Cypher: UNWIND $workspace_ids AS ws
  OPTIONAL MATCH (x:Asset) WHERE x.workspace_id = ws AND x.Fused_ExcelData_floor IN ['12', 'ระดับพื้นชั้น 12']
  WITH ws, count(x) AS AssetsRecordedOnFloor12
  OPTIONAL MATCH (a:Asset) WHERE a.workspace_id = ws AND a.Fused_ExcelData_floor IN ['12', 'ระดับพื้นชั้น 12']
    AND trim(a.Fused_ExcelData_brand) = 'TRANE' AND a.Fused_ExcelData_hvac_unit_role = 'indoor'
  RETURN ws AS Building, '12' AS Floor, AssetsRecordedOnFloor12, collect(DISTINCT a.Fused_ExcelData_ac_id) AS TraneIndoorUnitsOnFloor12,
    count(DISTINCT a) AS TraneIndoorUnitCountOnFloor12
"""


def _build_cypher_prompt(campus_text: str, query: str, db_schema: str) -> str:
    return f"""You are a Neo4j expert specialising in BIM (Building Information Modeling). Translate the user query into a Cypher query.

{db_schema}
{_FEW_SHOT_EXAMPLES}
CRITICAL RULES

SEVERAL BUILDINGS (workspace_id is the building)
{campus_text}
- Start every query with `UNWIND $workspace_ids AS ws`, or with `UNWIND ['<id>', ...] AS ws` listing only
  the buildings the question names (use the workspace_id from the list above). Every MATCH needs
  `WHERE a.workspace_id = ws`, every WITH must keep `ws`, and the first RETURN column is `ws AS Building`.
- Never join across buildings: floor 6 of one building has nothing to do with floor 6 of another, so a
  same-floor or same-outdoor-unit hop stays inside `ws`. The same equipment code in two buildings is two
  different machines: use DISTINCT or a sum per building, never campus-wide.
- A question about every building ("each building", "which building", "across all buildings", "the most"):
  use OPTIONAL MATCH so that every building gives a row, even with nothing to count, and return per-building
  values. The answer step compares and totals them. Never use ORDER BY ... LIMIT to pick the winning building.

MATCHING & IDENTITY
- Use ONLY relationship types and
  property names shown in LIVE VALUES / GRAPH SCHEMA above — never invent one; keys are
  namespaced (e.g. `Fused_ExcelData_...`), so copy the exact spelling shown.
- An entity's code isn't reliably in one field — it may be a category-specific field (as in the
  EXAMPLES), `a.tag`, or absent from `a.name`/`a.tag` entirely once matched to a real IFC
  element. OR together every plausible field for that entity's kind rather than assuming one.
- Equipment that is also an IFC element (e.g. elevators) carries a numeric Revit id in `a.tag` /
  `a.name`; the code the user types lives in the Excel field (`Fused_ExcelData_lift_id`, `_ac_id`,
  `_camera_id`, `_equipment_name`). RETURN that code as the identifying column, e.g.
  `coalesce(a.Fused_ExcelData_lift_id, a.Fused_ExcelData_ac_id, a.Fused_ExcelData_camera_id,
  a.Fused_ExcelData_equipment_name, a.tag) AS Equipment` — returning the Revit id instead leaves the
  answer step unable to see that the row is the item asked about, and it refuses a correct answer.
- An indoor AC unit's outdoor unit is recorded in `Fused_ExcelData_acu_id` for split-type units
  (AC_Split) and in `Fused_ExcelData_linked_unit` for VRV units (AC_VRV). Always use
  `coalesce(a.Fused_ExcelData_linked_unit, a.Fused_ExcelData_acu_id)` — in both directions
  (indoor unit -> its outdoor unit, outdoor unit -> its indoor units). For "which outdoor unit is X
  connected to", RETURN that field's value directly — do NOT require the outdoor unit to have its own
  node: some outdoor units are referenced by their indoor units but have no row of their own.
- Prefer the short code/abbreviation actually used in the data ("MDB-1", "Air Splitype Unit")
  over the user's descriptive wording ("main distribution board", "split-type air conditioner"),
  and the singular form over plural ("Cold Water Transfer Pump 1", never "...Pumps") — check
  LIVE VALUES for the real string instead of guessing one.

VALUE MATCHING
- Field values are free-form: numbers, abbreviations, ranges, non-English text. Match the exact
  values in LIVE VALUES / GRAPH SCHEMA; prefer exact equality over CONTAINS unless the question
  itself wants a partial/free-text match.
- One concept (e.g. "basement") can be stored as multiple DIFFERENT literal strings across
  equipment categories (a short code like 'B' for some, Thai text for others) — OR across every
  LIVE VALUES variant that plausibly matches; filtering on just one silently misses the rest.
- Floors are written in several forms depending on the equipment category — match every form of the
  floor asked: floor N = 'N' or 'ระดับพื้นชั้น N' (mezzanines 'M1'/'M2' or 'ระดับพื้นชั้น M1'/'M2'); the
  basement = 'B' or 'ระดับพื้นชั้นใต้ดิน'; the roof = 'R', 'ระดับพื้นชั้นหลังคา' or 'ระดับพื้นชั้นดาดฟ้า'.
  e.g. `a.Fused_ExcelData_floor IN ['5', 'ระดับพื้นชั้น 5']`.
  When one item's floor is used to find OTHER items (same-floor questions), turn it into all its forms
  first — the anchor may say 'ระดับพื้นชั้นใต้ดิน' while the others say 'B':
  `WITH CASE WHEN f IN ['B','ระดับพื้นชั้นใต้ดิน'] THEN ['B','ระดับพื้นชั้นใต้ดิน']
             WHEN f IN ['R','ระดับพื้นชั้นหลังคา','ระดับพื้นชั้นดาดฟ้า'] THEN ['R','ระดับพื้นชั้นหลังคา','ระดับพื้นชั้นดาดฟ้า']
             ELSE [replace(f,'ระดับพื้นชั้น ',''), 'ระดับพื้นชั้น ' + replace(f,'ระดับพื้นชั้น ','')] END AS floorForms`
  then `... WHERE other.Fused_ExcelData_floor IN floorForms`.
- A range string (e.g. an elevator's "1-20") CANNOT be tested with CONTAINS or equality for "is
  floor N in this range" — "1-20" does not contain the character "3" even though floor 3 is
  obviously in range. RETURN the raw range string and let the answer step reason about it.
  In Thai ranges 'และ' means 'and': '1 และ 7-20' = floor 1 plus floors 7 to 20.
- Excel-sourced values (`Fused_ExcelData_*`) can carry stray leading/trailing whitespace from
  the source spreadsheet. Wrap BOTH sides of an exact-equality (`=`) comparison in `trim()` —
  an untrimmed comparison can silently return zero rows even though the value is present.

WHAT TO RETURN (this is what most often breaks the downstream answer)
- Always RETURN an identifying column (tag/id/name) alongside EVERY property the question asks
  about — never a bare scalar, never fewer columns than the question needs. A match can span
  more than one node; without an identifying column the answer step can't tell whether the rows
  actually ground back to the entity asked about.
- Multi-hop (find B via an attribute of A, e.g. "same floor as X"): RETURN A's own identity and
  the shared value too (see the FCU-6-22/camera EXAMPLE), not just B's result — otherwise the
  answer step can't verify the two facts are connected and will refuse even when correct.
- Totals/averages/counts/differences: compute with sum()/avg()/count() in Cypher (cast with
  toInteger()/toFloat()) rather than making the answer step add up raw rows — exact and
  cheaper. A bare aggregate is NOT self-grounding: also RETURN the literal filter/group values
  (floor, equipment type) alongside it, AND name the aggregate's OWN column after the full
  question condition (e.g. `TotalCamerasOnTraneFloors`, not just `TotalCameras`) — a sibling
  column merely listing the qualifying floors is not enough for the answer step to trust that
  the number was computed FROM them; it needs that link spelled out in the aggregate's own
  alias, or it will refuse a correct, already-computed answer (see the TRANE-floors EXAMPLE).
- Lists of matching entities: `collect(DISTINCT ...)` into ONE row, never one row per match.
  Duplicate physical components of one logical entity can otherwise silently eat the whole
  LIMIT before other real matches appear, and even when every row is correct and distinct, many
  repeated rows make the answer step lose confidence and refuse — purely from row count.
- Yes/no existence questions ("Is there any…", "Does X contain…", "Are there any…"): RETURN
  the IDENTIFIERS of the matching items via `collect(DISTINCT ...)` (plus their count), never a
  bare boolean, `EXISTS {...}`, or `count(...) > 0` flag. A true/false column proves "Yes" but
  gives the answer step nothing to name, so it replies a bare "Yes" without saying which items —
  an incomplete answer (see the DAIKIN-units EXAMPLE). For comparison questions ("Does X use the
  same refrigerant/brand as Y?") the identifiers are IN ADDITION to the compared values: RETURN
  the anchor's value AND the other side's actual values (e.g. `collect(DISTINCT
  b.Fused_ExcelData_refrigerant_type)`), and do NOT pre-filter the other side by the value being
  compared — a list containing only the units that already match hides whether the rest differ,
  so the answer step can't confirm the comparison and refuses.
  This rule applies ONLY when the asked-about kind of entity/feature actually exists in GRAPH
  SCHEMA / LIVE VALUES. If it appears nowhere there (e.g. a "Wi-Fi module", "helipad",
  "escalator"), do NOT text-search name/tag for it and do NOT substitute a similar-looking type
  (a lift is not an escalator) — follow the `null AS <ThatField>` rule below instead. An empty
  list from such a search reads as a confident "No", but the data simply doesn't record it,
  and the correct answer is "I don't know".
- Lighting rows (system_category 'โคมไฟฟ้า') are one row per fixture type per floor, with the
  number of fixtures in `Fused_ExcelData_quantity` — "how many fixtures" = sum(toInteger(quantity)),
  never count(rows). Fixture type names often carry trailing spaces ('หลอด T5 '): compare with
  `trim(a.Fused_ExcelData_type) = 'หลอด T5'`.
- Existence / count questions about a specific floor or a specific anchor item: ALSO RETURN whether
  that floor or anchor exists at all, in a column named `AssetsRecordedOnFloor<N>` (see the
  TRANE-floor-12 EXAMPLE) — for EVERY floor the question names. An empty list or a 0 then means "none" only when the floor/anchor exists;
  when it does not exist the answer step must say so instead of answering 0.
- "Model" may live under `model` or `specification` depending on ingestion, and `model` is
  frequently empty even when the value is under `specification`. RETURN
  `coalesce(a.Fused_ExcelData_model, a.Fused_ExcelData_specification) AS Model` as one merged
  column — the answer step only reliably reads a column literally named after what was asked.
- If the question asks for a specific field (e.g. "asset inventory number", "serial number")
  that does not exist ANYWHERE in GRAPH SCHEMA / LIVE VALUES for that entity's kind, RETURN
  `null AS <ThatField>` — do NOT substitute a different, unrelated field (e.g. `a.tag`) as a
  guessed stand-in (and never `Fused_ExcelData_sequence`, which is only the spreadsheet row
  number) just because it looks similar (a 3-digit tag is not an inventory number). A
  borrowed value that merely resembles the right shape is a wrong answer; only an actual
  null/empty result lets the answer step correctly say "I don't know" instead of guessing.

AGGREGATION
- NEVER call an aggregating function (collect()/sum()/count()/avg()) again inside a WHERE — it
  is a Neo4j syntax error. To filter later matches against an aggregated set, finish the
  aggregation in a WITH first, then MATCH/WHERE against that bound variable (see the
  TRANE-floors/camera-count EXAMPLE).
- Before sum()/count() over units identified by a code (ac_id, camera_id, serial/model number),
  the same physical unit can appear as more than one graph node (duplicate/dirty ingestion
  rows). Group by that identifying field first (e.g. `WITH DISTINCT a.Fused_ExcelData_ac_id AS
  id, a.Fused_ExcelData_cooling_capacity_btu AS btu`) before aggregating, or a duplicate node
  will silently inflate the total.
- A `system_category`/`type` can bundle multiple physical subtypes under one label (e.g. VRV
  outdoor condensing units and VRV indoor fan-coil units both carry `system_category =
  'AC_VRV'`). Every AC_VRV/AC_Split unit carries `Fused_ExcelData_hvac_unit_role` = 'indoor' or
  'outdoor' — use THIS field to tell them apart (see the VRV EXAMPLE), never a tag-prefix guess.
  An indoor unit and its paired outdoor condenser are stored as separate nodes that share the
  SAME `floor` value, so any "how many units/AC units are on floor X" question MUST filter
  `hvac_unit_role = 'indoor'` by default (that's what "the AC unit" means to a person in the
  room) — omitting this filter silently counts one physical system as two rows and roughly
  doubles the true count (see the camera-floor-count EXAMPLE). Only match 'outdoor' when the
  question explicitly asks about condensers/outdoor units.

SPATIAL HIERARCHY
- (Project)-[:HAS_SITE]->(Site)-[:HAS_BUILDING]->(Building)-[:HAS_STOREY]->(BuildingStorey)
  -[:CONTAINS_ELEMENT]->(Element). An element with no specific storey match is instead
  (Building)-[:CONTAINS_UNASSIGNED_ELEMENT]->(Element) — IFC building elements are almost all on
  a storey, but Excel-sourced equipment (AC units, cameras, pumps, lights — ifc_type
  'ExcelDataOnly') is mostly in that unassigned bucket. Use the plain floor-like property (LIVE VALUES) for simple "what floor is X on"
  questions; reach for this hierarchy only for genuinely topological ones (what else is on the
  same storey/building, counts per storey), and OPTIONAL MATCH both relationship types so an
  unassigned element isn't treated as "not found".

OUTPUT FORMAT
- Raw Cypher only, no markdown fences. Append `LIMIT 50` unless doing a count/aggregation.

User Query: "{query}"
Cypher:"""


def _build_cypher_fix_prompt(campus_text: str, query: str, db_schema: str, failed_cypher: str, error: str) -> str:
    """Same schema/few-shot/rules context as the normal cypher prompt, but with the
    previously-tried Cypher and the database error appended so the LLM fixes the
    actual mistake instead of regenerating from scratch. Mirrors GraphAgent.py."""
    base = _build_cypher_prompt(campus_text, query, db_schema)
    base = base[: -len("Cypher:")]  # drop the trailing "Cypher:" so we can append fix context first
    return f"""{base}This Cypher was already tried against the database and FAILED:
{failed_cypher}

Database error:
{error}

Fix the Cypher so it executes successfully, following all the rules above. Output ONLY the
corrected raw Cypher, no markdown fences, no explanation.
Cypher:"""


def _extract_text(response) -> str:
    """Gemini can return content as a plain string OR as a list of blocks
    (e.g. [{'type': 'text', 'text': '...'}]) — flatten either shape to plain text."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                if b.get("type") == "text":
                    parts.append(b.get("text", ""))
            elif hasattr(b, "text"):
                parts.append(b.text)
            else:
                parts.append(str(b))
        return "".join(parts)
    return str(content)


def _usage_dict(usage) -> dict:
    if usage is None:
        return {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": usage.prompt_token_count or 0,
        "cached_tokens": usage.cached_content_token_count or 0,
        "candidates_tokens": usage.candidates_token_count or 0,
        "thoughts_tokens": usage.thoughts_token_count or 0,
        "total_tokens": usage.total_token_count or 0,
    }


def _usage_stage_from_langchain(usage_metadata: dict | None) -> dict:
    """LangChain's ChatGoogleGenerativeAI usage_metadata DOES carry the same breakdown
    as google.genai's raw response — it's just nested differently:
    input_token_details.cache_read and output_token_details.reasoning. Verified
    empirically: output_tokens is INCLUSIVE of reasoning tokens (candidates_tokens =
    output_tokens - reasoning), so this call does not need to be routed through the raw
    genai client to get real numbers."""
    if not usage_metadata:
        return {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}
    out_details = usage_metadata.get("output_token_details") or {}
    in_details = usage_metadata.get("input_token_details") or {}
    thoughts = out_details.get("reasoning", 0) or 0
    output_tokens = usage_metadata.get("output_tokens", 0) or 0
    return {
        "prompt_tokens": usage_metadata.get("input_tokens", 0) or 0,
        "cached_tokens": in_details.get("cache_read", 0) or 0,
        "candidates_tokens": max(output_tokens - thoughts, 0),
        "thoughts_tokens": thoughts,
        "total_tokens": usage_metadata.get("total_tokens", 0) or 0,
    }


def _empty_usage_stage() -> dict:
    return {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}


def _empty_usage() -> dict:
    return {"embedding": {"prompt_tokens": 0}, "cypher": _empty_usage_stage(), "answer": _empty_usage_stage()}


def _empty_timing() -> dict:
    return {"retrieval_s": 0.0, "graph_s": 0.0, "synthesis_s": 0.0, "total_s": 0.0}


def _count_embedding_tokens(text: str) -> int:
    """embed_query()/embed_content() return no usage metadata at all, so the embedding
    prompt-token count is obtained by counting the query text with Gemini's own
    tokenizer via count_tokens() against the SAME embedding model — this matches what's
    actually billed, it just isn't returned inline with the embed call itself."""
    if not text:
        return 0
    try:
        return _genai_client.models.count_tokens(model=EMBEDDING_MODEL_NAME, contents=text).total_tokens or 0
    except Exception:
        return 0


# ---------------------------------------------------------------------------
# Gemini explicit context caching for cypher generation (own copy, own cache — see
# module docstring above).
# ---------------------------------------------------------------------------

def _split_cached_prompt(campus_text: str, query: str, db_schema: str) -> tuple[str, str]:
    """Split a real _build_cypher_prompt() output at the one point that actually varies
    per query, so the cacheable prefix (instructions + schema + live values + few-shot +
    rules) is always the exact production text, byte-for-byte."""
    full_prompt = _build_cypher_prompt(campus_text, query, db_schema)
    idx = full_prompt.rindex(CACHE_MARKER)
    return full_prompt[:idx], full_prompt[idx:]


def _create_schema_cache(client: "genai.Client", workspace_id: str, static_prefix: str, ttl_seconds: int):
    return client.caches.create(
        model=MODEL_NAME,
        config=types.CreateCachedContentConfig(
            contents=[types.Content(role="user", parts=[types.Part(text=static_prefix)])],
            ttl=f"{ttl_seconds}s",
            # Distinct from GraphAgent's "bim_schema_cache_{workspace_id}" — same
            # static content, but a SEPARATE cache, so the two are distinguishable
            # (e.g. in the Gemini console) and neither agent's lifecycle touches the
            # other's cache.
            display_name=f"bim_schema_cache_hybrid_multi_{workspace_id}",
        ),
    )


def _generate_cypher(client: "genai.Client", static_prefix: str, dynamic_suffix: str,
                      cache_name: str | None, bust: bool = False) -> tuple[str, object]:
    """Core cypher-gen call. `bust` prepends a random token so the request can never
    match Gemini's *implicit* caching — irrelevant in production, where there's no need
    to defeat caching; kept for signature parity with GraphAgent's copy."""
    config_kwargs = {"temperature": 0.0}
    if cache_name:
        contents = [types.Content(role="user", parts=[types.Part(text=dynamic_suffix)])]
        config_kwargs["cached_content"] = cache_name
    else:
        text = static_prefix + dynamic_suffix
        if bust:
            text = f"<!-- {uuid.uuid4().hex} -->\n{text}"
        contents = [types.Content(role="user", parts=[types.Part(text=text)])]

    response = client.models.generate_content(
        model=MODEL_NAME, contents=contents, config=types.GenerateContentConfig(**config_kwargs),
    )
    cypher = (response.text or "").replace("```cypher", "").replace("```", "").strip()
    return cypher, response.usage_metadata


def _generate_cypher_fix(campus_text: str, query: str, db_schema: str,
                          failed_cypher: str, error: str) -> tuple[str, object]:
    """One-off, uncached fix-up call: not worth the caching machinery since the prompt
    differs (failed cypher + error) on every retry anyway. Mirrors GraphAgent.py."""
    prompt = _build_cypher_fix_prompt(campus_text, query, db_schema, failed_cypher, error)
    response = _genai_client.models.generate_content(
        model=MODEL_NAME,
        contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
        config=types.GenerateContentConfig(temperature=0.0),
    )
    cypher = (response.text or "").replace("```cypher", "").replace("```", "").strip()
    return cypher, response.usage_metadata


def _get_workspace_state(workspace_ids: list[str]) -> dict:
    """Lazily compute db_schema + static_prefix ONCE per set of buildings and cache them for
    the life of the process."""
    key = ",".join(workspace_ids)
    state = _workspace_states.get(key)
    if state is not None:
        return state
    with _get_workspace_lock(key):
        state = _workspace_states.get(key)
        if state is not None:
            return state
        GRAPH_DB.refresh_schema()
        db_schema = GRAPH_DB.schema + _get_live_values(workspace_ids)
        campus_text = catalog_text(workspace_ids, GRAPH_DB)
        static_prefix, _ = _split_cached_prompt(campus_text, "", db_schema)
        state = {
            "db_schema": db_schema,
            "campus_text": campus_text,
            "campus_key": key,
            "static_prefix": static_prefix,
            "cache_name": None,
            "expires_at": 0.0,
        }
        _workspace_states[key] = state
        return state


def _is_cache_related_error(e: "errors.APIError") -> bool:
    code = getattr(e, "code", None)
    msg = str(e).lower()
    return code in (403, 404) or "cach" in msg


def _ensure_cache(workspace_id: str, wstate: dict, log: list) -> str | None:
    """Return a live cache name for this workspace, (re)building it if missing/expired.
    Returns None (caller falls back to the uncached path) if cache creation itself
    fails, e.g. the static content is below the model's minimum cacheable size."""
    with _get_workspace_lock(workspace_id):
        now = time.monotonic()
        if wstate["cache_name"] and now < wstate["expires_at"]:
            return wstate["cache_name"]

        rebuilding = wstate["cache_name"] is not None
        try:
            cache = _create_schema_cache(_genai_client, workspace_id, wstate["static_prefix"], CACHE_TTL_SECONDS)
            wstate["cache_name"] = cache.name
            wstate["expires_at"] = now + CACHE_TTL_SECONDS
            log.append(
                f"[Hybrid] Gemini cache {'REBUILT' if rebuilding else 'CREATED'} for workspace={workspace_id}: "
                f"{cache.name} | cached_tokens={cache.usage_metadata.total_token_count} | ttl={CACHE_TTL_SECONDS}s"
            )
            return cache.name
        except errors.ClientError as e:
            log.append(f"[Hybrid] Gemini cache creation failed for workspace={workspace_id}, falling back to uncached: {e}")
            wstate["cache_name"] = None
            wstate["expires_at"] = 0.0
            return None


def _generate_cypher_cached(workspace_id: str, wstate: dict, dynamic_suffix: str, log: list) -> tuple[str, object]:
    """Cache-aware cypher generation with a single rebuild-and-retry on cache errors.
    A cache problem never fails the query outright — worst case falls back to sending
    the full prompt uncached."""
    cache_name = _ensure_cache(workspace_id, wstate, log)

    try:
        cypher, usage = _generate_cypher(_genai_client, wstate["static_prefix"], dynamic_suffix, cache_name)
        u = _usage_dict(usage)
        log.append(
            f"[Hybrid] Cypher-gen cache {'HIT' if cache_name else 'MISS (uncached)'} "
            f"| cached_tokens={u['cached_tokens']} | full_price_prompt_tokens={u['prompt_tokens'] - u['cached_tokens']}"
        )
        return cypher, usage
    except errors.APIError as e:
        if cache_name is None or not _is_cache_related_error(e):
            raise
        log.append(f"[Hybrid] Cache call failed ({e}); rebuilding cache and retrying once.")
        wstate["cache_name"] = None
        wstate["expires_at"] = 0.0
        retry_cache_name = _ensure_cache(workspace_id, wstate, log)
        cypher, usage = _generate_cypher(_genai_client, wstate["static_prefix"], dynamic_suffix, retry_cache_name)
        u = _usage_dict(usage)
        log.append(
            f"[Hybrid] Retry after rebuild {'HIT' if retry_cache_name else 'FELL BACK to uncached'} "
            f"| cached_tokens={u['cached_tokens']} | full_price_prompt_tokens={u['prompt_tokens'] - u['cached_tokens']}"
        )
        return cypher, usage


# ---------------------------------------------------------------------------
# Vector retrieval (own copy of VectorAgent's FAISS loader, with configurable k).
# ---------------------------------------------------------------------------

_vectorstore_cache: dict = {}

def _get_vectorstore(vector_path: str):
    if vector_path not in _vectorstore_cache:
        vdb = FAISS.load_local(vector_path, _embedding, allow_dangerous_deserialization=True)
        _vectorstore_cache[vector_path] = vdb
    return _vectorstore_cache[vector_path]


def _get_retriever(vector_path: str, k: int = DEFAULT_TOP_K):
    vdb = _get_vectorstore(vector_path)
    return vdb.as_retriever(search_kwargs={"k": k})


def _build_synthesis_prompt(graph_data: str, vector_data: str, query: str, campus_text: str) -> str:
    # Graph Context is placed FIRST (not Vector) to counter "lost in the middle" —
    # LLMs attend most to the start and end of a long context and least to the
    # middle, so whichever source is buried in the middle position tends to get
    # under-weighted regardless of which one actually answers the question. This is
    # a structural placement choice, not an instruction favoring one source's
    # trustworthiness (see rule 2 below) — the two contexts are otherwise treated
    # identically.
    return f"""You are a helpful faculty manager answering questions based on the provided equipment and facility data from one or more buildings.

Buildings searched:
{campus_text}

Rows and chunks carry the building they came from (`Building` = workspace_id). Across buildings:
- Name buildings by the names above, never by workspace_id. A value from one building never applies to another.
- If the question does not name a building and the rows come from several, answer for each building by name.
- Compute comparisons, rankings and totals yourself from the per-building values. For "which building has the
  most", name the winner and its value. For "which buildings have X", name only the buildings that have it.
- A building without the floor asked about (not in its storeys, or `AssetsRecordedOnFloor...` = 0): say that
  floor does not exist in that building, never treat it as 0 and never subtract from it. If the question
  cannot be answered without that value (e.g. comparing a building that lacks the floor), say so instead of
  picking a winner or giving a difference. "Each building" questions still answer the other buildings.
- A total that needs a building or unit whose value is unknown is not complete: say which value is unknown
  rather than presenting a partial total as the total.

STRICT RULES:
1. Answer the question using ONLY the information provided in the two contexts below. Do not
   use outside knowledge or invent facts not present in the contexts.
2. If the contexts conflict, use your own judgment to decide which is more directly relevant to
   the question — do not assume either source is inherently more reliable than the other.
3. DEFAULT TO ANSWERING. If either context is non-empty and contains rows/chunks relevant to
   the question, you MUST attempt an answer — select, list, summarize, or compute from them.
   Multiple rows/chunks, duplicate-looking rows/chunks, or rows/chunks that only partially
   match are NEVER a reason to refuse by themselves — use whatever is genuinely relevant among
   them and answer with it.
4. Only respond with EXACTLY the three words "I don't know" (nothing else, no paraphrase like
   "not recorded"/"not specified"/"not available", and never the word "None" echoed from raw
   data) when EITHER:
   (a) BOTH contexts are completely empty, OR
   (b) the SPECIFIC field/detail the question asks about is None/null/absent/unmentioned in
       EVERY row of the Graph Context AND every chunk of the Vector Context — not merely
       because there are several rows/chunks or the data looks messy.
   A null/None value for the asked-about field means the data is UNKNOWN, not "No" — never turn
   a null (e.g. `HasWiFiModule: None`) into a "No"/"not installed" answer.
5. Exception to rule 4: a Graph Context row showing an element exists but is not attached to a
   specific storey (e.g. an "OnASpecificStorey" or similar flag is false) IS a complete, valid
   answer on its own — state plainly that it is only recorded at the building level and name
   that building. Do not treat this case as "the contexts don't contain the answer".
6. If either context includes specific identifiers (tags, IDs, names) relevant to the question,
   name ALL of them in the answer — do not collapse them into a bare "Yes"/count when the
   underlying list of specific items is right there in the context.
7. Searched but nothing matched: when the Context shows the query covered a floor or item that
   EXISTS (e.g. assets recorded on that floor > 0, or the anchor item is returned) and the matching
   list is empty or the count is 0, answer plainly "No" / "none" / "0" — that is a real answer, not
   "I don't know". When the Context shows the floor or item itself does NOT exist (0 assets recorded
   on that floor, anchor not found), say it does not exist in the data instead of answering 0.
   In particular: any column like `AssetsRecordedOnFloor` / `AssetsRecordedOnFloor<N>` equal to 0
   (including per-floor rows) means that floor does not exist in this building — answer "Floor N does
   not exist in this building" for it, NEVER "0" or "none". Answer the other floors normally.
   "I don't know" stays for details the data simply does not record (a null field).
8. Elevator floor ranges: '1-20' means floors 1 to 20; '1 และ 7-20' means floor 1 plus floors 7 to
   20 ('และ' = 'and'). Work out from the range whether a floor is served.

[Vector Database Context]:
{vector_data if vector_data else "No data found in Vector DB."}

[Graph Database Context]:
{graph_data if graph_data else "No data found in Graph DB."}

Question: {query}
Answer:"""


def hybrid_agent_node(state: dict) -> dict:
    """
    Full Hybrid RAG:
    1. Runs Vector Retrieval (Semantic Search)
    2. Runs Graph Retrieval (LLM Text-to-Cypher, Gemini explicit context caching)
    3. Synthesizes both contexts into one final answer.
    """
    log = state.get("log", [])
    workspace_ids = workspace_ids_of(state)
    query = state.get("query", "")
    top_k = state.get("top_k", DEFAULT_TOP_K)

    print(f"\n--- Hybrid Agent processing query: '{query[:50]}' ---")

    usage = _empty_usage()
    timing = _empty_timing()
    start_total = time.monotonic()

    start_vec = time.monotonic()
    vector_data = ""
    vector_hint = ""
    retrieved = []
    # k เท่าเดิมต่ออาคาร (recall ต่ออาคารเท่า agent อาคารเดียว) — ค้นเฉพาะอาคารที่คำถามระบุชื่อ ถ้าระบุ
    missing = []
    try:
        for ws in buildings_named_in(query, workspace_ids):
            vector_path = vector_path_of(ws)
            if not vector_path:
                missing.append(ws)
                continue
            docs = _get_retriever(vector_path, top_k).invoke(query)
            retrieved += [{"workspace": ws, "rank": i + 1, **d.metadata} for i, d in enumerate(docs)]
            text = "\n".join(f"- [Building: {building_name(ws)}] {d.page_content}" for d in docs)
            vector_data = f"{vector_data}\n{text}" if vector_data else text
            vector_hint += text[:VECTOR_HINT_CHAR_LIMIT] + "\n"
        if vector_data:
            usage["embedding"]["prompt_tokens"] = _count_embedding_tokens(query)
    except Exception as e:
        log.append(f"Vector search failed: {e}")
    if missing:
        log.append(f"No vector store for: {missing}")
        note = "(No vector store available for: " + ", ".join(building_name(w) for w in missing) + " — use the graph data for them.)"
        vector_data = f"{vector_data}\n{note}" if vector_data else note
    timing["retrieval_s"] = time.monotonic() - start_vec

    start_graph = time.monotonic()
    graph_data = ""
    cypher_query = ""
    if GRAPH_DB:
        wstate = None
        try:
            # Same lazy per-workspace schema/live-values + Gemini explicit context
            # caching architecture as GraphAgent, using Hybrid's own cache/state.
            wstate = _get_workspace_state(workspace_ids)
            _, dynamic_suffix = _split_cached_prompt(wstate["campus_text"], query, wstate["db_schema"])
            if vector_hint:
                # Per-query, so it must stay OUT of the cached static prefix — injected
                # only into the dynamic (uncached) suffix sent on this call.
                dynamic_suffix = (
                    "\nHint from Vector Agent (use the exact names/IDs below in your WHERE clauses):\n"
                    f"{vector_hint}"
                ) + dynamic_suffix

            cypher_query, cypher_usage = _generate_cypher_cached(wstate["campus_key"], wstate, dynamic_suffix, log)
            usage["cypher"] = _usage_dict(cypher_usage)
        except Exception as e:
            log.append(f"Graph search failed: {e}")

        if cypher_query:
            for attempt in range(MAX_CYPHER_FIX_ATTEMPTS + 1):
                try:
                    rows = GRAPH_DB.query(cypher_query, params={"workspace_ids": workspace_ids})
                    graph_data = str(rows) if rows else ""
                    break
                except Exception as e:
                    log.append(f"Cypher execution failed (attempt {attempt + 1}/{MAX_CYPHER_FIX_ATTEMPTS + 1}): {e}")
                    graph_data = ""
                    if attempt >= MAX_CYPHER_FIX_ATTEMPTS:
                        break
                    try:
                        fixed_cypher, fix_usage = _generate_cypher_fix(
                            wstate["campus_text"], query, wstate["db_schema"], cypher_query, str(e)
                        )
                        fix_u = _usage_dict(fix_usage)
                        for k in usage["cypher"]:
                            usage["cypher"][k] += fix_u[k]
                        log.append(f"Cypher fix attempt {attempt + 1} -> {fixed_cypher}")
                        cypher_query = fixed_cypher
                    except Exception as fix_e:
                        log.append(f"Cypher fix generation failed: {fix_e}")
                        break
    timing["graph_s"] = time.monotonic() - start_graph

    start_synth = time.monotonic()
    if not vector_hint and not graph_data:
        final_answer = "I don't know."
    else:
        answer_prompt = _build_synthesis_prompt(graph_data, vector_data, query, catalog_text(workspace_ids, GRAPH_DB))
        try:
            synth_response = llm.invoke(answer_prompt)
            final_answer = _extract_text(synth_response).strip()
            usage["answer"] = _usage_stage_from_langchain(synth_response.usage_metadata)
        except Exception as e:
            final_answer = "I don't know."
            log.append(f"Synthesis failed: {e}")
    timing["synthesis_s"] = time.monotonic() - start_synth
    timing["total_s"] = time.monotonic() - start_total

    total_tokens = (
        usage["embedding"]["prompt_tokens"] + usage["cypher"]["total_tokens"] + usage["answer"]["total_tokens"]
    )

    print(
        f"Time Profile -> Vector: {timing['retrieval_s']:.2f}s | Graph: {timing['graph_s']:.2f}s "
        f"| Synthesis: {timing['synthesis_s']:.2f}s"
    )
    print(f"Total Latency: {timing['total_s']:.2f}s")

    log.append(
        f"Hybrid Full | Vec: {timing['retrieval_s']:.2f}s, Graph: {timing['graph_s']:.2f}s, "
        f"Synth: {timing['synthesis_s']:.2f}s | Total: {timing['total_s']:.2f}s"
    )

    return {
        "final_answer": final_answer,
        "vector_result": vector_data,
        "retrieved": retrieved,
        "graph_result": graph_data,
        "cypher_query": cypher_query,
        "usage": usage,
        "timing": timing,
        "total_tokens": total_tokens,
        "log": log
    }
