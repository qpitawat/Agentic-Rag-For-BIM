import argparse
import datetime
import json
import os
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_neo4j import Neo4jGraph

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Both schemas use workspace_id="chamchuri_01".
# Switch Neo4j instance before running each schema type:
#   consolidated instance → python test_graph.py --type consolidated
#   decomposed   instance → python test_graph.py --type decomposed
WORKSPACES = {
    "consolidated": "chamchuri_01",
    "decomposed":   "chamchuri_01",
}

RUNS_PER_QUERY = 5
OUTPUT_DIR = Path(__file__).parent / "Results"

# ---------------------------------------------------------------------------
# 5 Graph / Spatial Query Types
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Query design rationale — see graphtestquery.md for full explanation
#
# CONSOLIDATED_* queries exploit flat properties on a single :Asset node:
#   one MATCH returns all attributes without traversal.
#
# DECOMPOSED_* queries exploit shared :Property nodes:
#   pivot from a known value node directly to all connected :Asset nodes
#   without scanning the full graph.
# ---------------------------------------------------------------------------

QUERIES = [
    # ── Consolidated advantage (flat props — no traversal needed) ───────────
    {
        "id": 1,
        "category": "consolidated_multi_attr_fetch",
        "question": "What are all the specs of FCU-M2-04?",
        # C wins: 1 node touch returns all flat props (brand, BTU, refrigerant, floor, year)
    },
    {
        "id": 2,
        "category": "consolidated_brand_filter_multi_return",
        "question": "Which DAIKIN air conditioners are in the building? Show their floor and BTU.",
        # C wins: WHERE a.brand='DAIKIN' then RETURN a.floor, a.cooling_capacity_btu — inline
    },
    {
        "id": 3,
        "category": "consolidated_multi_condition_filter",
        "question": "Which R410A air conditioners have a BTU above 30000? Show their name and floor.",
        # C wins: 2-condition WHERE on same node — no join
    },
    {
        "id": 4,
        "category": "consolidated_class_brand_count",
        "question": "How many Panasonic cameras are there in total?",
        # C wins: WHERE a.brick_class='Camera' AND a.brand='Panasonic' — 1-pass count
    },
    {
        "id": 5,
        "category": "consolidated_two_node_compare",
        "question": "Compare FCU-M2-01 and FCU-M2-02 — what are their BTU, brand, and refrigerant type?",
        # C wins: 2 nodes, flat props returned directly, no traversal
    },

    # ── Decomposed advantage (pivot via shared Property node) ───────────────
    {
        "id": 6,
        "category": "decomposed_floor_pivot",
        "question": "What equipment is on floor M2?",
        # D wins: floor='M2' Property node → traverse to all connected Assets directly
    },
    {
        "id": 7,
        "category": "decomposed_floor_frequency",
        "question": "Which floor has the most cameras? Show the top 3.",
        # D wins: count incoming edges on each floor Property node — avoids full Asset scan
    },
    {
        "id": 8,
        "category": "decomposed_acu_sibling",
        "question": "Which AC units share the same outdoor unit as FCU-M2-04?",
        # D wins: pivot from shared acu_id Property node to all connected Assets
    },
    {
        "id": 9,
        "category": "decomposed_floor_class_count",
        "question": "How many pumps are in the basement?",
        # D wins: floor Property node for basement → count connected Equipment Assets
    },
    {
        "id": 10,
        "category": "decomposed_same_floor_as",
        "question": "What other equipment is on the same floor as CEN88-CAM-1A-01?",
        # D wins: find floor Property of CEN88-CAM-1A-01 → traverse to siblings directly
    },
]

# ---------------------------------------------------------------------------
# Schema descriptions — one per graph type
# ---------------------------------------------------------------------------

SCHEMA_DECOMPOSED = """
=== SCHEMA: DECOMPOSED GRAPH (workspace: chamchuri_01) ===

NODE: (:Asset {global_id, workspace_id, ifc_type, brick_class})
  - Asset has NO "name" property directly.
  - ifc_type: e.g. "IfcBeam", "ExcelDataOnly", "IfcBuildingElementProxy"
  - brick_class: Camera | Fan_Coil_Unit | VRF_Terminal_Unit | Elevator |
      Wall | Floor_Slab | Beam | Column | Structural_Member | Door | Window |
      Stair | Roof | Equipment | Floor | Building | Site | HVAC_Terminal |
      Distribution_Port | Covering | Curtain_Wall | Railing | Plate | Opening

RELATIONSHIPS FROM (:Asset):
  -[:NAME]->(:Name {value, workspace_id})          -- element display name
  -[:TAG]->(:Tag {value, workspace_id})             -- equipment code / tag
  -[:HAS_PROPERTY {key, source}]->(:Property {key, value, workspace_id})
      source = "ifc"   → IFC Pset property, key format: "Pset_X.PropertyName"
      source = "excel" → BMS/Excel property
      Excel keys: floor | brand | cooling_capacity_btu | refrigerant_type |
                  acu_id | model | type | sequence | equipment_name |
                  installation_year | system_category | camera_id | ac_id | lift_id
  -[:LOCATED_IN]->(:Asset {ifc_type:"IfcBuildingStorey"})  -- IFC spatial (structural elements only)
  -[:CONNECTED_TO]->(:Asset)                         -- MEP connectivity

CRITICAL LOOKUP RULES:
1. Equipment by ID/code → search NAME node or TAG node (never Asset.name, it doesn't exist):
     MATCH (a:Asset {workspace_id:$workspace_id})-[:TAG]->(t)
     WHERE toLower(t.value) CONTAINS toLower('FCU-M2-04')
   or:
     MATCH (a:Asset {workspace_id:$workspace_id})-[:NAME]->(n)
     WHERE toLower(n.value) CONTAINS toLower('FCU-M2-04')

2. Floor for Excel/BMS equipment (brick_class: Fan_Coil_Unit, Camera, Elevator, VRF_Terminal_Unit):
     Use HAS_PROPERTY {key:"floor"} — values are plain strings like "1","2","15","M1","M2","Lift"
     MATCH (a)-[r:HAS_PROPERTY]->(p) WHERE r.key = "floor" AND p.value = "1"
   For Elevator, floor is a range string like "1-20" or "1 ถึง 7-20" — use CONTAINS to check.

3. Floor for IFC structural elements (Beam, Column, Wall etc.):
     Use LOCATED_IN → IfcBuildingStorey → NAME node
     MATCH (a)-[:LOCATED_IN]->(f:Asset)-[:NAME]->(fn) WHERE fn.value CONTAINS "ชั้น 1"

4. "Pump" does NOT exist as a brick_class. Pumps appear as brick_class = "Equipment"
     with HAS_PROPERTY {key:"equipment_name"} value CONTAINS "Pump".
     Pump floor values are Thai text strings:
       "ระดับพื้นชั้นหลังคา" = roof floor
       "ระดับพื้นชั้นใต้ดิน" = basement floor
     For roof pumps: WHERE toLower(pf.value) CONTAINS "หลังคา"

5. Elevator (brick_class = "Elevator") brand is stored as HAS_PROPERTY {key:"brand"}.
     Floor coverage is stored as a RANGE STRING in HAS_PROPERTY {key:"floor"}:
       examples: "1-20", "1-7", "1 และ 7-20"
     All elevators in this building have brand = "MITSUBISHI".
     For "floor 15": return all elevators with their floor ranges so the user can see coverage.
       WHERE pf.value CONTAINS "15" will only match if "15" appears as a literal substring.
       Safer: return all elevators and their floor_range, let user interpret.
"""

SCHEMA_CONSOLIDATED = """
=== SCHEMA: CONSOLIDATED GRAPH (workspace: chamchuri_01) ===

NODE: (:Asset) — the ONLY node label. ALL data is flat on this node.

Properties present on EVERY Asset:
  global_id (string), workspace_id (string), name (string),
  tag (string), ifc_type (string), brick_class (string), excel_fused (boolean)

Properties for Excel/BMS equipment (when excel_fused = true):
  floor            -- floor level: "1","2","M1","M2","Lift", or Thai text
  brand            -- manufacturer name e.g. "MITSUBISHI", "DAIKIN", "TRANE"
  cooling_capacity_btu
  refrigerant_type -- e.g. "R410A", "R22"
  acu_id, linked_unit, ac_id, lift_id, camera_id
  model, specification, type, system_category
  sequence, equipment_name, installation_year

IFC Pset properties (dot replaced by underscore):
  e.g. Pset_BeamCommon_LoadBearing, Pset_MemberCommon_Reference

RELATIONSHIPS:
  (:Asset)-[:LOCATED_IN]->(:Asset {ifc_type:"IfcBuildingStorey"})
  (:Asset)-[:CONNECTED_TO]->(:Asset)

brick_class values:
  Camera | Fan_Coil_Unit | VRF_Terminal_Unit | Elevator |
  Wall | Floor_Slab | Beam | Column | Structural_Member | Door | Window |
  Stair | Roof | Equipment | Floor | Building | Site |
  HVAC_Terminal | Distribution_Port | Covering | Curtain_Wall | Railing | Plate | Opening

LOOKUP RULES:
1. All properties are directly on Asset — no traversal needed for name/tag/floor/brand:
     MATCH (a:Asset {workspace_id:$workspace_id}) WHERE toLower(a.name) CONTAINS 'fcu-m2-04'
     MATCH (a:Asset {workspace_id:$workspace_id}) WHERE a.tag = 'FCU-M2-04'

2. Floor for Excel/BMS equipment (FCU, Camera, Elevator):
     Direct property: WHERE a.floor = '1'   or   WHERE a.floor CONTAINS 'M2'
     Roof floor (Thai): WHERE a.floor CONTAINS 'หลังคา'
     Basement (Thai):   WHERE a.floor CONTAINS 'ใต้ดิน'

3. Floor for IFC structural elements (Beam, Wall etc.) — use LOCATED_IN:
     MATCH (a)-[:LOCATED_IN]->(f:Asset) WHERE f.name CONTAINS 'ชั้น 1'

4. Pumps: brick_class = 'Equipment' + equipment_name CONTAINS 'Pump'
     (no dedicated Pump brick_class exists in this dataset)

5. Elevator floors are range strings: "1-20", "1-7", "1 และ 7-20"
     All elevators in this building have brand = 'MITSUBISHI'.
     Return all elevators with their floor range and let user interpret coverage.
"""

# ---------------------------------------------------------------------------
# Prompt builder
# ---------------------------------------------------------------------------

_RULES = """
RULES (must follow every time):
1. WORKSPACE ISOLATION — every MATCH/MERGE MUST include {workspace_id: $workspace_id}.
2. Use toLower(x) CONTAINS toLower('keyword') for fuzzy text matching.
3. Return raw Cypher ONLY — no markdown, no code fences, no explanation.
4. Add LIMIT 50 unless the query explicitly asks for counts/aggregates.
"""


def build_prompt(question: str, schema: str, db_schema: str) -> str:
    return (
        "You are a Neo4j expert specialising in BIM (Building Information Modeling).\n"
        "Translate the user query into Cypher using ONLY the schema below.\n\n"
        f"{schema}\n"
        f"Live DB schema snapshot:\n{db_schema}\n\n"
        f"{_RULES}\n"
        f'User Query: "{question}"\n'
        "Cypher:"
    )


# ---------------------------------------------------------------------------
# Response content helper — Gemini 2.5 returns list[ContentBlock], not str
# ---------------------------------------------------------------------------

def _response_text(response) -> str:
    """Extract plain text from an LLM response regardless of content format."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif hasattr(block, "text"):
                parts.append(block.text)
            elif isinstance(block, dict):
                parts.append(block.get("text", ""))
        return "".join(parts)
    return str(content)


# ---------------------------------------------------------------------------
# Token extraction helper
# ---------------------------------------------------------------------------

def _extract_tokens(response) -> dict:
    """
    Extract token counts from an AIMessage.

    Gemini returns usage_metadata as a dict:
      {'input_tokens': N, 'output_tokens': N, 'total_tokens': N,
       'input_token_details': {'cache_read': N},
       'output_token_details': {'reasoning': N}}
    """
    out: dict = {
        "tokens_input": None,
        "tokens_output": None,
        "tokens_total": None,
        "tokens_reasoning": None,
        "tokens_cache_read": None,
    }
    usage = getattr(response, "usage_metadata", None)
    if not isinstance(usage, dict):
        return out

    out["tokens_input"]  = usage.get("input_tokens")
    out["tokens_output"] = usage.get("output_tokens")
    out["tokens_total"]  = usage.get("total_tokens")

    in_details  = usage.get("input_token_details") or {}
    out_details = usage.get("output_token_details") or {}
    out["tokens_cache_read"] = in_details.get("cache_read")
    out["tokens_reasoning"]  = out_details.get("reasoning")

    return out


# ---------------------------------------------------------------------------
# Single-run executor
# ---------------------------------------------------------------------------

def run_single(
    llm: ChatGoogleGenerativeAI,
    graph_db: Neo4jGraph,
    question: str,
    schema: str,
    workspace_id: str,
) -> dict:
    """Generate Cypher via LLM then execute it. Returns a metrics dict."""
    rec: dict = {
        "cypher": "",
        "llm_time_sec": None,
        "exec_time_sec": None,
        "total_time_sec": None,
        "result_count": None,
        "result_sample": "",
        "tokens_input": None,
        "tokens_output": None,
        "tokens_total": None,
        "tokens_reasoning": None,
        "tokens_cache_read": None,
        "error": "",
    }

    db_schema = graph_db.schema
    prompt = build_prompt(question, schema, db_schema)

    # -- LLM call -------------------------------------------------------
    t0 = time.monotonic()
    try:
        response = llm.invoke(prompt)
        rec["llm_time_sec"] = round(time.monotonic() - t0, 3)
        rec.update(_extract_tokens(response))
        cypher = _response_text(response).replace("```cypher", "").replace("```", "").strip()
        rec["cypher"] = cypher
    except Exception as e:
        rec["llm_time_sec"] = round(time.monotonic() - t0, 3)
        rec["error"] = f"LLM: {e}"
        rec["total_time_sec"] = rec["llm_time_sec"]
        return rec

    # -- Neo4j execution ------------------------------------------------
    t1 = time.monotonic()
    try:
        results = graph_db.query(cypher, params={"workspace_id": workspace_id})
        rec["exec_time_sec"] = round(time.monotonic() - t1, 3)
        rec["result_count"] = len(results) if results else 0
        rec["result_sample"] = json.dumps(
            results[:10], ensure_ascii=False, default=str
        ) if results else "[]"
    except Exception as e:
        rec["exec_time_sec"] = round(time.monotonic() - t1, 3)
        rec["error"] = f"Cypher: {e}"

    rec["total_time_sec"] = round(
        (rec["llm_time_sec"] or 0) + (rec["exec_time_sec"] or 0), 3
    )
    return rec


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def evaluate(graph_type: str) -> pd.DataFrame:
    workspace_id = WORKSPACES[graph_type]
    schema = SCHEMA_DECOMPOSED if graph_type == "decomposed" else SCHEMA_CONSOLIDATED

    print(f"\n{'='*64}")
    print(f"  Graph type : {graph_type.upper()}")
    print(f"  Workspace  : {workspace_id}")
    print(f"  Queries    : {len(QUERIES)}  ×  {RUNS_PER_QUERY} runs")
    print(f"{'='*64}")

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        temperature=0,
        google_api_key=os.getenv("Gemini_key"),
    )
    graph_db = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
    )

    rows = []
    for q in QUERIES:
        print(f"\n  Q{q['id']} [{q['category']}]")
        print(f"     {q['question']}")
        for run in range(1, RUNS_PER_QUERY + 1):
            print(f"     run {run}/{RUNS_PER_QUERY}...", end=" ", flush=True)

            rec = run_single(llm, graph_db, q["question"], schema, workspace_id)

            rows.append({
                "graph_type":        graph_type,
                "query_id":          q["id"],
                "query_category":    q["category"],
                "run":               run,
                "question":          q["question"],
                "cypher":            rec["cypher"],
                "llm_time_sec":      rec["llm_time_sec"],
                "exec_time_sec":     rec["exec_time_sec"],
                "total_time_sec":    rec["total_time_sec"],
                "result_count":      rec["result_count"],
                "result_sample":     rec["result_sample"],
                "tokens_input":      rec["tokens_input"],
                "tokens_output":     rec["tokens_output"],
                "tokens_total":      rec["tokens_total"],
                "tokens_reasoning":  rec["tokens_reasoning"],
                "tokens_cache_read": rec["tokens_cache_read"],
                "error":             rec["error"],
            })

            if rec["error"]:
                print(f"ERR  {rec['error'][:60]}")
            else:
                print(
                    f"OK   total={rec['total_time_sec']:.2f}s"
                    f"  (llm={rec['llm_time_sec']:.2f}s"
                    f"  exec={rec['exec_time_sec']:.2f}s)"
                    f"  rows={rec['result_count']}"
                    + (f"  tok={rec['tokens_total']}" if rec["tokens_total"] else "")
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Save to xlsx
# ---------------------------------------------------------------------------

def save(df: pd.DataFrame, graph_type: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"eval_{graph_type}_{ts}.xlsx"

    with pd.ExcelWriter(out, engine="openpyxl") as writer:

        # Sheet 1: raw — all 25 rows
        df.to_excel(writer, sheet_name="raw", index=False)

        # Sheet 2: summary — mean ± std per query
        numeric = ["llm_time_sec", "exec_time_sec", "total_time_sec",
                   "tokens_input", "tokens_output", "tokens_total",
                   "tokens_reasoning", "tokens_cache_read"]
        agg = {c: ["mean", "std"] for c in numeric if c in df.columns}
        agg["run"] = "count"
        agg["error"] = lambda x: (x != "").sum()

        summary = (
            df.groupby(["query_id", "query_category", "question"])
            .agg(agg)
            .reset_index()
        )
        # Flatten MultiIndex columns
        summary.columns = [
            "_".join(filter(None, c)) if isinstance(c, tuple) else c
            for c in summary.columns
        ]
        summary = summary.rename(columns={
            "run_count": "runs",
            "error_<lambda>": "error_count",
        })
        summary.to_excel(writer, sheet_name="summary", index=False)

        # Sheet 3: cypher_samples — first successful Cypher per query
        ok = df[df["error"] == ""].copy()
        if not ok.empty:
            samples = (
                ok.sort_values("run")
                .groupby("query_id")
                .first()
                .reset_index()[["query_id", "query_category", "question", "cypher"]]
            )
        else:
            samples = df[["query_id", "query_category", "question", "cypher"]].head(0)
        samples.to_excel(writer, sheet_name="cypher_samples", index=False)

        # Auto-width columns in all sheets
        for sheet in writer.sheets.values():
            for col in sheet.columns:
                max_len = max(
                    (len(str(cell.value)) for cell in col if cell.value), default=10
                )
                sheet.column_dimensions[col[0].column_letter].width = min(max_len + 2, 80)

    print(f"\n  Saved → {out.resolve()}")
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate Neo4j graph query performance")
    parser.add_argument(
        "--type",
        choices=["decomposed", "consolidated", "both"],
        default="both",
        help="Graph schema to evaluate (default: both)",
    )
    args = parser.parse_args()

    graph_types = (
        ["decomposed", "consolidated"] if args.type == "both" else [args.type]
    )

    for gt in graph_types:
        df = evaluate(gt)
        save(df, gt)

    print("\nAll done.")
