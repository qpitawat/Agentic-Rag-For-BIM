"""
bench_schema_exec.py
====================
Isolate the GRAPH's traversal cost from the LLM.

The existing test_graph.py measures total = llm_time + exec_time, where ~98% is
LLM Cypher generation. That cannot answer "which schema traverses faster" because
the schema's execution cost (0.05-0.3s) is dwarfed by the 6-9s LLM step.

This script removes the LLM entirely. For each query it runs a HAND-WRITTEN Cypher
pair (one per schema) and measures:
  - dbHits  : total database accesses from PROFILE  -> the real, deterministic
              traversal-cost metric (independent of network jitter)
  - exec_ms : median wall-clock over N runs (after a warmup) -> practical latency
  - rows    : result size (sanity check against ground truth)

It also runs a SCHEMA HEALTH CHECK that decides whether the decomposed design is
even *capable* of its intended advantage (see check_property_dedup).

Run against each schema's Neo4j instance separately:
    python bench_schema_exec.py --type consolidated
    python bench_schema_exec.py --type decomposed
"""

import argparse
import datetime
import os
import statistics
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from neo4j import GraphDatabase

load_dotenv()

WORKSPACE_ID = "chamchuri_01"
RUNS_PER_QUERY = 30          # wall-clock samples (after 1 warmup)
OUTPUT_DIR = Path(__file__).parent / "Results"


# ---------------------------------------------------------------------------
# Hand-written Cypher pairs — the SAME question expressed for each schema.
# NOTE: these were written from the schema docs in test_graph.py. Verify each
# returns the expected rows against ground truth before trusting the timings.
# $w = workspace_id.
# ---------------------------------------------------------------------------

QUERY_PAIRS = [
    {
        "id": 1, "category": "consolidated_multi_attr_fetch",
        "question": "What are all the specs of FCU-M2-04?",
        "consolidated": "MATCH (a:Asset {workspace_id:$w}) WHERE a.tag='FCU-M2-04' RETURN a",
        "decomposed":
            "MATCH (a:Asset {workspace_id:$w})-[:TAG]->(:Tag {value:'FCU-M2-04'}) "
            "MATCH (a)-[r:HAS_PROPERTY]->(p:Property) RETURN r.key, p.value",
    },
    {
        "id": 2, "category": "consolidated_brand_filter_multi_return",
        "question": "Which DAIKIN ACs? Show floor and BTU.",
        "consolidated":
            "MATCH (a:Asset {workspace_id:$w}) WHERE a.brand='DAIKIN' "
            "RETURN a.name, a.floor, a.cooling_capacity_btu LIMIT 50",
        "decomposed":
            "MATCH (a:Asset {workspace_id:$w})-[r:HAS_PROPERTY]->(p:Property) "
            "WHERE r.key='brand' AND p.value='DAIKIN' "
            "OPTIONAL MATCH (a)-[rf:HAS_PROPERTY]->(fp:Property) WHERE rf.key='floor' "
            "OPTIONAL MATCH (a)-[rb:HAS_PROPERTY]->(bp:Property) WHERE rb.key='cooling_capacity_btu' "
            "RETURN a.global_id, fp.value AS floor, bp.value AS btu LIMIT 50",
    },
    {
        "id": 3, "category": "consolidated_multi_condition_filter",
        "question": "Which R410A ACs have BTU above 30000? name and floor.",
        "consolidated":
            "MATCH (a:Asset {workspace_id:$w}) "
            "WHERE a.refrigerant_type='R410A' AND toInteger(a.cooling_capacity_btu) > 30000 "
            "RETURN a.name, a.floor, a.cooling_capacity_btu LIMIT 50",
        "decomposed":
            "MATCH (a:Asset {workspace_id:$w})-[rr:HAS_PROPERTY]->(rp:Property) "
            "WHERE rr.key='refrigerant_type' AND rp.value='R410A' "
            "MATCH (a)-[rb:HAS_PROPERTY]->(bp:Property) "
            "WHERE rb.key='cooling_capacity_btu' AND toInteger(bp.value) > 30000 "
            "OPTIONAL MATCH (a)-[rf:HAS_PROPERTY]->(fp:Property) WHERE rf.key='floor' "
            "RETURN a.global_id, fp.value AS floor, bp.value AS btu LIMIT 50",
    },
    {
        "id": 4, "category": "consolidated_class_brand_count",
        "question": "How many Panasonic cameras?",
        "consolidated":
            "MATCH (a:Asset {workspace_id:$w}) "
            "WHERE a.brick_class='Camera' AND a.brand='Panasonic' RETURN count(a)",
        "decomposed":
            "MATCH (a:Asset {workspace_id:$w}) WHERE a.brick_class='Camera' "
            "MATCH (a)-[r:HAS_PROPERTY]->(p:Property) WHERE r.key='brand' AND p.value='Panasonic' "
            "RETURN count(DISTINCT a)",
    },
    {
        "id": 5, "category": "consolidated_two_node_compare",
        "question": "Compare FCU-M2-01 and FCU-M2-02 (BTU, brand, refrigerant).",
        "consolidated":
            "MATCH (a:Asset {workspace_id:$w}) WHERE a.tag IN ['FCU-M2-01','FCU-M2-02'] "
            "RETURN a.tag, a.cooling_capacity_btu, a.brand, a.refrigerant_type",
        "decomposed":
            "MATCH (a:Asset {workspace_id:$w})-[:TAG]->(t:Tag) "
            "WHERE t.value IN ['FCU-M2-01','FCU-M2-02'] "
            "MATCH (a)-[r:HAS_PROPERTY]->(p:Property) "
            "WHERE r.key IN ['cooling_capacity_btu','brand','refrigerant_type'] "
            "RETURN t.value, r.key, p.value",
    },
    {
        "id": 6, "category": "decomposed_floor_pivot",
        "question": "What equipment is on floor M2?",
        "consolidated":
            "MATCH (a:Asset {workspace_id:$w}) WHERE a.floor='M2' "
            "RETURN a.name, a.brick_class LIMIT 50",
        # the showcase pivot: start AT the shared floor value node, walk inward
        "decomposed":
            "MATCH (p:Property {workspace_id:$w, key:'floor', value:'M2'})<-[:HAS_PROPERTY]-(a:Asset) "
            "RETURN a.global_id, a.brick_class LIMIT 50",
    },
    {
        "id": 7, "category": "decomposed_floor_frequency",
        "question": "Which floor has the most cameras? Top 3.",
        "consolidated":
            "MATCH (a:Asset {workspace_id:$w}) WHERE a.brick_class='Camera' "
            "RETURN a.floor AS floor, count(*) AS n ORDER BY n DESC LIMIT 3",
        "decomposed":
            "MATCH (a:Asset {workspace_id:$w}) WHERE a.brick_class='Camera' "
            "MATCH (a)-[r:HAS_PROPERTY]->(f:Property) WHERE r.key='floor' "
            "RETURN f.value AS floor, count(*) AS n ORDER BY n DESC LIMIT 3",
    },
    {
        "id": 8, "category": "decomposed_acu_sibling",
        "question": "Which AC units share the same outdoor unit as FCU-M2-04?",
        "consolidated":
            "MATCH (x:Asset {workspace_id:$w}) WHERE x.tag='FCU-M2-04' "
            "WITH x.acu_id AS acu "
            "MATCH (a:Asset {workspace_id:$w}) WHERE a.acu_id=acu AND a.tag<>'FCU-M2-04' "
            "RETURN a.name LIMIT 50",
        # true pivot: relies on siblings sharing ONE acu_id Property node
        "decomposed":
            "MATCH (x:Asset {workspace_id:$w})-[:TAG]->(:Tag {value:'FCU-M2-04'}) "
            "MATCH (x)-[ra:HAS_PROPERTY]->(acu:Property) WHERE ra.key='acu_id' "
            "MATCH (acu)<-[rb:HAS_PROPERTY]-(a:Asset) WHERE rb.key='acu_id' AND a<>x "
            "RETURN a.global_id LIMIT 50",
    },
    {
        "id": 9, "category": "decomposed_floor_class_count",
        "question": "How many pumps in the basement?",
        "consolidated":
            "MATCH (a:Asset {workspace_id:$w}) "
            "WHERE a.brick_class='Equipment' AND toLower(a.equipment_name) CONTAINS 'pump' "
            "AND a.floor CONTAINS 'ใต้ดิน' RETURN count(a)",
        "decomposed":
            "MATCH (a:Asset {workspace_id:$w}) WHERE a.brick_class='Equipment' "
            "MATCH (a)-[re:HAS_PROPERTY]->(en:Property) "
            "WHERE re.key='equipment_name' AND toLower(en.value) CONTAINS 'pump' "
            "MATCH (a)-[rf:HAS_PROPERTY]->(f:Property) "
            "WHERE rf.key='floor' AND f.value CONTAINS 'ใต้ดิน' "
            "RETURN count(DISTINCT a)",
    },
    {
        "id": 10, "category": "decomposed_same_floor_as",
        "question": "What other equipment is on the same floor as CEN88-CAM-1A-01?",
        "consolidated":
            "MATCH (x:Asset {workspace_id:$w}) WHERE x.tag='CEN88-CAM-1A-01' "
            "WITH x.floor AS fl "
            "MATCH (a:Asset {workspace_id:$w}) WHERE a.floor=fl AND a.tag<>'CEN88-CAM-1A-01' "
            "RETURN a.name, a.brick_class LIMIT 50",
        # pivot through the shared floor Property node
        "decomposed":
            "MATCH (x:Asset {workspace_id:$w})-[:TAG]->(:Tag {value:'CEN88-CAM-1A-01'}) "
            "MATCH (x)-[rx:HAS_PROPERTY]->(f:Property) WHERE rx.key='floor' "
            "MATCH (f)<-[ra:HAS_PROPERTY]-(a:Asset) WHERE ra.key='floor' AND a<>x "
            "RETURN a.global_id, a.brick_class LIMIT 50",
    },
]


# ---------------------------------------------------------------------------
# PROFILE dbHits — recursively sum the plan tree
# ---------------------------------------------------------------------------

def _sum_db_hits(plan) -> int:
    """Sum dbHits across every operator in a PROFILE plan tree."""
    if plan is None:
        return 0
    total = int(plan.get("args", {}).get("DbHits", plan.get("dbHits", 0)) or 0)
    for child in plan.get("children", []):
        total += _sum_db_hits(child)
    return total


def profile_query(session, cypher: str, w: str) -> tuple[int, int]:
    """Run PROFILE once. Returns (total_db_hits, row_count)."""
    result = session.run("PROFILE " + cypher, w=w)
    rows = len(list(result))
    summary = result.consume()
    profile = summary.profile or {}
    return _sum_db_hits(profile), rows


def time_query(session, cypher: str, w: str, runs: int) -> float:
    """Median wall-clock exec in ms over `runs` (1 warmup discarded)."""
    session.run(cypher, w=w).consume()          # warmup (cache priming)
    samples = []
    for _ in range(runs):
        t0 = time.perf_counter()
        session.run(cypher, w=w).consume()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return round(statistics.median(samples), 3)


# ---------------------------------------------------------------------------
# Schema health check — is the decomposed design CAPABLE of its advantage?
# ---------------------------------------------------------------------------

def check_property_dedup(session, w: str) -> pd.DataFrame:
    """
    The decomposed advantage (pivot from a shared value node) ONLY exists if
    assets with the same value point to the SAME :Property node. If ingestion
    created one Property node per asset (value duplicated), the pivot degrades
    into a scan and decomposed has all the cost with none of the benefit.

    For each floor value: how many Property nodes carry it?
      node_count == 1  -> deduplicated (pivot works)
      node_count > 1   -> NOT shared (advantage architecturally absent)
    """
    q = ("MATCH (p:Property {workspace_id:$w}) WHERE p.key='floor' "
         "RETURN p.value AS value, count(*) AS node_count "
         "ORDER BY node_count DESC LIMIT 15")
    try:
        rows = [dict(r) for r in session.run(q, w=w)]
    except Exception as e:
        return pd.DataFrame([{"value": f"(check failed: {e})", "node_count": None}])
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(graph_type: str) -> pd.DataFrame:
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
    )
    rows = []
    print(f"\n{'='*70}\n  SCHEMA: {graph_type.upper()}  (exec-only, no LLM)\n{'='*70}")

    with driver.session() as session:
        # health check first (decomposed only — needs Property nodes)
        if graph_type == "decomposed":
            print("\n  Property dedup health check (floor):")
            dedup = check_property_dedup(session, WORKSPACE_ID)
            print(dedup.to_string(index=False))
            shared = (dedup["node_count"] == 1).all() if dedup["node_count"].notna().all() else None
            print(f"  -> floor values deduplicated into shared nodes? {shared}")

        for q in QUERY_PAIRS:
            cypher = q[graph_type]
            try:
                db_hits, rows_n = profile_query(session, cypher, WORKSPACE_ID)
                exec_ms = time_query(session, cypher, WORKSPACE_ID, RUNS_PER_QUERY)
                err = ""
            except Exception as e:
                db_hits, rows_n, exec_ms, err = None, None, None, str(e)[:80]

            rows.append({
                "graph_type": graph_type, "query_id": q["id"],
                "category": q["category"], "question": q["question"],
                "db_hits": db_hits, "exec_ms_median": exec_ms,
                "rows": rows_n, "error": err, "cypher": cypher,
            })
            tag = f"ERR {err}" if err else f"dbHits={db_hits:<6} exec={exec_ms:.2f}ms rows={rows_n}"
            print(f"  Q{q['id']:<2} {q['category']:36} {tag}")

    driver.close()
    return pd.DataFrame(rows)


def save(frames: list[pd.DataFrame]) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"bench_exec_{ts}.xlsx"
    allrows = pd.concat(frames, ignore_index=True)

    with pd.ExcelWriter(out, engine="openpyxl") as writer:
        allrows.to_excel(writer, sheet_name="raw", index=False)
        # side-by-side compare if both schemas present
        if allrows["graph_type"].nunique() == 2:
            piv = allrows.pivot_table(
                index=["query_id", "category"],
                columns="graph_type",
                values=["db_hits", "exec_ms_median", "rows"],
                aggfunc="first",
            ).reset_index()
            piv.columns = ["_".join(filter(None, map(str, c))).strip("_") for c in piv.columns]
            piv.to_excel(writer, sheet_name="compare", index=False)
    print(f"\n  Saved -> {out.resolve()}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Exec-only Neo4j schema benchmark (no LLM)")
    parser.add_argument("--type", choices=["consolidated", "decomposed", "both"], default="both")
    args = parser.parse_args()
    types = ["consolidated", "decomposed"] if args.type == "both" else [args.type]

    # NOTE: consolidated and decomposed live on different Neo4j instances.
    # If so, run one --type at a time (point NEO4J_URI at the right instance),
    # then merge the two bench_exec_*.xlsx for the compare sheet.
    frames = [run(t) for t in types]
    save(frames)
    print("\nDone.")