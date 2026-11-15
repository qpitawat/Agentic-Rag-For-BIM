"""
test_agent.py — Full Agent Pipeline Evaluation

Tests the complete LangGraph pipeline (Supervisor → Vector → Graph → Synthesizer → Judge)
for BOTH graph schemas on the same 5 spatial queries as test_graph.py.

Differences from test_graph.py:
  test_graph.py  → direct LLM→Cypher→Execute  (tests schema prompt quality)
  test_agent.py  → full multi-agent pipeline    (tests end-to-end system quality)

Records per run:
  - Route chosen by Supervisor
  - Generated Cypher (from GraphAgent)
  - Judge verdict: PASS | PARTIAL | RETRIEVAL_MISS | HALLUCINATION
  - Judge reasoning
  - Iterations used before PASS or forced-end
  - Final answer
  - Total wall-clock time

Output: Results/eval_agent_{graph_type}_{YYYYMMDD_HHMMSS}.xlsx
  Sheet "raw"     — one row per run
  Sheet "summary" — pass rate + mean time per query
  Sheet "answers" — final answers for qualitative review

Usage:
  python test_agent.py                    # both schemas
  python test_agent.py --type consolidated
  python test_agent.py --type decomposed

Prerequisites:
  - chamchuri_01         loaded with consolidated graph
  - chamchuri_decomposed loaded with decomposed graph
  - vector_store built   (same store used for both)
"""

import argparse
import datetime
import os
import sys
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# Ensure model/ is importable
_src = Path(__file__).parent
sys.path.insert(0, str(_src))
sys.path.insert(0, str(_src / "model"))

from model.MainAgent import create_master_agent   # noqa: E402

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# Both schemas use workspace_id="chamchuri_01".
# Switch Neo4j instance before running each schema type:
#   consolidated instance → python test_agent.py --type consolidated
#   decomposed   instance → python test_agent.py --type decomposed
CONFIGS = {
    "consolidated": {
        "workspace_id": "chamchuri_01",
        "graph_schema":  "consolidated",
        "vector_path":   str(_src / "Data" / "Chamchuri" / "vector_store"),
    },
    "decomposed": {
        "workspace_id": "chamchuri_01",
        "graph_schema":  "decomposed",
        "vector_path":   str(_src / "Data" / "Chamchuri" / "vector_store"),
    },
}

AGENT_RUNS_PER_QUERY = 3   # fewer than test_graph.py — full pipeline is slower
OUTPUT_DIR = _src / "Results"

# ---------------------------------------------------------------------------
# Same 5 queries as test_graph.py for apples-to-apples comparison
# ---------------------------------------------------------------------------

QUERIES = [
    {
        "id": 1,
        "category": "spatial_point_lookup",
        "question": "On which floor is FCU-M2-04?",
    },
    {
        "id": 2,
        "category": "spatial_boolean",
        "question": "Is CEN88-CAM-1A-01 on floor 1?",
    },
    {
        "id": 3,
        "category": "spatial_comparison",
        "question": "Are FCU-M2-01 and FCU-M2-02 on the same floor?",
    },
    {
        "id": 4,
        "category": "class_spatial_filter",
        "question": "Which pumps are on the roof floor?",
    },
    {
        "id": 5,
        "category": "property_spatial_join",
        "question": "Which lift brands serve floor 15?",
    },
]

# ---------------------------------------------------------------------------
# Run one full agent pipeline
# ---------------------------------------------------------------------------

def run_single(agent, question: str, config: dict) -> dict:
    """Invoke the full agent pipeline for one question. Return a metrics dict."""
    initial_state = {
        "query":           question,
        "route":           "",
        "search_keyword":  "",
        "vector_result":   "",
        "graph_result":    "",
        "cypher_query":    "",
        "final_answer":    "",
        "log":             [],
        "iterations":      0,
        "judge_verdict":   "",
        "judge_reasoning": "",
        "retry_hint":      "",
        "judge_status":    "",
        "feedback":        "",
        "routes_tried":    [],
        "workspace_id":    config["workspace_id"],
        "vector_path":     config["vector_path"],
        "graph_schema":    config["graph_schema"],
    }

    t0 = time.monotonic()
    try:
        result = agent.invoke(initial_state)
        total_sec = round(time.monotonic() - t0, 2)
        error = ""
    except Exception as e:
        total_sec = round(time.monotonic() - t0, 2)
        result = initial_state
        error = str(e)

    # Extract Cypher from log (GraphAgent always logs it)
    cypher = result.get("cypher_query", "")
    routes = result.get("routes_tried", [])

    return {
        "total_time_sec":  total_sec,
        "route_chosen":    routes[0] if routes else "",
        "routes_tried":    " → ".join(routes),
        "iterations_used": result.get("iterations", 0),
        "cypher":          cypher,
        "judge_verdict":   result.get("judge_verdict", ""),
        "judge_reasoning": result.get("judge_reasoning", ""),
        "final_answer":    result.get("final_answer", ""),
        "error":           error,
        "log":             "\n".join(result.get("log", [])),
    }


# ---------------------------------------------------------------------------
# Evaluation loop
# ---------------------------------------------------------------------------

def evaluate(graph_type: str) -> pd.DataFrame:
    config = CONFIGS[graph_type]
    agent  = create_master_agent()

    print(f"\n{'='*64}")
    print(f"  Graph type  : {graph_type.upper()}")
    print(f"  Workspace   : {config['workspace_id']}")
    print(f"  Schema      : {config['graph_schema']}")
    print(f"  Queries     : {len(QUERIES)} × {AGENT_RUNS_PER_QUERY} runs")
    print(f"{'='*64}")

    rows = []
    for q in QUERIES:
        print(f"\n  Q{q['id']} [{q['category']}]")
        print(f"     {q['question']}")
        for run in range(1, AGENT_RUNS_PER_QUERY + 1):
            print(f"     run {run}/{AGENT_RUNS_PER_QUERY}...", end=" ", flush=True)

            rec = run_single(agent, q["question"], config)

            rows.append({
                "graph_type":      graph_type,
                "graph_schema":    config["graph_schema"],
                "workspace_id":    config["workspace_id"],
                "query_id":        q["id"],
                "query_category":  q["category"],
                "run":             run,
                "question":        q["question"],
                "route_chosen":    rec["route_chosen"],
                "routes_tried":    rec["routes_tried"],
                "iterations_used": rec["iterations_used"],
                "cypher":          rec["cypher"],
                "judge_verdict":   rec["judge_verdict"],
                "judge_reasoning": rec["judge_reasoning"],
                "final_answer":    rec["final_answer"],
                "total_time_sec":  rec["total_time_sec"],
                "error":           rec["error"],
                "log":             rec["log"],
            })

            if rec["error"]:
                print(f"ERROR  {rec['error'][:60]}")
            else:
                print(
                    f"{rec['judge_verdict'] or '?':15s}"
                    f"  iter={rec['iterations_used']}"
                    f"  {rec['total_time_sec']:.1f}s"
                    f"  route={rec['routes_tried']}"
                )

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Save to xlsx
# ---------------------------------------------------------------------------

def save(df: pd.DataFrame, graph_type: str) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts  = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    out = OUTPUT_DIR / f"eval_agent_{graph_type}_{ts}.xlsx"

    with pd.ExcelWriter(out, engine="openpyxl") as writer:

        # Sheet 1: raw — all runs with log
        df.to_excel(writer, sheet_name="raw", index=False)

        # Sheet 2: summary — pass rate + timing per query
        def pass_rate(x): return (x == "PASS").sum() / len(x) * 100

        summary = (
            df.groupby(["query_id", "query_category", "question"])
            .agg(
                runs            = ("run", "count"),
                pass_rate_pct   = ("judge_verdict", pass_rate),
                partial_count   = ("judge_verdict", lambda x: (x == "PARTIAL").sum()),
                miss_count      = ("judge_verdict", lambda x: (x == "RETRIEVAL_MISS").sum()),
                hallucin_count  = ("judge_verdict", lambda x: (x == "HALLUCINATION").sum()),
                mean_time_sec   = ("total_time_sec", "mean"),
                mean_iterations = ("iterations_used", "mean"),
                errors          = ("error", lambda x: (x != "").sum()),
            )
            .reset_index()
        )
        summary.to_excel(writer, sheet_name="summary", index=False)

        # Sheet 3: answers — qualitative review, one answer per query per run
        answer_cols = ["query_id", "query_category", "run",
                       "question", "judge_verdict", "judge_reasoning", "final_answer"]
        df[answer_cols].to_excel(writer, sheet_name="answers", index=False)

        # Sheet 4: cypher — what Cypher was generated
        cypher_cols = ["query_id", "query_category", "run",
                       "question", "route_chosen", "routes_tried", "cypher", "judge_verdict"]
        df[cypher_cols].to_excel(writer, sheet_name="cypher", index=False)

        # Auto-width
        for sheet in writer.sheets.values():
            for col in sheet.columns:
                max_len = max(
                    (len(str(c.value)) for c in col if c.value), default=10
                )
                sheet.column_dimensions[col[0].column_letter].width = min(max_len + 2, 80)

    print(f"\n  Saved → {out.resolve()}")
    return out


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Full agent pipeline evaluation — consolidated vs decomposed"
    )
    parser.add_argument(
        "--type",
        choices=["consolidated", "decomposed", "both"],
        default="both",
        help="Which graph schema to evaluate (default: both)",
    )
    args = parser.parse_args()

    graph_types = (
        ["consolidated", "decomposed"] if args.type == "both" else [args.type]
    )

    for gt in graph_types:
        df = evaluate(gt)
        save(df, gt)

    print("\nAll done.")
