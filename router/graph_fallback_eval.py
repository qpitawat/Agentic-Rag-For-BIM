import os
import re
import sys
import argparse
from datetime import datetime
from pathlib import Path

import mlflow
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)
_EXPERIMENTS_DIR = str(Path(_SRC_DIR) / "experiments")
if _EXPERIMENTS_DIR not in sys.path:
    sys.path.insert(0, _EXPERIMENTS_DIR)

import evaluator  # noqa: E402
from model.VectorAgent import vector_agent_node  # noqa: E402
from model.GraphAgent import GRAPH_DB  # noqa: E402
from router.graph_fallback_router import graph_fallback_router_node  # noqa: E402
from k_sweep import check_fewshot_leakage  # noqa: E402  (reused, not duplicated)

GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"
WORKSPACE_ID = "chamchuri_01"
VECTOR_PATH = "Data/Chamchuri/vector_store"
OUTPUT_DIR = "Results"
STRATEGIES = ["vector_k50", "graph", "hybrid", "fallback"]

_ESCALATED_RE = re.compile(r"Router: escalated=(True|False), answered_by=(\w+)")


def _vector_k50_node(state: dict) -> dict:
    state = dict(state)
    state["top_k"] = 50
    return vector_agent_node(state)


evaluator.AGENT_NODES["vector_k50"] = _vector_k50_node
evaluator.AGENT_NODES["fallback"] = graph_fallback_router_node
# "graph" and "hybrid" are already registered by evaluator.py itself on import.


def check_neo4j_health():
    if not GRAPH_DB:
        print("Neo4j is not connected (model.GraphAgent.GRAPH_DB is None) — aborting.")
        sys.exit(1)
    print("Neo4j health check: OK")


def _parse_escalation(logs: str) -> tuple[bool | None, str | None]:
    if not isinstance(logs, str):
        return None, None
    m = _ESCALATED_RE.search(logs)
    if not m:
        return None, None
    return m.group(1) == "True", m.group(2)


def build_escalation_summary(df: pd.DataFrame) -> pd.DataFrame:
    fb = df[df["Agent"] == "fallback"].copy()
    if fb.empty:
        return pd.DataFrame()
    parsed = fb["Logs"].apply(_parse_escalation)
    fb["Escalated"] = parsed.apply(lambda t: t[0])
    fb["Answered By"] = parsed.apply(lambda t: t[1])

    rows = []
    for run, g in fb.groupby("Run"):
        total = len(g)
        escalated = int(g["Escalated"].sum(skipna=True))
        rows.append({
            "Run": run, "Total Queries": total, "Escalated to Graph": escalated,
            "Escalated %": round(100 * escalated / total, 1) if total else 0.0,
            "Stayed on Vector": total - escalated,
        })
    per_run = pd.DataFrame(rows)

    overall = pd.DataFrame([{
        "Run": "ALL", "Total Queries": len(fb), "Escalated to Graph": int(fb["Escalated"].sum(skipna=True)),
        "Escalated %": round(100 * fb["Escalated"].sum(skipna=True) / len(fb), 1) if len(fb) else 0.0,
        "Stayed on Vector": len(fb) - int(fb["Escalated"].sum(skipna=True)),
    }])
    return pd.concat([per_run, overall], ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description="Compare always-vector/always-graph/always-hybrid/fallback strategies")
    parser.add_argument("--n", type=int, default=None, help="Use only the first N ground-truth questions (smoke test)")
    parser.add_argument("--runs", type=int, default=3, help="Repeat the full pass N times; report mean +/- std (default: 3)")
    parser.add_argument("--workspace-id", default=WORKSPACE_ID)
    parser.add_argument("--vector-path", default=VECTOR_PATH)
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_FILE)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    check_neo4j_health()

    cases = evaluator.load_ground_truth(args.ground_truth, args.n)
    if not cases:
        print(f"No test cases found at {args.ground_truth}. Exiting.")
        sys.exit(1)
    print(f"Loaded {len(cases)} ground-truth question(s) from {args.ground_truth}")

    check_fewshot_leakage(cases)

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("BIM_Evaluation")

    all_rows = []
    for run_idx in range(1, args.runs + 1):
        for strategy in STRATEGIES:
            all_rows.extend(
                evaluator.run_agent_pass(strategy, args.workspace_id, args.vector_path, cases, run_idx)
            )

    df = pd.DataFrame(all_rows)
    runs_summary_df = evaluator.build_runs_summary(df)
    summary_df = evaluator.build_summary(runs_summary_df)
    category_df = evaluator.build_category_breakdown(df)
    escalation_df = build_escalation_summary(df)

    evaluator.print_summary(summary_df)

    if not escalation_df.empty:
        overall = escalation_df[escalation_df["Run"] == "ALL"].iloc[0]
        print("\n" + "=" * 70)
        print("FALLBACK ESCALATION")
        print("=" * 70)
        print(f"Escalated to graph: {overall['Escalated to Graph']}/{overall['Total Queries']} "
              f"({overall['Escalated %']}%)  |  Stayed on vector: {overall['Stayed on Vector']}")
        print("=" * 70)

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    xlsx_path = os.path.join(args.output_dir, f"graph_fallback_eval_{timestamp}.xlsx")

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Results", index=False)
        runs_summary_df.to_excel(writer, sheet_name="Summary Per Run", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        category_df.to_excel(writer, sheet_name="Category Breakdown", index=False)
        if not escalation_df.empty:
            escalation_df.to_excel(writer, sheet_name="Escalation", index=False)

    print(f"\nSaved: {xlsx_path}")


if __name__ == "__main__":
    main()
