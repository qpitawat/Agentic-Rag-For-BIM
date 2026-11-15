"""
Evaluates the naive Text-to-Cypher baseline (baselines/naive_cypher.py) on the full
ground-truth set, 3 runs by default, using the SAME grader and the SAME per-run
summary/aggregation helpers evaluator.py already uses for Vector/Graph/Hybrid — so this
baseline's numbers are directly comparable to theirs.

Design note: rather than reimplementing evaluator.py's per-query loop (run_agent_pass)
and its summary builders, this script imports evaluator.py as a module and registers
"naive" into its AGENT_NODES dict at runtime (evaluator.AGENT_NODES["naive"] =
naive_cypher_node). That's a runtime dict mutation in THIS process only — it does not
edit evaluator.py on disk, and evaluator.py's own CLI behavior is untouched. It lets
this script reuse run_agent_pass/build_runs_summary/build_summary/print_summary
verbatim instead of duplicating ~100 lines of eval-loop logic that has to stay in sync
with the grader's expectations.
"""
import os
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
from baselines.naive_cypher import naive_cypher_node, NAIVE_GRAPH_DB  # noqa: E402
from k_sweep import check_fewshot_leakage  # noqa: E402  (reused, not duplicated)

evaluator.AGENT_NODES["naive"] = naive_cypher_node

GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"
WORKSPACE_ID = "chamchuri_01"
OUTPUT_DIR = "Results"


def check_neo4j_health():
    if not NAIVE_GRAPH_DB:
        print("Neo4j is not connected (baselines.naive_cypher.NAIVE_GRAPH_DB is None) — aborting.")
        sys.exit(1)
    print("Neo4j health check: OK")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the naive Text-to-Cypher baseline")
    parser.add_argument("--n", type=int, default=None, help="Use only the first N ground-truth questions (smoke test)")
    parser.add_argument("--runs", type=int, default=3, help="Repeat the full pass N times; report mean +/- std (default: 3)")
    parser.add_argument("--workspace-id", default=WORKSPACE_ID)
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

    # run_agent_pass() calls mlflow.start_run()/log_params()/log_metrics() internally —
    # this replicates the same setup evaluator.py's own main() does before calling it,
    # since that function is being reused directly rather than through evaluator's CLI.
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("BIM_Evaluation")

    all_rows = []
    for run_idx in range(1, args.runs + 1):
        all_rows.extend(
            evaluator.run_agent_pass("naive", args.workspace_id, "", cases, run_idx)
        )

    df = pd.DataFrame(all_rows)
    runs_summary_df = evaluator.build_runs_summary(df)
    summary_df = evaluator.build_summary(runs_summary_df)
    category_df = evaluator.build_category_breakdown(df)

    evaluator.print_summary(summary_df)

    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    xlsx_path = os.path.join(args.output_dir, f"naive_cypher_eval_{timestamp}.xlsx")

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Results", index=False)
        runs_summary_df.to_excel(writer, sheet_name="Summary Per Run", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        category_df.to_excel(writer, sheet_name="Category Breakdown", index=False)

    print(f"\nSaved: {xlsx_path}")


if __name__ == "__main__":
    main()
