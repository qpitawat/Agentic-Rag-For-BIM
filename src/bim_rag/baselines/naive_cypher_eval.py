import os
import sys
import argparse
from datetime import datetime

import mlflow
import pandas as pd
from dotenv import load_dotenv

load_dotenv()


from bim_rag.evaluation import single_building as evaluator  # noqa: E402
from bim_rag.baselines.naive_cypher import naive_cypher_node, NAIVE_GRAPH_DB  # noqa: E402
from bim_rag.evaluation.k_sweep import check_fewshot_leakage  # noqa: E402
from bim_rag.config import RESULTS_REL

evaluator.AGENT_NODES["naive"] = naive_cypher_node

GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"
WORKSPACE_ID = "chamchuri_01"
OUTPUT_DIR = RESULTS_REL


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

    # run_agent_pass() logs to MLflow, so set it up the same way the evaluator's main() does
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
