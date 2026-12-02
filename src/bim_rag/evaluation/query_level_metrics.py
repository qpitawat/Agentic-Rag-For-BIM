import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()


from bim_rag.agents.graph_agent import GRAPH_DB  # noqa: E402
from bim_rag.config import RESULTS_REL

GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"
WORKSPACE_ID = "chamchuri_01"
OUTPUT_DIR = RESULTS_REL

# same text as the repair-loop log line in the Graph/Hybrid agents:
#   log.append(f"Cypher execution failed (attempt {attempt + 1}/{MAX_CYPHER_FIX_ATTEMPTS + 1}): {e}")
_REPAIR_FAIL_RE = re.compile(r"Cypher execution failed \(attempt (\d+)/(\d+)\)")


def check_neo4j_health():
    if not GRAPH_DB:
        print("Neo4j is not connected (model.GraphAgent.GRAPH_DB is None) — aborting.")
        sys.exit(1)
    print("Neo4j health check: OK")


def check_gold_cypher(ground_truth_path: str) -> bool:
    with open(ground_truth_path, "r", encoding="utf-8") as f:
        cases = json.load(f)
    all_keys = set()
    for c in cases:
        all_keys.update(c.keys())
    gold_cypher_keys = [k for k in all_keys if "cypher" in k.lower()]

    print("\n" + "=" * 70)
    print("GOLD CYPHER CHECK")
    print("=" * 70)
    if gold_cypher_keys:
        print(f"Ground truth DOES contain a field that looks like gold Cypher: {gold_cypher_keys}")
        print("Not computing exact query-match automatically — decide separately whether to add it.")
    else:
        print(f"No gold-Cypher-like field found in {ground_truth_path} (keys present: {sorted(all_keys)}).")
        print("Proceeding with EXECUTION-ONLY metrics (runs / returns rows / needed repair). "
              "Exact query-match against a reference is NOT computed anywhere in this script.")
    print("=" * 70)
    return bool(gold_cypher_keys)


def _categorize_error(error_msg: str) -> str:
    msg = error_msg.lower()
    if "aggregat" in msg:
        return "error_aggregation_in_where"
    if "syntaxerror" in msg or "invalid input" in msg or "unexpected" in msg or "syntax error" in msg:
        return "error_syntax"
    return "error_other"


def _repair_attempts_used(logs: str) -> str | None:
    if not isinstance(logs, str) or not logs:
        return None
    fails = _REPAIR_FAIL_RE.findall(logs)
    if not fails:
        return None
    max_denominator = max(int(d) for _, d in fails)
    if len(fails) >= max_denominator:
        return "gave-up"
    return str(len(fails))


def execute_one(cypher: str, workspace_id: str) -> dict:
    try:
        rows = GRAPH_DB.query(cypher, params={"workspace_id": workspace_id})
        n_rows = len(rows) if rows else 0
        outcome = "success_with_rows" if n_rows >= 1 else "success_empty"
        return {"outcome": outcome, "row_count": n_rows, "error_type": "", "error_message": ""}
    except Exception as e:
        error_type = _categorize_error(str(e))
        return {"outcome": error_type, "row_count": 0, "error_type": error_type, "error_message": str(e)[:300]}


def main():
    parser = argparse.ArgumentParser(description="Query-level (execution-based) Cypher metrics")
    parser.add_argument("--input", required=True, help="Path to an eval xlsx with Query ID/Agent/Cypher Query columns")
    parser.add_argument("--sheet", default="Results")
    parser.add_argument("--workspace-id", default=WORKSPACE_ID)
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_FILE)
    parser.add_argument("--n", type=int, default=None, help="Only process the first N rows (smoke test)")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    check_neo4j_health()
    check_gold_cypher(args.ground_truth)

    df = pd.read_excel(args.input, sheet_name=args.sheet)
    required_cols = {"Cypher Query", "Agent", "Query ID"}
    missing = required_cols - set(df.columns)
    if missing:
        print(f"Input xlsx is missing required column(s): {missing}. Found: {list(df.columns)}")
        sys.exit(1)

    if args.n is not None:
        df = df.head(args.n)
    print(f"Loaded {len(df)} row(s) from {args.input} [{args.sheet}]")

    per_query_rows = []
    for idx, row in df.iterrows():
        cypher = row.get("Cypher Query", "")
        query_id = row.get("Query ID", f"row-{idx}")
        agent = row.get("Agent", "")
        run = row.get("Run", None)
        logs = row.get("Logs", "")

        if not isinstance(cypher, str) or not cypher.strip():
            per_query_rows.append({
                "Query ID": query_id, "Agent": agent, "Run": run,
                "Cypher Query": "", "Outcome": "no_cypher", "Row Count": 0,
                "Error Type": "", "Error Message": "", "Repair Attempts": None,
            })
            continue

        result = execute_one(cypher, args.workspace_id)
        repair = _repair_attempts_used(logs) if agent in ("graph", "hybrid") else None

        per_query_rows.append({
            "Query ID": query_id, "Agent": agent, "Run": run,
            "Cypher Query": cypher, "Outcome": result["outcome"], "Row Count": result["row_count"],
            "Error Type": result["error_type"], "Error Message": result["error_message"],
            "Repair Attempts": repair,
        })
        print(f"[{idx + 1}/{len(df)}] {query_id} ({agent}) -> {result['outcome']} "
              f"(rows={result['row_count']}){f' | repair={repair}' if repair else ''}")

    per_query_df = pd.DataFrame(per_query_rows)

    outcome_order = ["success_with_rows", "success_empty", "error_syntax",
                      "error_aggregation_in_where", "error_other", "no_cypher"]
    summary_rows = []
    for agent, g in per_query_df.groupby("Agent"):
        total = len(g)
        counts = g["Outcome"].value_counts()
        row = {"Agent": agent, "Total Rows": total}
        for outcome in outcome_order:
            n = int(counts.get(outcome, 0))
            row[outcome] = n
            row[f"{outcome}_pct"] = round(100 * n / total, 1) if total else 0.0
        executable = total - int(counts.get("no_cypher", 0))
        clean = int(counts.get("success_with_rows", 0)) + int(counts.get("success_empty", 0))
        row["Execute Cleanly % (of executable)"] = round(100 * clean / executable, 1) if executable else None
        row[">=1 Row % (of executable)"] = round(100 * int(counts.get("success_with_rows", 0)) / executable, 1) if executable else None
        summary_rows.append(row)
    summary_df = pd.DataFrame(summary_rows)

    repair_rows = []
    repair_subset = per_query_df[per_query_df["Repair Attempts"].notna()]
    for agent, g in repair_subset.groupby("Agent"):
        total = len(g)
        counts = g["Repair Attempts"].value_counts()
        row = {"Agent": agent, "Total Rows": total}
        for bucket in ["0", "1", "2", "3", "gave-up"]:
            n = int(counts.get(bucket, 0))
            row[f"repair={bucket}"] = n
            row[f"repair={bucket}_pct"] = round(100 * n / total, 1) if total else 0.0
        repair_rows.append(row)
    repair_df = pd.DataFrame(repair_rows)

    print("\n" + "=" * 78)
    print("EXECUTION ACCURACY SUMMARY")
    print("=" * 78)
    for _, row in summary_df.iterrows():
        print(f"\nAgent: {row['Agent']}  ({int(row['Total Rows'])} rows)")
        print(f"  Execute cleanly (of executable): {row['Execute Cleanly % (of executable)']}%   "
              f">=1 row (of executable): {row['>=1 Row % (of executable)']}%")
        print(f"  success_with_rows={row['success_with_rows']} ({row['success_with_rows_pct']}%)  "
              f"success_empty={row['success_empty']} ({row['success_empty_pct']}%)")
        print(f"  error_syntax={row['error_syntax']} ({row['error_syntax_pct']}%)  "
              f"error_aggregation_in_where={row['error_aggregation_in_where']} ({row['error_aggregation_in_where_pct']}%)  "
              f"error_other={row['error_other']} ({row['error_other_pct']}%)")
        print(f"  no_cypher={row['no_cypher']} ({row['no_cypher_pct']}%)")

    if not repair_df.empty:
        print("\n" + "=" * 78)
        print("REPAIR IMPACT (graph/hybrid only)")
        print("=" * 78)
        for _, row in repair_df.iterrows():
            print(f"\nAgent: {row['Agent']}  ({int(row['Total Rows'])} rows with repair-loop logs)")
            print(f"  0 repairs: {row['repair=0']} ({row['repair=0_pct']}%)  "
                  f"1: {row['repair=1']} ({row['repair=1_pct']}%)  "
                  f"2: {row['repair=2']} ({row['repair=2_pct']}%)  "
                  f"3: {row['repair=3']} ({row['repair=3_pct']}%)  "
                  f"gave-up: {row['repair=gave-up']} ({row['repair=gave-up_pct']}%)")
    print("=" * 78)

    import os
    os.makedirs(args.output_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    xlsx_path = Path(args.output_dir) / f"query_level_{timestamp}.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        per_query_df.to_excel(writer, sheet_name="Per Query", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        if not repair_df.empty:
            repair_df.to_excel(writer, sheet_name="Repair Impact", index=False)

    print(f"\nSaved: {xlsx_path}")


if __name__ == "__main__":
    main()
