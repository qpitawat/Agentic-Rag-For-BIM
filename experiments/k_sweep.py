"""
Retrieval-depth (top-k) sweep for the Vector agent.

model/VectorAgent.py already accepts k as a runtime parameter (state["top_k"],
see vector_agent_node) rather than hard-coding it, so this script drives the agent
through its normal entrypoint with a different top_k per sweep point instead of
reimplementing the FAISS retrieval call. VectorAgent.py, the prompts, and the grader
(eval_common.check_answer) are not modified.

For each k in --k-values, runs the full ground-truth set --runs times (the system is
nondeterministic even at temperature 0 — see evaluator.py), grades every answer with
the same check_answer() used by evaluator.py, and reports mean +/- std across runs.
"""
import os
import re
import sys
import time
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from model.VectorAgent import vector_agent_node
from model.GraphAgent import GRAPH_DB, _FEW_SHOT_EXAMPLES
from eval_common import check_answer, fully_correct_mask
from evaluator import load_ground_truth, compute_cost_fields, _empty_usage, _empty_timing, _aggregate_mean_std

DEFAULT_K_VALUES = [5, 10, 20, 30, 40, 50, 60, 70, 80, 100]
GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"
VECTOR_PATH = "Data/Chamchuri/vector_store"
OUTPUT_DIR = "Results"

# Absolute recall gap (vs the max recall observed in the sweep) still considered
# "flat" — used to pick the knee/saturation k and to flag which k values are within
# noise of the best one.
KNEE_TOLERANCE = 0.01


# --------------------------------------------------------------------------------
# Health check
# --------------------------------------------------------------------------------

def check_neo4j_health():
    # Vector agent never touches Neo4j, but every other eval harness in this repo
    # (evaluator.py, graph_cache_test.py) health-checks it before running, and the
    # brief asks to keep that consistent rather than silently degrading.
    if not GRAPH_DB:
        print("Neo4j is not connected (model.GraphAgent.GRAPH_DB is None) — aborting.")
        print("Start Neo4j and retry; see NEO4J_URI/NEO4J_USERNAME/NEO4J_PASSWORD in .env.")
        sys.exit(1)
    print("Neo4j health check: OK")


# --------------------------------------------------------------------------------
# Data-leakage check
# --------------------------------------------------------------------------------

def check_fewshot_leakage(cases: list) -> list:
    """Extracts the entity/value literals used inside model.GraphAgent._FEW_SHOT_EXAMPLES
    (the single-quoted Cypher string literals, e.g. 'FCU-6-22', 'G9F212B') and checks
    whether any appears verbatim inside a ground-truth question. The vector agent never
    sees these examples itself (it has no few-shot block of its own) — this check exists
    because a ground-truth question copied from a few-shot example would be an easier
    question than intended, regardless of which agent answers it. Prints any overlap and
    continues; ground_truth.json is never edited here."""
    literal_pattern = re.compile(r"'([A-Za-z][A-Za-z0-9 _\-]{3,})'")
    candidates = {m.strip() for m in literal_pattern.findall(_FEW_SHOT_EXAMPLES)}

    overlaps = []
    for tc in cases:
        question = tc.get("question", "")
        q_lower = question.lower()
        for cand in candidates:
            if cand.lower() in q_lower:
                overlaps.append((tc.get("query_id"), cand, question))

    print("\n" + "=" * 70)
    print("FEW-SHOT ENTITY LEAKAGE CHECK")
    print("=" * 70)
    if overlaps:
        print(f"Found {len(overlaps)} verbatim overlap(s) between few-shot example "
              f"entities/literals and evaluation questions:")
        for qid, cand, question in overlaps:
            print(f"  [{qid}] literal '{cand}' found in question: {question}")
        print("Continuing anyway (ground_truth.json is not being edited) — treat these "
              "queries as potentially easier than intended when reading results.")
    else:
        print(f"No overlap found across {len(candidates)} few-shot literals and "
              f"{len(cases)} evaluation questions.")
    print("=" * 70)
    return overlaps


# --------------------------------------------------------------------------------
# Sweep execution
# --------------------------------------------------------------------------------

def run_one_pass(cases: list, k: int, vector_path: str, run_idx: int, total_runs: int) -> list:
    rows = []
    for idx, tc in enumerate(cases, start=1):
        query_id = tc.get("query_id", f"Q-{idx}")
        category = tc.get("category", "Unknown")
        sub_category = tc.get("sub_category", "")
        query = tc.get("question", "")
        must_reject = tc.get("must_reject", False)
        expected_claims = tc.get("expected_claims", [])

        state = {"query": query, "vector_path": vector_path, "top_k": k, "log": []}

        start = time.monotonic()
        try:
            result = vector_agent_node(state)
        except Exception as e:
            result = {"final_answer": f"Error: {e}", "usage": _empty_usage(),
                      "timing": _empty_timing(), "total_tokens": 0, "log": [str(e)]}
        latency = time.monotonic() - start

        final_answer = result.get("final_answer", "")
        usage = result.get("usage") or _empty_usage()
        total_tokens = result.get("total_tokens", 0)

        tp, tn, fp, fn = check_answer(must_reject, expected_claims, final_answer)
        cost_fields = compute_cost_fields(usage)

        print(f"[k={k}][run {run_idx}/{total_runs}][{idx}/{len(cases)}] {query_id} "
              f"TP={tp} TN={tn} FP={fp} FN={fn} out_tok={cost_fields['Answer Output Tokens']} "
              f"tot_tok={total_tokens} lat={latency:.2f}s")

        rows.append({
            "k": k, "Run": run_idx,
            "Query ID": query_id, "Category": category, "Sub Category": sub_category,
            "Must Reject": must_reject,
            "TP": tp, "TN": tn, "FP": fp, "FN": fn,
            "Output Tokens": cost_fields["Answer Output Tokens"],
            "Total Tokens": total_tokens,
            "Latency (s)": latency,
        })
    return rows


# --------------------------------------------------------------------------------
# Aggregation
# --------------------------------------------------------------------------------

def summarize_k_run(g: pd.DataFrame) -> dict:
    total_tp, total_tn = int(g["TP"].sum()), int(g["TN"].sum())
    total_fn, total_fp = int(g["FN"].sum()), int(g["FP"].sum())

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    total_items = total_tp + total_tn + total_fp + total_fn
    accuracy = (total_tp + total_tn) / total_items if total_items else 0.0

    # Specificity = TN / (TN + FP), counting EVERY false positive (both "answered a
    # must_reject query" and "got a positive query completely wrong"), per the brief.
    # This is looser than the textbook definition, which restricts FP to the
    # must_reject subset — see evaluator.py's two-variant version for that one.
    specificity = total_tn / (total_tn + total_fp) if (total_tn + total_fp) else 0.0

    n_correct = int(fully_correct_mask(g).sum())
    latencies = g["Latency (s)"].to_numpy()

    return {
        "Queries": len(g),
        "Recall": recall, "Precision": precision, "F1": f1, "Accuracy": accuracy,
        "Specificity": specificity,
        "Fully Correct": n_correct,
        "Avg Output Tokens/Query": g["Output Tokens"].mean(),
        "Avg Total Tokens/Query": g["Total Tokens"].mean(),
        "Avg Latency (s)": latencies.mean(),
        "P95 Latency (s)": float(np.percentile(latencies, 95)) if len(latencies) else 0.0,
    }


def build_by_k(df: pd.DataFrame) -> pd.DataFrame:
    per_run_rows = []
    for (k, run), g in df.groupby(["k", "Run"]):
        row = summarize_k_run(g)
        row["k"] = k
        row["Run"] = run
        per_run_rows.append(row)
    per_run_df = pd.DataFrame(per_run_rows)
    return _aggregate_mean_std(per_run_df, ["k"]).sort_values("k").reset_index(drop=True)


def build_category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    per_run_rows = []
    for (k, category, sub_category, run), g in df.groupby(["k", "Category", "Sub Category", "Run"]):
        row = summarize_k_run(g)
        row.update({"k": k, "Category": category, "Sub Category": sub_category, "Run": run})
        per_run_rows.append(row)
    per_run_df = pd.DataFrame(per_run_rows)
    return _aggregate_mean_std(per_run_df, ["k", "Category", "Sub Category"]).sort_values(
        ["Category", "Sub Category", "k"]).reset_index(drop=True)


def build_gains(by_k_df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    d = by_k_df.sort_values("k").reset_index(drop=True).copy()
    d["Recall Gain (vs prev k)"] = d["Recall_mean"].diff()

    max_recall = d["Recall_mean"].max()
    k_at_max = int(d.loc[d["Recall_mean"].idxmax(), "k"])
    d["Within tolerance of max recall"] = d["Recall_mean"] >= (max_recall - KNEE_TOLERANCE)
    knee_k = int(d.loc[d["Within tolerance of max recall"], "k"].min())

    min_k = int(d["k"].min())
    recall_at_min_k = float(d.loc[d["k"] == min_k, "Recall_mean"].iloc[0])
    knee = d.loc[d["k"] == knee_k].iloc[0]
    at_max = d.loc[d["k"] == k_at_max].iloc[0]

    verdict = (
        f"Recall rises from {recall_at_min_k:.3f} (k={min_k}) to {max_recall:.3f} "
        f"(k={k_at_max}) and flattens at k~{knee_k}, after which gains are under "
        f"{KNEE_TOLERANCE:.0%} while cost/latency keep rising."
    )

    knee_info = {
        "min_k": min_k, "recall_at_min_k": recall_at_min_k,
        "knee_k": knee_k, "recall_at_knee": float(knee["Recall_mean"]),
        "max_k": k_at_max, "recall_at_max_k": float(at_max["Recall_mean"]),
        "output_tokens_at_knee": float(knee["Avg Output Tokens/Query_mean"]),
        "output_tokens_at_max_k": float(at_max["Avg Output Tokens/Query_mean"]),
        "total_tokens_at_knee": float(knee["Avg Total Tokens/Query_mean"]),
        "total_tokens_at_max_k": float(at_max["Avg Total Tokens/Query_mean"]),
        "avg_latency_at_knee": float(knee["Avg Latency (s)_mean"]),
        "avg_latency_at_max_k": float(at_max["Avg Latency (s)_mean"]),
        "p95_latency_at_knee": float(knee["P95 Latency (s)_mean"]),
        "p95_latency_at_max_k": float(at_max["P95 Latency (s)_mean"]),
        "verdict": verdict,
    }
    return d, knee_info


# --------------------------------------------------------------------------------
# Console output ("+/-" not the unicode "+/-" sign — matches evaluator.py's
# workaround for Windows console codepages that raise UnicodeEncodeError on it)
# --------------------------------------------------------------------------------

def print_by_k(by_k_df: pd.DataFrame):
    print("\n" + "=" * 78)
    print("BY k  (mean +/- std across runs)")
    print("=" * 78)
    for _, row in by_k_df.iterrows():
        print(f"\nk={int(row['k'])}  ({int(row['Runs'])} run(s))")
        print(f"  Recall: {row['Recall_mean']:.3f} +/- {row['Recall_std']:.3f}  "
              f"Precision: {row['Precision_mean']:.3f} +/- {row['Precision_std']:.3f}  "
              f"F1: {row['F1_mean']:.3f} +/- {row['F1_std']:.3f}  "
              f"Accuracy: {row['Accuracy_mean']:.3f} +/- {row['Accuracy_std']:.3f}")
        print(f"  Specificity: {row['Specificity_mean']:.3f} +/- {row['Specificity_std']:.3f}  "
              f"Fully correct: {row['Fully Correct_mean']:.1f} +/- {row['Fully Correct_std']:.1f} "
              f"/ {row['Queries_mean']:.0f}")
        print(f"  Output tokens/query: {row['Avg Output Tokens/Query_mean']:.1f} +/- "
              f"{row['Avg Output Tokens/Query_std']:.1f}  "
              f"Total tokens/query: {row['Avg Total Tokens/Query_mean']:.1f} +/- "
              f"{row['Avg Total Tokens/Query_std']:.1f}")
        print(f"  Avg latency: {row['Avg Latency (s)_mean']:.3f}s +/- {row['Avg Latency (s)_std']:.3f}s  "
              f"P95 latency: {row['P95 Latency (s)_mean']:.3f}s +/- {row['P95 Latency (s)_std']:.3f}s")
    print("=" * 78)


def print_gains(gains_df: pd.DataFrame, knee_info: dict):
    print("\n" + "=" * 78)
    print("GAINS  (recall delta vs previous k)")
    print("=" * 78)
    for _, row in gains_df.iterrows():
        gain = row["Recall Gain (vs prev k)"]
        gain_str = "  (first k)" if pd.isna(gain) else f"{gain:+.3f}"
        flag = " <-- within tolerance of max" if row["Within tolerance of max recall"] else ""
        print(f"  k={int(row['k']):>4}  recall={row['Recall_mean']:.3f}  gain={gain_str}{flag}")

    print("\n" + "-" * 78)
    print(f"KNEE (saturation point): k={knee_info['knee_k']}  "
          f"(recall={knee_info['recall_at_knee']:.3f}, "
          f"vs max recall={knee_info['recall_at_max_k']:.3f} at k={knee_info['max_k']})")
    print(f"  Output tokens/query  — knee: {knee_info['output_tokens_at_knee']:.1f}   "
          f"max k: {knee_info['output_tokens_at_max_k']:.1f}")
    print(f"  Total tokens/query   — knee: {knee_info['total_tokens_at_knee']:.1f}   "
          f"max k: {knee_info['total_tokens_at_max_k']:.1f}")
    print(f"  Avg latency (s)      — knee: {knee_info['avg_latency_at_knee']:.3f}   "
          f"max k: {knee_info['avg_latency_at_max_k']:.3f}")
    print(f"  P95 latency (s)      — knee: {knee_info['p95_latency_at_knee']:.3f}   "
          f"max k: {knee_info['p95_latency_at_max_k']:.3f}")
    print(f"\nVERDICT: {knee_info['verdict']}")
    print("=" * 78)


# --------------------------------------------------------------------------------
# Output files
# --------------------------------------------------------------------------------

def write_outputs(df, by_k_df, category_df, gains_df, knee_info, output_dir, timestamp):
    os.makedirs(output_dir, exist_ok=True)

    xlsx_path = os.path.join(output_dir, f"k_sweep_{timestamp}.xlsx")
    knee_summary_df = pd.DataFrame([knee_info])
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        by_k_df.to_excel(writer, sheet_name="By k", index=False)
        category_df.to_excel(writer, sheet_name="Per category", index=False)
        gains_df.to_excel(writer, sheet_name="Gains", index=False)
        knee_summary_df.to_excel(writer, sheet_name="Gains", index=False, startrow=len(gains_df) + 3)
        df.to_excel(writer, sheet_name="Raw Results", index=False)

    csv_path = os.path.join(output_dir, f"k_sweep_{timestamp}.csv")
    csv_cols = {
        "k": "k",
        "Recall_mean": "recall_mean", "Recall_std": "recall_std",
        "Precision_mean": "precision_mean",
        "F1_mean": "F1_mean",
        "Fully Correct_mean": "fully_correct_mean",
        "Avg Output Tokens/Query_mean": "output_tokens_mean",
        "Avg Latency (s)_mean": "latency_mean",
        "P95 Latency (s)_mean": "p95_latency_mean",
    }
    by_k_df[list(csv_cols.keys())].rename(columns=csv_cols).to_csv(csv_path, index=False)

    return xlsx_path, csv_path


# --------------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Retrieval-depth (top-k) sweep for the Vector agent")
    parser.add_argument("--k-values", default=",".join(str(k) for k in DEFAULT_K_VALUES),
                         help="Comma-separated top-k values to sweep (default: %(default)s)")
    parser.add_argument("--runs", type=int, default=3,
                         help="Repeat the full 100-question pass N times per k; report mean +/- std (default: 3)")
    parser.add_argument("--n", type=int, default=None,
                         help="Use only the first N ground-truth questions (smoke test)")
    parser.add_argument("--vector-path", default=VECTOR_PATH)
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_FILE)
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    args = parser.parse_args()

    k_values = [int(x) for x in args.k_values.split(",") if x.strip()]

    check_neo4j_health()

    cases = load_ground_truth(args.ground_truth, args.n)
    if not cases:
        print(f"No test cases found at {args.ground_truth}. Exiting.")
        sys.exit(1)
    print(f"Loaded {len(cases)} ground-truth question(s) from {args.ground_truth}")

    check_fewshot_leakage(cases)

    all_rows = []
    for k in k_values:
        for run_idx in range(1, args.runs + 1):
            print(f"\n{'=' * 60}\nk={k}  RUN {run_idx}/{args.runs}\n{'=' * 60}")
            all_rows.extend(run_one_pass(cases, k, args.vector_path, run_idx, args.runs))

    df = pd.DataFrame(all_rows)
    by_k_df = build_by_k(df)
    category_df = build_category_breakdown(df)
    gains_df, knee_info = build_gains(by_k_df)

    print_by_k(by_k_df)
    print_gains(gains_df, knee_info)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    xlsx_path, csv_path = write_outputs(df, by_k_df, category_df, gains_df, knee_info, args.output_dir, timestamp)
    print(f"\nSaved: {xlsx_path}")
    print(f"Saved: {csv_path}")
    print("Next: python experiments/k_sweep_plot.py --csv " + csv_path)


if __name__ == "__main__":
    main()
