import os
import re
import sys
import time
import json
import argparse
from datetime import datetime
from pathlib import Path

import pandas as pd
import mlflow
from dotenv import load_dotenv

load_dotenv()

from model.VectorAgent import vector_agent_node
from model.GraphAgent import graph_agent_node
from model.HybridAgent import hybrid_agent_node
from model import HybridAgent as _hybrid_mod, VectorAgent as _vector_mod
from eval_common import check_answer, check_answer_llm, check_items_llm, fully_correct_mask, GRADER_MODEL

GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"
# vector store ต่ออาคาร (ชุดคำถามที่สร้างอัตโนมัติระบุ workspace ต่อข้อ) — อาคารที่ไม่มี vector store ใช้ได้กับ graph agent เท่านั้น
VECTOR_PATHS = {"chamchuri_01": "Data/Chamchuri/vector_store"}
AGENT_NODES = {"vector": vector_agent_node, "graph": graph_agent_node, "hybrid": hybrid_agent_node}
# คำถามข้ามอาคาร: MultiBuildingAgent (fan-out) ถูกลบแล้ว — ใช้ evaluator_multi.py แทน
CROSS_AGENTS = {}

# Gemini 2.5 Flash pricing, USD per token — VERIFY against https://ai.google.dev/pricing
# before trusting any cost figure derived from these; rates change and vary by tier.
PRICE_INPUT_PER_TOKEN = 0.30 / 1_000_000
PRICE_CACHED_INPUT_PER_TOKEN = 0.03 / 1_000_000
PRICE_OUTPUT_PER_TOKEN = 2.50 / 1_000_000
# gemini-embedding-001 standard-tier pricing per ai.google.dev/gemini-api/docs/pricing
# (checked 2026-07-23): $0.15 / 1M input tokens. LOUD CAVEAT: this codebase actually
# calls the model "models/gemini-embedding-2" (see model/VectorAgent.py), which is NOT
# the same model id as the pricing page's "gemini-embedding-001" — this constant
# ASSUMES they're priced the same. VERIFY against current pricing before trusting any
# embedding cost figure; if the assumption is wrong, every embedding-cost number below
# is wrong by whatever the real ratio is.
PRICE_EMBEDDING_PER_TOKEN = 0.15 / 1_000_000

_EMPTY_USAGE_STAGE = {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}


def _empty_usage() -> dict:
    return {"embedding": {"prompt_tokens": 0}, "cypher": dict(_EMPTY_USAGE_STAGE), "answer": dict(_EMPTY_USAGE_STAGE)}


def _empty_timing() -> dict:
    return {"retrieval_s": 0.0, "graph_s": 0.0, "synthesis_s": 0.0, "total_s": 0.0}


def load_ground_truth(filepath: str, n: int = None) -> list:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            cases = json.load(f)
    except Exception as e:
        print(f"Error loading ground truth file: {e}")
        return []
    return cases if n is None else cases[:n]


def compute_cost_fields(usage: dict) -> dict:
    """Break usage['cypher']/['answer'] into full-price vs cache-discounted vs output
    tokens (mirrors graph_cache_test.py's accounting) and price everything, including
    embedding tokens, which the old total_tokens-only contract silently dropped."""
    emb = usage.get("embedding", {}).get("prompt_tokens", 0)
    cy = usage.get("cypher", _EMPTY_USAGE_STAGE)
    an = usage.get("answer", _EMPTY_USAGE_STAGE)

    cypher_full = max(cy["prompt_tokens"] - cy["cached_tokens"], 0)
    cypher_cached = cy["cached_tokens"]
    cypher_output = cy["candidates_tokens"] + cy["thoughts_tokens"]

    answer_full = max(an["prompt_tokens"] - an["cached_tokens"], 0)
    answer_cached = an["cached_tokens"]
    answer_output = an["candidates_tokens"] + an["thoughts_tokens"]

    cost = (
        (cypher_full + answer_full) * PRICE_INPUT_PER_TOKEN
        + (cypher_cached + answer_cached) * PRICE_CACHED_INPUT_PER_TOKEN
        + (cypher_output + answer_output) * PRICE_OUTPUT_PER_TOKEN
        + emb * PRICE_EMBEDDING_PER_TOKEN
    )

    return {
        "Embedding Tokens": emb,
        "Cypher Full-Price Tokens": cypher_full,
        "Cypher Cached Tokens": cypher_cached,
        "Cypher Output Tokens": cypher_output,
        "Answer Full-Price Tokens": answer_full,
        "Answer Cached Tokens": answer_cached,
        "Answer Output Tokens": answer_output,
        "Cost (USD)": cost,
    }


def run_agent_pass(agent_name: str, workspace_id: str, vector_path: str, cases: list, run_idx: int,
                   grader: str = "llm", cross_agent: str = "none", top_k: int | None = None) -> list:
    """Runs one full pass over `cases` for one agent, tagged with run_idx. Returns a
    list of flat per-query result dicts (one row each).

    grader: "llm" (default) — TP/TN/FP/FN come from the LLM grader; "substring" — the
    original exact-substring grader. Both are always computed and stored, so either view
    can be summarized later ("TP (substring)" ... columns hold the substring result)."""
    node_fn = AGENT_NODES[agent_name]
    rows = []

    print(f"\n{'=' * 60}\nAGENT: {agent_name.upper()}  |  RUN: {run_idx}\n{'=' * 60}")

    for idx, tc in enumerate(cases, start=1):
        query_id = tc.get("query_id", f"Q-{idx}")
        category = tc.get("category") or tc.get("type", "Unknown")
        items = tc.get("items")  # ชุดคำถามแบบ item (qgen) — ถ้าไม่มี = ชุดเดิมแบบ expected_claims
        ws, vpath, node = workspace_id, vector_path, node_fn
        cross = bool(tc.get("workspace_ids")) and len(tc["workspace_ids"]) > 1
        if cross:
            if cross_agent == "none":
                print(f"[{agent_name}] SKIP {query_id}: cross-building question (ใช้ --cross-agent multi เพื่อทดสอบ)")
                continue
            ws, vpath, node = "cross:" + ",".join(w[-2:] for w in tc["workspace_ids"]), "", CROSS_AGENTS[cross_agent]
        elif tc.get("workspace_ids"):
            ws = tc["workspace_ids"][0]
            vpath = vector_path if ws == workspace_id else VECTOR_PATHS.get(ws, "")
            if agent_name in ("vector", "hybrid") and not vpath:
                print(f"[{agent_name}] SKIP {query_id}: ไม่มี vector store ของ {ws}")
                continue
        sub_category = tc.get("sub_category", "")
        query = tc.get("question", "")
        must_reject = tc.get("must_reject", False)
        expected_claims = tc.get("expected_claims") or [it["value"] for it in (items or []) if it["kind"] == "answerable"]
        expected_total = len(items) if items else (1 if must_reject else (len(expected_claims) if expected_claims else 1))

        print(f"[{agent_name}][run {run_idx}][{idx}/{len(cases)}] {query_id} | {query[:45]}...")

        state = {"query": query, "workspace_id": ws, "vector_path": vpath, "log": [],
                 "workspace_ids": tc.get("workspace_ids") or [ws]}
        if top_k is not None:  # ไม่ระบุ = ไม่ใส่ใน state = ค่าเริ่มต้นของ agent (พฤติกรรมเดิม)
            state["top_k"] = top_k
        # k ที่ใช้จริง: ส่งเอง > ค่าเริ่มต้นของ agent · None = agent ไม่ค้น vector หรือ agent ที่สคริปต์อื่นลงทะเบียนกำหนด k เอง
        k_used = top_k if top_k is not None else {"vector": _vector_mod.DEFAULT_TOP_K, "hybrid": _hybrid_mod.DEFAULT_TOP_K}.get(agent_name)

        with mlflow.start_run(run_name=f"{query_id}_{agent_name}_run{run_idx}"):
            start_time = time.monotonic()
            try:
                result = node(state)
            except Exception as e:
                result = {"final_answer": f"Error: {e}", "log": [str(e)]}
            latency = time.monotonic() - start_time

            final_answer = result.get("final_answer", "")
            vector_result = result.get("vector_result", "")
            graph_result = result.get("graph_result", "")
            usage = result.get("usage") or _empty_usage()
            timing = result.get("timing") or _empty_timing()
            total_tokens = result.get("total_tokens", 0)

            s_tp, s_tn, s_fp, s_fn = check_answer(must_reject, expected_claims, final_answer)
            item_extra = {}
            if items:  # 1 item = 1 ผล (docs/question_set_design.md)
                ir = check_items_llm(query, items, final_answer, tc.get("list_answer", False))
                l_tp, l_tn, l_fp, l_fn = ir["TP"], ir["TN"], ir["FP"], ir["FN"]
                grade = {"declined": None, "note": ir["grade"]["note"],
                         "claims": [{"claim": f"{i['id']}:{i.get('value', 'NOT IN DATA')}", "present": ir["outcomes"][i["id"]] in ("TP", "TN")}
                                    for i in items]}
                item_extra = {"Item Outcomes": json.dumps(ir["outcomes"]), "FP (fabricated)": ir["FP_fabricated"],
                              "FP (wrong)": ir["FP_wrong"], "FP (extra)": ir["FP_extra"],
                              "Extra Values": "; ".join(ir["grade"].get("extra_values_code") or ir["grade"]["extra_values"])}
            else:
                l_tp, l_tn, l_fp, l_fn, grade = check_answer_llm(query, must_reject, expected_claims, final_answer)
            tp, tn, fp, fn = (l_tp, l_tn, l_fp, l_fn) if grader == "llm" else (s_tp, s_tn, s_fp, s_fn)
            cost_fields = compute_cost_fields(usage)

            if must_reject:
                print(f"    -> [Negative] TN: {tn}/{expected_total} | FP: {fp} | Tokens: {total_tokens} "
                      f"| Cost: ${cost_fields['Cost (USD)']:.6f} | {latency:.2f}s")
            else:
                print(f"    -> [Positive] TP: {tp}/{expected_total} | FN: {fn}/{expected_total} | FP: {fp} "
                      f"| Tokens: {total_tokens} | Cost: ${cost_fields['Cost (USD)']:.6f} | {latency:.2f}s")

            mlflow.log_params({
                "agent": agent_name, "run": run_idx, "query_id": query_id, "query": query,
                "category": category, "sub_category": sub_category,
                "must_reject": must_reject, "expected_claims": str(expected_claims),
            })
            mlflow.log_metrics({
                "latency_s": latency,
                "retrieval_latency_s": timing.get("retrieval_s", 0.0),
                "graph_latency_s": timing.get("graph_s", 0.0),
                "synthesis_latency_s": timing.get("synthesis_s", 0.0),
                "TP": tp, "TN": tn, "FP": fp, "FN": fn,
                "total_tokens": total_tokens,
                "cost_usd": cost_fields["Cost (USD)"],
                **{k: v for k, v in cost_fields.items() if k != "Cost (USD)"},
            })
            if vector_result:
                mlflow.log_text(vector_result, "vector_result.txt")
            if graph_result:
                mlflow.log_text(graph_result, "graph_result.txt")

            rows.append({
                "Agent": agent_name, "Run": run_idx, "Workspace": ws, "Top K": k_used,
                "Query ID": query_id, "Category": category, "Sub Category": sub_category,
                "Query": query, "Must Reject": must_reject,
                "Expected Claims": ("; ".join(f"{i['id']}:{i.get('value', 'NOT IN DATA')}" for i in items) if items
                                    else ", ".join(str(c) for c in expected_claims)),
                "Agent Answer": final_answer,
                "TP": tp, "TN": tn, "FP": fp, "FN": fn, "Confusion Total": expected_total,
                "Grader": f"llm:{GRADER_MODEL}" if grader == "llm" else "substring",
                "TP (substring)": s_tp, "TN (substring)": s_tn, "FP (substring)": s_fp, "FN (substring)": s_fn,
                "TP (llm)": l_tp, "TN (llm)": l_tn, "FP (llm)": l_fp, "FN (llm)": l_fn,
                "LLM Declined": grade["declined"],
                "LLM Claims": "; ".join(f"{c['claim']}={'Y' if c['present'] else 'N'}" for c in grade["claims"]),
                "LLM Note": grade["note"],
                **item_extra,
                "Retrieval Latency (s)": round(timing.get("retrieval_s", 0.0), 3),
                "Graph Latency (s)": round(timing.get("graph_s", 0.0), 3),
                "Synthesis Latency (s)": round(timing.get("synthesis_s", 0.0), 3),
                "Total Latency (s)": round(latency, 3),
                **cost_fields,
                "Total Tokens": total_tokens,
                "Cypher Query": result.get("cypher_query", ""),
                "Vector Result": vector_result,
                "Graph Result": graph_result,
                "Logs": "\n".join(result.get("log", [])),
            })

    return rows


def summarize_group(g: pd.DataFrame) -> dict:
    """All headline metrics for one (agent, run[, category]) slice of results. Used
    both for the overall Summary sheet and the Category Breakdown sheet, aggregated
    across runs afterward — see build_summary()/build_category_breakdown()."""
    total_tp, total_tn = int(g["TP"].sum()), int(g["TN"].sum())
    total_fn = int(g["FN"].sum())
    fp_negative = int(g.loc[g["Must Reject"], "FP"].sum())
    fp_positive = int(g.loc[~g["Must Reject"], "FP"].sum())
    total_fp = fp_negative + fp_positive

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    total_items = total_tp + total_tn + total_fp + total_fn
    accuracy = (total_tp + total_tn) / total_items if total_items else 0.0

    # Specificity, two ways — the single-formula version conflates "correctly rejected
    # a must_reject query" with "answered a positive query but got it completely
    # wrong" because both land in the same FP bucket. "All FP" is kept only for
    # continuity with earlier numbers; "Negatives only" is the statistically correct
    # definition (restricted to the must_reject subset, where TN also lives).
    specificity_all_fp = total_tn / (total_tn + total_fp) if (total_tn + total_fp) else 0.0
    specificity_neg_only = total_tn / (total_tn + fp_negative) if (total_tn + fp_negative) else 0.0

    n_correct = int(fully_correct_mask(g).sum())
    total_tokens = int(g["Total Tokens"].sum())
    total_cost = float(g["Cost (USD)"].sum())

    return {
        "Queries": len(g),
        "TP": total_tp, "TN": total_tn, "FP": total_fp, "FN": total_fn,
        "FP (Negative rows)": fp_negative, "FP (Positive rows)": fp_positive,
        "Precision": precision, "Recall": recall, "F1": f1, "Accuracy": accuracy,
        "Specificity (all FP)": specificity_all_fp,
        "Specificity (negatives only)": specificity_neg_only,
        "Total Tokens": total_tokens,
        "Total Cost (USD)": total_cost,
        "Avg Tokens/Query": total_tokens / len(g) if len(g) else 0.0,
        "Avg Cost/Query (USD)": total_cost / len(g) if len(g) else 0.0,
        "Fully Correct Queries": n_correct,
        "Tokens per Correct Answer": total_tokens / n_correct if n_correct else None,
        "Cost per Correct Answer (USD)": total_cost / n_correct if n_correct else None,
        "Avg Retrieval Latency (s)": g["Retrieval Latency (s)"].mean(),
        "Avg Graph Latency (s)": g["Graph Latency (s)"].mean(),
        "Avg Synthesis Latency (s)": g["Synthesis Latency (s)"].mean(),
        "Avg Total Latency (s)": g["Total Latency (s)"].mean(),
    }


def _aggregate_mean_std(per_run_df: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    """Given one summary row per (group_cols..., Run), aggregate to one row per
    group_cols with {metric}_mean / {metric}_std across the Runs column. std is NaN
    when there's only one run — pandas' default ddof=1 gives this for free, which
    correctly communicates 'not enough runs to estimate variance' rather than a
    misleading 0.0."""
    metric_cols = [c for c in per_run_df.columns if c not in group_cols and c != "Run"]
    rows = []
    for keys, g in per_run_df.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["Runs"] = len(g)
        for c in metric_cols:
            row[f"{c}_mean"] = g[c].mean()
            row[f"{c}_std"] = g[c].std()
        rows.append(row)
    return pd.DataFrame(rows)


def build_runs_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (agent, run), g in df.groupby(["Agent", "Run"]):
        row = summarize_group(g)
        row["Agent"] = agent
        row["Run"] = run
        rows.append(row)
    return pd.DataFrame(rows)


def build_summary(runs_summary_df: pd.DataFrame) -> pd.DataFrame:
    """The system is nondeterministic even at temperature 0 (generated Cypher differs
    ~90% between identical runs), so a single run's numbers aren't trustworthy on
    their own — every metric here is a mean ± std across --runs full passes."""
    return _aggregate_mean_std(runs_summary_df, ["Agent"])


def build_category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    per_run_rows = []
    for (agent, category, sub_category, run), g in df.groupby(["Agent", "Category", "Sub Category", "Run"]):
        row = summarize_group(g)
        row.update({"Agent": agent, "Category": category, "Sub Category": sub_category, "Run": run})
        per_run_rows.append(row)
    per_run_df = pd.DataFrame(per_run_rows)
    return _aggregate_mean_std(per_run_df, ["Agent", "Category", "Sub Category"])


def build_comparison(df: pd.DataFrame, agents: list) -> pd.DataFrame:
    """One row per query_id, per-agent columns (fully-correct rate across runs, mean
    TP/FN/FP, mean tokens/cost/latency) — designed to show which queries the cheap
    Vector agent already answers correctly vs which genuinely need Graph or Hybrid, to
    inform a routing strategy."""
    per_query_agent_rows = []
    for (agent, qid), g in df.groupby(["Agent", "Query ID"]):
        per_query_agent_rows.append({
            "Agent": agent, "Query ID": qid,
            "Category": g["Category"].iloc[0], "Sub Category": g["Sub Category"].iloc[0],
            "Query": g["Query"].iloc[0], "Must Reject": bool(g["Must Reject"].iloc[0]),
            "FullyCorrectRate": fully_correct_mask(g).mean(),
            "TP": g["TP"].mean(), "FN": g["FN"].mean(), "FP": g["FP"].mean(),
            "Tokens": g["Total Tokens"].mean(), "Cost": g["Cost (USD)"].mean(),
            "Latency_s": g["Total Latency (s)"].mean(),
        })
    pq_df = pd.DataFrame(per_query_agent_rows)
    if pq_df.empty:
        return pq_df

    base = pq_df[["Query ID", "Category", "Sub Category", "Query", "Must Reject"]].drop_duplicates("Query ID")
    comparison_df = base.set_index("Query ID")

    metric_cols = ["FullyCorrectRate", "TP", "FN", "FP", "Tokens", "Cost", "Latency_s"]
    for agent in agents:
        sub = pq_df[pq_df["Agent"] == agent].set_index("Query ID")
        for m in metric_cols:
            comparison_df[f"{agent}_{m}"] = sub[m]

    return comparison_df.reset_index()


def print_summary(summary_df: pd.DataFrame):
    # "+/-" not "±": the default Windows console codepage (cp874/cp1252/etc, not
    # UTF-8) raises UnicodeEncodeError on '±' and crashes the whole run right after
    # all queries already completed — ASCII-only keeps this printable everywhere.
    print("\n" + "=" * 70)
    print("EVALUATION SUMMARY (mean +/- std across runs)")
    print("=" * 70)
    for _, row in summary_df.iterrows():
        std_note = "" if row["Runs"] > 1 else "  (single run - no std available)"
        print(f"\nAgent: {row['Agent']}  ({int(row['Runs'])} run(s)){std_note}")
        print(f"  Precision: {row['Precision_mean']:.3f} +/- {row['Precision_std']:.3f}  "
              f"Recall: {row['Recall_mean']:.3f} +/- {row['Recall_std']:.3f}  "
              f"F1: {row['F1_mean']:.3f} +/- {row['F1_std']:.3f}")
        print(f"  Accuracy: {row['Accuracy_mean']:.3f} +/- {row['Accuracy_std']:.3f}  "
              f"Specificity(all FP): {row['Specificity (all FP)_mean']:.3f} +/- {row['Specificity (all FP)_std']:.3f}  "
              f"Specificity(neg only): {row['Specificity (negatives only)_mean']:.3f} +/- "
              f"{row['Specificity (negatives only)_std']:.3f}")
        print(f"  Tokens/query: {row['Avg Tokens/Query_mean']:.1f} +/- {row['Avg Tokens/Query_std']:.1f}  "
              f"Cost/query: ${row['Avg Cost/Query (USD)_mean']:.6f} +/- ${row['Avg Cost/Query (USD)_std']:.6f}")
        print(f"  Fully correct: {row['Fully Correct Queries_mean']:.1f} +/- {row['Fully Correct Queries_std']:.1f} "
              f"/ {row['Queries_mean']:.0f}")
    print("=" * 70)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", required=True, choices=["vector", "graph", "hybrid", "all"], help="Select agent(s) to test")
    parser.add_argument("--workspace-id", default="chamchuri_01")
    parser.add_argument("--vector-path", default="Data/Chamchuri/vector_store")
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_FILE)
    parser.add_argument("--n", type=int, default=None, help="Number of queries to pull from the ground-truth file (default: all)")
    parser.add_argument("--top-k", type=int, default=None,
                        help="k ของการค้น vector (Vector/Hybrid) · ไม่ระบุ = ค่าเริ่มต้นเดิม (Vector 25, Hybrid 50)")
    parser.add_argument("--runs", type=int, default=1, help="Repeat the whole evaluation N times; report mean +/- std (default: 1)")
    parser.add_argument("--output", help="Path to save the .xlsx report (default: Results/eval_<agent>_<timestamp>.xlsx)")
    parser.add_argument("--cross-agent", choices=["none", "multi"], default="none",
                        help="คำถามข้ามอาคาร: none = ข้าม, multi = ถามทุกอาคารแล้วรวมคำตอบ (MultiBuildingAgent)")
    parser.add_argument("--grader", choices=["llm", "substring"], default="llm",
                        help="Which grader fills TP/TN/FP/FN (default: llm). Both are always stored; the other "
                             "one is summarized in its own sheet.")
    args = parser.parse_args()
    if args.cross_agent == "multi":
        parser.error("--cross-agent multi ใช้ไม่ได้แล้ว: model/MultiBuildingAgent.py ถูกลบ "
                     "(ผลเดิมอยู่ที่ Results/eval_graph_multi_qset_n300_s3_20261005.xlsx) "
                     "คำถามข้ามอาคารให้ใช้ evaluator_multi.py")

    cases = load_ground_truth(args.ground_truth, args.n)
    if not cases:
        print("No test cases found. Exiting.")
        sys.exit(1)

    agents = ["vector", "graph", "hybrid"] if args.agent == "all" else [args.agent]

    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("BIM_Evaluation")
    mlflow.langchain.autolog(log_traces=True)

    all_rows = []
    for run_idx in range(1, args.runs + 1):
        for agent in agents:
            all_rows.extend(
                run_agent_pass(agent, args.workspace_id, args.vector_path, cases, run_idx, grader=args.grader,
                               cross_agent=args.cross_agent, top_k=args.top_k)
            )

    df = pd.DataFrame(all_rows)
    runs_summary_df = build_runs_summary(df)
    summary_df = build_summary(runs_summary_df)
    category_df = build_category_breakdown(df)
    comparison_df = build_comparison(df, agents)

    print_summary(summary_df)
    other = "substring" if args.grader == "llm" else "llm"
    other_df = df.drop(columns=["TP", "TN", "FP", "FN"]).rename(columns={f"{c} ({other})": c for c in ("TP", "TN", "FP", "FN")})
    other_summary_df = build_summary(build_runs_summary(other_df))
    print(f"\n[{other} grader, for comparison]")
    print_summary(other_summary_df)

    with mlflow.start_run(run_name=f"AGGREGATE_{args.agent}"):
        mlflow.log_params({"agent": args.agent, "runs": args.runs, "n_queries": len(cases)})
        for _, row in summary_df.iterrows():
            prefix = row["Agent"]
            for col in summary_df.columns:
                if col in ("Agent", "Runs") or not col.endswith(("_mean", "_std")):
                    continue
                val = row[col]
                if pd.notna(val):
                    # MLflow metric names only allow alnum/underscore/dash/period/
                    # space/slash — "FP (Negative rows)_mean" etc need sanitizing.
                    metric_name = re.sub(r"[^A-Za-z0-9_\-. /]", "_", f"{prefix}_{col}")
                    mlflow.log_metric(metric_name, float(val))

    os.makedirs("Results", exist_ok=True)
    if args.output:
        xlsx_path = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        xlsx_path = f"Results/eval_{args.agent}_{timestamp}.xlsx"

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Results", index=False)
        runs_summary_df.to_excel(writer, sheet_name="Summary Per Run", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        category_df.to_excel(writer, sheet_name="Category Breakdown", index=False)
        other_summary_df.to_excel(writer, sheet_name=f"Summary ({other})", index=False)
        if not comparison_df.empty:
            comparison_df.to_excel(writer, sheet_name="Agent Comparison", index=False)

    sheets = "Results, Summary Per Run, Summary, Category Breakdown" + (", Agent Comparison" if not comparison_df.empty else "")
    print(f"\nResults saved to: {xlsx_path}  (sheets: {sheets})")
    print("For detailed execution traces, run: mlflow ui")


if __name__ == "__main__":
    main()
