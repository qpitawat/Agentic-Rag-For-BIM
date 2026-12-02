import os
import re
import json
import argparse
from dataclasses import dataclass, asdict
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()

from bim_rag.evaluation.grading import check_answer as _eval_check_answer
from bim_rag.config import RESULTS_REL

# data leakage

GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"

# questions whose text is in, or very close to, the few-shot examples of the Graph/Hybrid
# Cypher prompt (Vector has no few-shot):
#   F-005, R-007  exact text
#   M-001, M-008  paraphrase
#   F-020, M-004  same template, only the floor number differs
# excluded by default (agreed 2026-07-28)
LEAKED_QUERY_IDS = {"F-005", "R-007", "M-001", "M-008", "F-020", "M-004"}


def print_leaked_list():
    print("Leaked query_ids (few-shot examples overlap ground_truth.json), excluded by default:")
    for qid in sorted(LEAKED_QUERY_IDS):
        print(f"  {qid}")


def load_ground_truth(filepath: str = GROUND_TRUTH_FILE, n: int = None, exclude_leaked: bool = True) -> list:
    with open(filepath, "r", encoding="utf-8") as f:
        cases = json.load(f)
    total = len(cases)

    excluded = 0
    if exclude_leaked:
        kept = [c for c in cases if c.get("query_id") not in LEAKED_QUERY_IDS]
        excluded = total - len(kept)
        cases = kept

    if n is not None:
        cases = cases[:n]

    leak_note = f", {excluded} excluded as leaked few-shot examples" if exclude_leaked else " (leak exclusion OFF)"
    print(f"Ground truth: scoring {len(cases)} of {total} questions{leak_note}.")
    return cases


# grading: thin wrapper around grading.check_answer, which stays the only rule set

def check_answer(expected_claims: list, must_reject: bool, agent_answer: str, answer_type: str = None) -> tuple[int, int, int, int]:
    return _eval_check_answer(must_reject, expected_claims, agent_answer)


# copy of the rejection_phrases list inside grading.check_answer; keep the two in sync
_REJECTION_PHRASES = ["i don't know", "none", "not found", "no data"]


def is_rejection(answer_text: str) -> bool:
    text = (answer_text or "").lower()
    return any(p in text for p in _REJECTION_PHRASES)


# Gemini 2.5 Flash, USD per token (same values as the evaluator). Check current prices before use.
PRICE_INPUT_PER_TOKEN = 0.30 / 1_000_000
PRICE_CACHED_INPUT_PER_TOKEN = 0.03 / 1_000_000
PRICE_OUTPUT_PER_TOKEN = 2.50 / 1_000_000
# gemini-embedding-001 price, $0.15 / 1M input tokens (checked 2026-07-23).
# The code calls gemini-embedding-2; this assumes both cost the same.
PRICE_EMBEDDING_PER_TOKEN = 0.15 / 1_000_000


def compute_cost(full_price_tokens: int, cached_tokens: int, output_tokens: int, embedding_tokens: int) -> float:
    return (
        full_price_tokens * PRICE_INPUT_PER_TOKEN
        + cached_tokens * PRICE_CACHED_INPUT_PER_TOKEN
        + output_tokens * PRICE_OUTPUT_PER_TOKEN
        + embedding_tokens * PRICE_EMBEDDING_PER_TOKEN
    )


_EMPTY_STAGE = {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}


def empty_usage() -> dict:
    return {"embedding": {"prompt_tokens": 0}, "cypher": dict(_EMPTY_STAGE), "answer": dict(_EMPTY_STAGE)}


def merge_usage_stage(into_stage: dict, add_stage: dict) -> None:
    for k in _EMPTY_STAGE:
        into_stage[k] = into_stage.get(k, 0) + (add_stage.get(k, 0) if add_stage else 0)


def merge_usage(into_usage: dict, add_usage: dict) -> None:
    """Add one usage dict (embedding/cypher/answer) into another, in place."""
    if not add_usage:
        return
    into_usage["embedding"]["prompt_tokens"] += add_usage.get("embedding", {}).get("prompt_tokens", 0)
    merge_usage_stage(into_usage["cypher"], add_usage.get("cypher", _EMPTY_STAGE))
    merge_usage_stage(into_usage["answer"], add_usage.get("answer", _EMPTY_STAGE))


def usage_to_tokens(usage: dict) -> tuple[int, int, int, int]:
    emb = usage.get("embedding", {}).get("prompt_tokens", 0)
    cy = usage.get("cypher", _EMPTY_STAGE)
    an = usage.get("answer", _EMPTY_STAGE)

    full = max(cy["prompt_tokens"] - cy["cached_tokens"], 0) + max(an["prompt_tokens"] - an["cached_tokens"], 0)
    cached = cy["cached_tokens"] + an["cached_tokens"]
    output = cy["candidates_tokens"] + cy["thoughts_tokens"] + an["candidates_tokens"] + an["thoughts_tokens"]
    return full, cached, output, emb


# per-query record and xlsx writer

@dataclass
class QueryResult:
    query_id: str
    category: str
    sub_category: str
    must_reject: bool
    question: str
    expected_claims: str
    agent_answer: str
    TP: int
    TN: int
    FP: int
    FN: int
    fully_correct: bool
    loop_iterations: int
    escalated: bool
    full_price_tokens: int
    cached_tokens: int
    output_tokens: int
    embedding_tokens: int
    cost_usd: float
    latency_s: float
    cypher_query: str
    rows_returned: int
    exec_error: str
    loop_trace: str
    # extra columns for the --runs mean/std and iteration-cap stats; kept at the end
    run: int = 1
    hit_iteration_cap: bool = False


def build_result(*, query_id, category, sub_category, must_reject, question, expected_claims,
                  agent_answer, tp, tn, fp, fn, loop_iterations, escalated, usage, latency_s,
                  cypher_query="", rows_returned=0, exec_error="", loop_trace=None, run=1,
                  hit_iteration_cap=False) -> QueryResult:
    full, cached, output, emb = usage_to_tokens(usage)
    cost = compute_cost(full, cached, output, emb)
    return QueryResult(
        query_id=query_id, category=category, sub_category=sub_category or "",
        must_reject=bool(must_reject), question=question,
        expected_claims=", ".join(str(c) for c in (expected_claims or [])),
        agent_answer=agent_answer,
        TP=tp, TN=tn, FP=fp, FN=fn,
        fully_correct=bool(fn == 0 and fp == 0),
        loop_iterations=loop_iterations, escalated=bool(escalated),
        full_price_tokens=full, cached_tokens=cached, output_tokens=output, embedding_tokens=emb,
        cost_usd=cost, latency_s=latency_s,
        cypher_query=cypher_query or "", rows_returned=rows_returned or 0, exec_error=exec_error or "",
        loop_trace=json.dumps(loop_trace) if loop_trace is not None else "[]",
        run=run, hit_iteration_cap=bool(hit_iteration_cap),
    )


def results_to_df(rows: list[QueryResult]) -> pd.DataFrame:
    return pd.DataFrame([asdict(r) for r in rows])


# summaries: mean/std over --runs and per category

def summarize_group(g: pd.DataFrame) -> dict:
    total_tp, total_tn, total_fn = int(g["TP"].sum()), int(g["TN"].sum()), int(g["FN"].sum())
    fp_negative = int(g.loc[g["must_reject"], "FP"].sum())
    fp_positive = int(g.loc[~g["must_reject"], "FP"].sum())
    total_fp = fp_negative + fp_positive

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    total_items = total_tp + total_tn + total_fp + total_fn
    accuracy = (total_tp + total_tn) / total_items if total_items else 0.0

    # specificity = TN / (TN + all FP), counting every FP in this slice, not only must_reject rows
    specificity = total_tn / (total_tn + total_fp) if (total_tn + total_fp) else 0.0

    n_correct = int(g["fully_correct"].sum())
    total_cost = float(g["cost_usd"].sum())
    total_tokens = int((g["full_price_tokens"] + g["cached_tokens"] + g["output_tokens"] + g["embedding_tokens"]).sum())

    return {
        "queries": len(g),
        "TP": total_tp, "TN": total_tn, "FP": total_fp, "FN": total_fn,
        "FP_negative": fp_negative, "FP_positive": fp_positive,
        "precision": precision, "recall": recall, "f1": f1, "accuracy": accuracy,
        "specificity": specificity,
        "fully_correct": n_correct,
        "cost_usd_total": total_cost,
        "cost_per_query": total_cost / len(g) if len(g) else 0.0,
        "cost_per_correct": total_cost / n_correct if n_correct else None,
        "tokens_per_correct": total_tokens / n_correct if n_correct else None,
        "escalated_count": int(g["escalated"].sum()),
        "mean_loop_iterations": g["loop_iterations"].mean(),
        "median_loop_iterations": g["loop_iterations"].median(),
        "max_loop_iterations": g["loop_iterations"].max(),
        "pct_hit_iteration_cap": g["hit_iteration_cap"].mean() * 100,
        "mean_latency_s": g["latency_s"].mean(),
    }


def _aggregate_mean_std(per_run_df: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    metric_cols = [c for c in per_run_df.columns if c not in group_cols and c != "run"]
    rows = []
    for keys, g in per_run_df.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["runs"] = len(g)
        for c in metric_cols:
            row[f"{c}_mean"] = g[c].mean()
            row[f"{c}_std"] = g[c].std()
        rows.append(row)
    return pd.DataFrame(rows)


def build_runs_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for run, g in df.groupby("run"):
        row = summarize_group(g)
        row["run"] = run
        rows.append(row)
    return pd.DataFrame(rows)


def build_summary(runs_summary_df: pd.DataFrame) -> pd.DataFrame:
    tmp = runs_summary_df.copy()
    tmp["_all"] = "all"
    return _aggregate_mean_std(tmp, ["_all"]).drop(columns=["_all"])


def build_category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    per_run_rows = []
    for (category, sub_category, run), g in df.groupby(["category", "sub_category", "run"]):
        row = summarize_group(g)
        row.update({"category": category, "sub_category": sub_category, "run": run})
        per_run_rows.append(row)
    per_run_df = pd.DataFrame(per_run_rows)
    return _aggregate_mean_std(per_run_df, ["category", "sub_category"])


def print_summary(summary_df: pd.DataFrame, title: str):
    # "+/-" instead of the plus-minus sign: non-UTF-8 Windows consoles cannot print it
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)
    for _, row in summary_df.iterrows():
        std_note = "" if row["runs"] > 1 else "  (single run - no std available)"
        print(f"\n{int(row['runs'])} run(s){std_note}")
        print(f"  Precision: {row['precision_mean']:.3f} +/- {row['precision_std']:.3f}  "
              f"Recall: {row['recall_mean']:.3f} +/- {row['recall_std']:.3f}  "
              f"F1: {row['f1_mean']:.3f} +/- {row['f1_std']:.3f}")
        print(f"  Accuracy: {row['accuracy_mean']:.3f} +/- {row['accuracy_std']:.3f}  "
              f"Specificity: {row['specificity_mean']:.3f} +/- {row['specificity_std']:.3f}")
        print(f"  FP (negative rows): {row['FP_negative_mean']:.1f} +/- {row['FP_negative_std']:.1f}  "
              f"FP (positive rows): {row['FP_positive_mean']:.1f} +/- {row['FP_positive_std']:.1f}")
        print(f"  Fully correct: {row['fully_correct_mean']:.1f} +/- {row['fully_correct_std']:.1f} / {row['queries_mean']:.0f}")
        cpc = row['cost_per_correct_mean']
        cpc_s = f"${cpc:.6f}" if pd.notna(cpc) else "N/A (0 fully-correct)"
        print(f"  Cost/query: ${row['cost_per_query_mean']:.6f} +/- ${row['cost_per_query_std']:.6f}  "
              f"Cost/correct: {cpc_s}")
        print(f"  Loop iterations — mean: {row['mean_loop_iterations_mean']:.2f}  "
              f"median: {row['median_loop_iterations_mean']:.2f}  max: {row['max_loop_iterations_mean']:.2f}  "
              f"hit-cap: {row['pct_hit_iteration_cap_mean']:.1f}%")
        print(f"  Escalated (still refusing after the loop): {row['escalated_count_mean']:.1f} +/- {row['escalated_count_std']:.1f}")
    print("=" * 70)


def write_report(df: pd.DataFrame, xlsx_path: str):
    os.makedirs(os.path.dirname(xlsx_path) or ".", exist_ok=True)
    runs_summary_df = build_runs_summary(df)
    summary_df = build_summary(runs_summary_df)
    category_df = build_category_breakdown(df)

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Results", index=False)
        runs_summary_df.to_excel(writer, sheet_name="Summary Per Run", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        category_df.to_excel(writer, sheet_name="Category Breakdown", index=False)

    print(f"\nSaved: {xlsx_path}  (sheets: Results, Summary Per Run, Summary, Category Breakdown)")
    return summary_df, category_df


def output_path(agent_name: str, loop_on: bool, output_arg: str = None) -> str:
    if output_arg:
        return output_arg
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    loop_tag = "loop_on" if loop_on else "loop_off"
    return f"{RESULTS_REL}/{agent_name}_{loop_tag}_{timestamp}.xlsx"


# CLI

def build_arg_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--workspace-id", default="chamchuri_01")
    p.add_argument("--vector-path", default="Data/Chamchuri/vector_store")
    p.add_argument("--ground-truth", default=GROUND_TRUTH_FILE)
    p.add_argument("--n", type=int, default=None, help="Only run the first N ground-truth questions (quick check)")
    p.add_argument("--runs", type=int, default=1, help="Repeat the whole evaluation N times; report mean +/- std")
    p.add_argument("--loop", choices=["on", "off"], default="off")
    p.add_argument("--exclude-leaked", action=argparse.BooleanOptionalAction, default=True,
                    help="Drop query_ids in LEAKED_QUERY_IDS from scoring (default: on)")
    p.add_argument("--output", help="Path to save the .xlsx report (default: Results/<agent>_<loop>_<timestamp>.xlsx)")
    return p


# vector k-growth loop, used by vector_loop and hybrid_loop

# FAISS returns L2 distance (lower = closer). A chunk counts as relevant when distance <= this.
# Not tuned yet.
RELEVANCE_SCORE_THRESHOLD = 1.0

# asset tag pattern for this dataset (FCU-4-01, ACU-3-21, CEN88-CAM-1A-01, MDB-1).
# Only used to see if a bigger k still finds new items, never for grading.
_ITEM_PATTERN = re.compile(r"\b[A-Za-z]{2,}(?:-[A-Za-z0-9]+){1,}\b")


def extract_items(text: str) -> set:
    return {m.upper() for m in _ITEM_PATTERN.findall(text or "")}


def relevant_chunk_texts(scored_docs) -> list:
    return [doc.page_content for doc, score in scored_docs if score <= RELEVANCE_SCORE_THRESHOLD]


def guarded_item_count(answer_text: str, scored_docs) -> tuple[int, set]:
    items = extract_items(answer_text)
    texts_upper = [t.upper() for t in relevant_chunk_texts(scored_docs)]
    if not texts_upper:
        return 0, set()
    grounded = {it for it in items if any(it in t for t in texts_upper)}
    return len(grounded), grounded


_genai_client_cache = {}


def _genai_client() -> genai.Client:
    if "c" not in _genai_client_cache:
        _genai_client_cache["c"] = genai.Client(api_key=os.getenv("Gemini_key"))
    return _genai_client_cache["c"]


def count_embedding_tokens(model_name: str, text: str) -> int:
    if not text:
        return 0
    try:
        return _genai_client().models.count_tokens(model=model_name, contents=text).total_tokens or 0
    except Exception:
        return 0


def get_scored_docs(get_vectorstore_fn, vector_path: str, query: str, k: int):
    vdb = get_vectorstore_fn(vector_path)
    return vdb.similarity_search_with_score(query, k=k)


def run_kgrowth_loop(get_answer_and_docs, top_k=10, step=10, k_max=50, cap=5):
    k = top_k
    prev_item_count = None
    iterations = 0
    trace = []
    agg_usage = empty_usage()
    total_latency = 0.0
    final_answer = ""
    stop_reason = "cap"

    while True:
        iterations += 1
        answer, scored_docs, usage, latency = get_answer_and_docs(k)
        final_answer = answer
        merge_usage(agg_usage, usage)
        total_latency += latency

        item_count, grounded = guarded_item_count(answer, scored_docs)
        trace.append({
            "k": k, "item_count": item_count,
            "raw_item_count": len(extract_items(answer)),
        })

        if prev_item_count is not None and item_count <= prev_item_count:
            stop_reason = "stable"
            break
        if k >= k_max:
            stop_reason = "k_max"
            break
        if iterations >= cap:
            stop_reason = "cap"
            break
        prev_item_count = item_count
        k = min(k + step, k_max)

    escalated = is_rejection(final_answer)
    hit_cap = stop_reason == "cap"
    return final_answer, agg_usage, total_latency, trace, iterations, stop_reason, escalated, hit_cap


# Cypher repair loop, used by graph_loop and hybrid_loop. Runs only after the first
# generated query fails.

def build_repair_prompt(workspace_id: str, query: str, failed_cypher: str, error_message: str) -> str:
    return f"""The following Cypher query failed when run against Neo4j.

Original question: "{query}"
Workspace: {workspace_id}

Failed Cypher:
{failed_cypher}

Neo4j error:
{error_message}

Fix the Cypher query so it runs successfully and still answers the original question.
Use only relationship types and property names already established for this graph
(unchanged from the failed query unless they are the cause of the error). Raw Cypher
only, no markdown fences, no explanation.

Fixed Cypher:"""


def run_cypher_repair_loop(initial_cypher: str, initial_cypher_usage: dict, exec_fn, repair_gen_fn, max_repairs: int = 3):
    cypher = initial_cypher
    cypher_usage = dict(initial_cypher_usage) if initial_cypher_usage else dict(_EMPTY_STAGE)
    attempts = 0
    trace = []

    while True:
        try:
            rows = exec_fn(cypher)
            outcome = "success" if attempts == 0 else "repaired"
            return {
                "cypher": cypher, "rows": rows, "exec_error": "", "attempts": attempts,
                "repair_trace": trace, "outcome": outcome, "cypher_usage": cypher_usage,
            }
        except Exception as e:
            error_msg = str(e)
            trace.append({"attempt": attempts, "cypher": cypher, "error": error_msg})
            if attempts >= max_repairs:
                return {
                    "cypher": cypher, "rows": None, "exec_error": error_msg, "attempts": attempts,
                    "repair_trace": trace, "outcome": "cap_reached", "cypher_usage": cypher_usage,
                }
            attempts += 1
            try:
                new_cypher, repair_usage = repair_gen_fn(cypher, error_msg)
            except Exception as gen_e:
                gen_err = f"Repair generation failed: {gen_e}"
                trace.append({"attempt": attempts, "cypher": cypher, "error": gen_err})
                return {
                    "cypher": cypher, "rows": None, "exec_error": gen_err, "attempts": attempts,
                    "repair_trace": trace, "outcome": "repair_gen_failed", "cypher_usage": cypher_usage,
                }
            merge_usage_stage(cypher_usage, repair_usage)
            cypher = new_cypher
