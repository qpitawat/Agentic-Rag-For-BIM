"""
Shared helpers for vector_test.py / graph_test.py / hybrid_test.py — the three
standalone "agent + loop" harnesses used to measure each agent WITH and WITHOUT its
loop before a router gets built on top of them.

This module is imported by all three harnesses so their grading, cost accounting,
summary math, and loop engines can never drift apart from each other. It does NOT
import evaluator.py or graph_cache_test.py (those stay untouched for reproducibility of
old numbers) and it does NOT import the agent modules at the top level (each harness
imports the one agent module it needs) — this file only depends on eval_common.py for
grading and on generic libraries otherwise.
"""
import os
import re
import json
import argparse
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from google import genai

load_dotenv()

from eval_common import check_answer as _eval_check_answer

# ---------------------------------------------------------------------------
# STEP 0 — data leakage
# ---------------------------------------------------------------------------

GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"

# Confirmed by manually diffing ground_truth.json against the _FEW_SHOT_EXAMPLES block
# that is byte-identical in model/GraphAgent.py and model/HybridAgent.py (VectorAgent
# has no few-shot examples, so it is not affected):
#   F-005  exact text match  ("brand of the generator with model G12K364290")
#   R-007  exact text match  ("Where are the Cold Water Transfer Pumps located?")
#   M-001  paraphrase        (VRV indoor units / floor M2 total BTU vs cooling capacity)
#   M-008  paraphrase        (cameras on floors with >=1 TRANE AC)
#   F-020  same template, only the floor number changed (floor 4 vs the few-shot's floor 6)
#   M-004  same template, only the floor number changed (floor 1 vs the few-shot's floor 6)
# Confirmed with the user 2026-07-28: all six are excluded by default.
LEAKED_QUERY_IDS = {"F-005", "R-007", "M-001", "M-008", "F-020", "M-004"}


def print_leaked_list():
    print("Leaked query_ids (few-shot examples overlap ground_truth.json), excluded by default:")
    for qid in sorted(LEAKED_QUERY_IDS):
        print(f"  {qid}")


def load_ground_truth(filepath: str = GROUND_TRUTH_FILE, n: int = None, exclude_leaked: bool = True) -> list:
    """Loads ground_truth.json as-is (never mutates the file) and optionally drops the
    leaked query_ids in LEAKED_QUERY_IDS. Always prints how many questions will actually
    be scored so the denominator is never ambiguous."""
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


# ---------------------------------------------------------------------------
# Grading — thin wrapper around eval_common.check_answer. Rules are NOT reinvented
# here; eval_common.py is the single source of truth (also used by evaluator.py and
# graph_cache_test.py) and is left untouched.
# ---------------------------------------------------------------------------

def check_answer(expected_claims: list, must_reject: bool, agent_answer: str, answer_type: str = None) -> tuple[int, int, int, int]:
    """(tp, tn, fp, fn) for one query. `answer_type` is accepted for interface
    completeness (per-answer-type grading may be wanted later) but is currently unused —
    eval_common.check_answer has no notion of it and its rules are not being changed."""
    return _eval_check_answer(must_reject, expected_claims, agent_answer)


# Mirrors the `rejection_phrases` list defined inline inside eval_common.check_answer
# exactly. Duplicated (not imported) because eval_common.py is shared with evaluator.py
# and must stay untouched for old-run reproducibility — if that inline list ever
# changes, update this one too.
_REJECTION_PHRASES = ["i don't know", "none", "not found", "no data"]


def is_rejection(answer_text: str) -> bool:
    text = (answer_text or "").lower()
    return any(p in text for p in _REJECTION_PHRASES)


# ---------------------------------------------------------------------------
# Pricing — Gemini 2.5 Flash, USD per token. VERIFY against https://ai.google.dev/pricing
# before trusting any cost figure; rates change and vary by tier. Values kept identical
# to evaluator.py's constants for consistency across old and new harnesses.
# ---------------------------------------------------------------------------
PRICE_INPUT_PER_TOKEN = 0.30 / 1_000_000
PRICE_CACHED_INPUT_PER_TOKEN = 0.03 / 1_000_000
PRICE_OUTPUT_PER_TOKEN = 2.50 / 1_000_000
# gemini-embedding-001 standard-tier pricing per ai.google.dev/gemini-api/docs/pricing
# (checked 2026-07-23): $0.15 / 1M input tokens. LOUD CAVEAT (copied from evaluator.py):
# this codebase actually calls the model "models/gemini-embedding-2", which is NOT the
# same model id as the pricing page's "gemini-embedding-001" — this constant ASSUMES
# they're priced the same. VERIFY before trusting any embedding cost figure.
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
    """In-place accumulate one usage stage dict (prompt/cached/candidates/thoughts/total
    tokens) into another — used to fold repair-turn or extra-iteration token usage into
    a running total across a loop's multiple calls."""
    for k in _EMPTY_STAGE:
        into_stage[k] = into_stage.get(k, 0) + (add_stage.get(k, 0) if add_stage else 0)


def merge_usage(into_usage: dict, add_usage: dict) -> None:
    """In-place accumulate one full usage dict (embedding/cypher/answer) into another."""
    if not add_usage:
        return
    into_usage["embedding"]["prompt_tokens"] += add_usage.get("embedding", {}).get("prompt_tokens", 0)
    merge_usage_stage(into_usage["cypher"], add_usage.get("cypher", _EMPTY_STAGE))
    merge_usage_stage(into_usage["answer"], add_usage.get("answer", _EMPTY_STAGE))


def usage_to_tokens(usage: dict) -> tuple[int, int, int, int]:
    """Breaks an accumulated usage dict into (full_price_tokens, cached_tokens,
    output_tokens, embedding_tokens) — same full-price/cached/output split rule as
    evaluator.py's compute_cost_fields, just packaged as 4 numbers instead of a dict of
    8, matching the simpler column set asked for here."""
    emb = usage.get("embedding", {}).get("prompt_tokens", 0)
    cy = usage.get("cypher", _EMPTY_STAGE)
    an = usage.get("answer", _EMPTY_STAGE)

    full = max(cy["prompt_tokens"] - cy["cached_tokens"], 0) + max(an["prompt_tokens"] - an["cached_tokens"], 0)
    cached = cy["cached_tokens"] + an["cached_tokens"]
    output = cy["candidates_tokens"] + cy["thoughts_tokens"] + an["candidates_tokens"] + an["thoughts_tokens"]
    return full, cached, output, emb


# ---------------------------------------------------------------------------
# Per-query result record + xlsx writer
# ---------------------------------------------------------------------------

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
    # Extra bookkeeping columns beyond the literal spec list — needed to compute the
    # required --runs mean/std and "% hit iteration cap" stats; kept at the end so the
    # requested columns stay first and in order.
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


# ---------------------------------------------------------------------------
# Summary builders — mean/std across --runs, plus per-category breakdown.
# ---------------------------------------------------------------------------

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

    # Specificity = TN / (TN + all FP). "All FP" means every false positive counted
    # anywhere in this slice, not just the must_reject subset — a positive-category
    # query graded fully wrong (FP=1, no TN involved) still lowers this number, per the
    # task's explicit formula.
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
    """One row per group_cols with {metric}_mean / {metric}_std computed across the
    'run' column. std is NaN for a single run (pandas' default ddof=1) — that correctly
    signals 'not enough runs to estimate variance' instead of a misleading 0.0. Kept as
    a small local utility (not imported from evaluator.py) so these harnesses stay
    self-contained per the task's requirement."""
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
    """Every metric is mean +/- std across --runs full passes — the system is
    nondeterministic even at temperature 0, so a single run isn't trustworthy alone."""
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
    # "+/-" not "+/-±": Windows console codepages other than UTF-8 raise
    # UnicodeEncodeError on '±' — ASCII keeps this printable everywhere (same reasoning
    # as evaluator.py's print_summary).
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
    return f"Results/{agent_name}_{loop_tag}_{timestamp}.xlsx"


# ---------------------------------------------------------------------------
# Common CLI
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Vector-side k-growth loop engine — shared by vector_test.py (grows k around a single
# vector_agent_node answer) and hybrid_test.py (grows k around raw retrieved-chunk text,
# since HybridAgent never produces a standalone vector-only answer — see hybrid_test.py
# for why).
# ---------------------------------------------------------------------------

# UNVALIDATED: FAISS's default index (as built by langchain's FAISS.from_documents,
# which this project's ingestion uses) returns L2 distance in similarity_search_with_
# score — LOWER is more similar. A chunk is treated as "relevant enough to trust for
# growth" when its distance is <= this threshold. Needs empirical tuning against this
# embedding model/dataset before the guard's yes/no cutoff should be trusted.
RELEVANCE_SCORE_THRESHOLD = 1.0

# Heuristic asset-tag matcher tuned to this dataset's tag format (e.g. FCU-4-01,
# ACU-3-21, CEN88-CAM-1A-01, MDB-1): 2+ letters followed by one or more hyphen-joined
# alphanumeric segments. Used ONLY as a completeness proxy to decide whether growing k
# is still finding new items — never for grading (grading stays entirely in
# eval_common.check_answer via expected_claims substring matching).
_ITEM_PATTERN = re.compile(r"\b[A-Za-z]{2,}(?:-[A-Za-z0-9]+){1,}\b")


def extract_items(text: str) -> set:
    return {m.upper() for m in _ITEM_PATTERN.findall(text or "")}


def relevant_chunk_texts(scored_docs) -> list:
    return [doc.page_content for doc, score in scored_docs if score <= RELEVANCE_SCORE_THRESHOLD]


def guarded_item_count(answer_text: str, scored_docs) -> tuple[int, set]:
    """Only counts an item as real growth if it appears in a chunk whose similarity
    score clears RELEVANCE_SCORE_THRESHOLD — guards against the item count going up
    merely because irrelevant chunks were pulled in at a larger k."""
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
    """Same trick VectorAgent/HybridAgent use internally (embed_query() returns no
    usage metadata at all) — counts via Gemini's own tokenizer against the same
    embedding model so the number matches what's actually billed."""
    if not text:
        return 0
    try:
        return _genai_client().models.count_tokens(model=model_name, contents=text).total_tokens or 0
    except Exception:
        return 0


def get_scored_docs(get_vectorstore_fn, vector_path: str, query: str, k: int):
    """The one piece replicated outside the agents: neither vector_agent_node() nor
    hybrid_agent_node() ever return per-chunk similarity scores (they only return the
    final answer text / concatenated context), so there is no way to build the
    relevance guard from an agent's return value alone. This calls the agent's own
    cached FAISS vectorstore loader (passed in as `get_vectorstore_fn`, e.g.
    model.VectorAgent._get_vectorstore or model.HybridAgent._get_vectorstore) directly
    and asks FAISS for scores itself — same index, same embeddings, just also returning
    the score langchain's retriever wrapper normally discards. Note this issues its own
    embed_query() call, separate from whatever the agent's own retrieval does, so its
    embedding-token cost is counted honestly, not assumed free."""
    vdb = get_vectorstore_fn(vector_path)
    return vdb.similarity_search_with_score(query, k=k)


def run_kgrowth_loop(get_answer_and_docs, top_k=10, step=10, k_max=50, cap=5):
    """Generic k-growth loop core, shared by vector_test.py and hybrid_test.py.

    get_answer_and_docs(k) -> (answer_text, scored_docs, usage_dict, latency_s)
      `answer_text` is whatever text growth should be measured on — an LLM-generated
      answer for vector_test.py, or raw retrieved-chunk text for hybrid_test.py (see
      hybrid_test.py's module docstring for why).

    Returns: (final_answer_text, aggregated_usage, total_latency_s, trace, iterations,
              stop_reason, escalated, hit_cap)
    stop_reason is one of "stable" / "k_max" / "cap".
    """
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


# ---------------------------------------------------------------------------
# Graph-side Cypher self-repair loop engine — shared by graph_test.py and
# hybrid_test.py. Only ever invoked AFTER the first (cached, unmodified-prompt) Cypher
# generation has already failed at execution time.
# ---------------------------------------------------------------------------

def build_repair_prompt(workspace_id: str, query: str, failed_cypher: str, error_message: str) -> str:
    """New prompt, used ONLY on a repair turn — never touches the first-generation
    prompt in GraphAgent/HybridAgent, so the baseline (--loop off) stays comparable."""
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
    """Generic Cypher self-repair engine.

    exec_fn(cypher) -> rows                      (raises on a Neo4j error)
    repair_gen_fn(failed_cypher, error_message) -> (new_cypher, usage_stage_dict)

    Returns a dict: cypher, rows, exec_error, attempts, repair_trace, outcome,
    cypher_usage (accumulated stage dict: first-gen + any repair turns).
    outcome is one of "success" (worked first try), "repaired" (worked after >=1
    repair), "cap_reached" (still failing after max_repairs), "repair_gen_failed".
    """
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
