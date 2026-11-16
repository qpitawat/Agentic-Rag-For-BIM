import os
import re
import sys
import time
import difflib
import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from dotenv import load_dotenv

load_dotenv()

_src_dir = str(Path(__file__).parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from model.VectorAgent import vector_agent_node
from model.HybridAgent import hybrid_agent_node
from eval_common import check_answer, fully_correct_mask
from evaluator import (
    compute_cost_fields, load_ground_truth, GROUND_TRUTH_FILE, summarize_group, _aggregate_mean_std,
    PRICE_INPUT_PER_TOKEN, PRICE_OUTPUT_PER_TOKEN,
)
from router.keyword_router import route as keyword_route
from router import llm_router

WORKSPACE_ID = "chamchuri_01"
VECTOR_PATH = "Data/Chamchuri/vector_store"
TOP_K = 50  # both agents run at k=50 so the comparison isn't confounded by retrieval depth

AGENT_NODES = {"vector": vector_agent_node, "hybrid": hybrid_agent_node}
# fixed_agent=None means "decide per query" via router (see _decide_route).
STRATEGIES = {
    "always-vector": {"fixed_agent": "vector", "router": None},
    "always-hybrid": {"fixed_agent": "hybrid", "router": None},
    "keyword-routed": {"fixed_agent": None, "router": "keyword"},
    "llm-routed": {"fixed_agent": None, "router": "llm"},
}

# Fabricated entities that appear verbatim in the GraphAgent/HybridAgent few-shot
# Cypher-generation examples (illustrative demos, not real building data). Generic
# real-world values (e.g. "TRANE", a brand that legitimately recurs throughout the
# dataset) are intentionally excluded — only example-specific fabricated identifiers
# are checked.
FEW_SHOT_ENTITIES = ["FCU-6-22", "Drainage Sump Pump 4", "G9F212B", "Hot Water Circulation Pump"]

# Minimum longest-common-substring length (chars) between an llm_router few-shot
# example question and a real ground-truth question before it's flagged as a
# near-paraphrase leak rather than an unavoidable generic phrase ("installed in",
# "on the same", ...). Tuned against this dataset: the original (leaked) few-shot draft
# scored 20-85 here; the rewritten fictional-vocabulary version tops out at 15.
LEAKAGE_OVERLAP_THRESHOLD = 20


# Ground truth only tags Multi-hop questions as sub_category="relationship_tracing",
# but 3 of the 20 Relational-category questions are equally genuine two-entity joins
# (they ask whether/how two SPECIFIC NAMED entities are connected — "paired with",
# "pair with", "share ... with" — not a single-entity filter list). Identified by
# reading all 20 Relational questions independently of any router's output (the other
# 17 are plain single-condition filters: "which X are on floor N", "brand of X on floor
# N", etc.) — both routers already escalating exactly these 3 is evidence the criterion
# is right, not the reason it was chosen.
RELATIONAL_JOIN_IDS = {"R-011", "R-015", "R-019"}


def _should_escalate(tc: dict) -> bool:
    return tc.get("sub_category") == "relationship_tracing" or tc.get("query_id") in RELATIONAL_JOIN_IDS


def _empty_usage() -> dict:
    stage = {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}
    return {"embedding": {"prompt_tokens": 0}, "cypher": dict(stage), "answer": dict(stage)}


def _price_usage_stage(stage: dict) -> float:
    """Prices a single usage-stage dict (e.g. llm_router's classification call) the
    same way evaluator.compute_cost_fields prices any other Gemini call stage. No
    caching applies to this one-shot, uncached classification prompt."""
    full_price = max(stage.get("prompt_tokens", 0) - stage.get("cached_tokens", 0), 0)
    output = stage.get("candidates_tokens", 0) + stage.get("thoughts_tokens", 0)
    return full_price * PRICE_INPUT_PER_TOKEN + output * PRICE_OUTPUT_PER_TOKEN


def check_few_shot_leakage(cases: list) -> None:
    """Two checks: (1) exact-substring leakage of the GraphAgent/HybridAgent Cypher
    few-shot's fabricated entities into eval questions, (2) near-paraphrase leakage of
    llm_router's classification few-shot questions into eval questions — a plain
    substring check would miss "same wording, different entity ID" copies, which is
    exactly the mistake the first draft of llm_router's prompt made."""
    print("\n--- Few-shot entity leakage check (GraphAgent/HybridAgent Cypher examples) ---")
    any_overlap = False
    for entity in FEW_SHOT_ENTITIES:
        hits = [tc["query_id"] for tc in cases if entity.lower() in tc.get("question", "").lower()]
        if hits:
            any_overlap = True
            print(f"  OVERLAP: '{entity}' appears verbatim in questions: {hits}")
    if not any_overlap:
        print(f"  No overlap found for {len(FEW_SHOT_ENTITIES)} few-shot entities across {len(cases)} questions.")
    print("--- end entity leakage check ---\n")

    print("--- Few-shot paraphrase leakage check (llm_router classification examples) ---")
    fewshot_qs = re.findall(r'Q: "([^"]+)"', llm_router._PROMPT_TEMPLATE)
    fewshot_qs = [q for q in fewshot_qs if "{question}" not in q]
    any_paraphrase = False
    for fq in fewshot_qs:
        best_len, best_gt = 0, None
        for tc in cases:
            gq = tc["question"]
            sm = difflib.SequenceMatcher(None, fq.lower(), gq.lower())
            block = sm.find_longest_match(0, len(fq), 0, len(gq))
            if block.size > best_len:
                best_len, best_gt = block.size, (tc["query_id"], gq, fq[block.a:block.a + block.size])
        if best_len >= LEAKAGE_OVERLAP_THRESHOLD:
            any_paraphrase = True
            qid, gq, common = best_gt
            print(f"  OVERLAP ({best_len} chars): few-shot \"{fq}\" ~ {qid} \"{gq}\" (common: \"{common}\")")
    if not any_paraphrase:
        print(f"  No overlap >= {LEAKAGE_OVERLAP_THRESHOLD} chars found for {len(fewshot_qs)} "
              f"llm_router few-shot questions across {len(cases)} ground-truth questions.")
    print("--- end paraphrase leakage check ---\n")


def compute_keyword_decisions(cases: list) -> dict:
    """Free — pure text function, no API calls."""
    return {tc["query_id"]: keyword_route(tc["question"]) for tc in cases}


def compute_llm_decisions(cases: list) -> dict:
    """One small classification call per question — the only cost this incurs (no
    vector/hybrid agent calls, no FAISS, no Neo4j)."""
    decisions = {}
    for idx, tc in enumerate(cases, start=1):
        label, _ = llm_router.classify(tc["question"])
        print(f"  [llm-classify][{idx}/{len(cases)}] {tc['query_id']} -> {label}")
        decisions[tc["query_id"]] = label
    return decisions


def print_route_validation(cases: list) -> None:
    """Cheap validation subset (should-escalate ids + 5 factual ids): shows
    keyword_router (free) and llm_router (small calls) decisions side by side, without
    touching any vector/hybrid agent."""
    print("\n--- Router validation (keyword vs LLM) ---")
    rel_cases = [tc for tc in cases if _should_escalate(tc)]
    factual_ids = ["F-001", "F-002", "F-003", "F-005", "F-006"]
    factual_cases = [tc for tc in cases if tc["query_id"] in factual_ids]

    print(f"Should-escalate questions ({len(rel_cases)}: relationship_tracing + "
          f"{sorted(RELATIONAL_JOIN_IDS)}, expect -> hybrid):")
    for tc in rel_cases:
        kw = keyword_route(tc["question"])
        llm_label, _ = llm_router.classify(tc["question"])
        kw_flag = "" if kw == "hybrid" else " <-- MISS"
        llm_flag = "" if llm_label == "hybrid" else " <-- MISS"
        print(f"  {tc['query_id']}: keyword={kw}{kw_flag:9s} llm={llm_label}{llm_flag:9s} | {tc['question'][:60]}")

    print(f"\n{len(factual_cases)} clearly-factual questions (expect -> vector):")
    for tc in factual_cases:
        kw = keyword_route(tc["question"])
        llm_label, _ = llm_router.classify(tc["question"])
        kw_flag = "" if kw == "vector" else " <-- MISS"
        llm_flag = "" if llm_label == "vector" else " <-- MISS"
        print(f"  {tc['query_id']}: keyword={kw}{kw_flag:9s} llm={llm_label}{llm_flag:9s} | {tc['question'][:60]}")
    print("--- end router validation ---\n")


def build_routing_analysis(cases: list, decisions: dict, label: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """decisions: {query_id: 'vector'|'hybrid'}, already computed by the caller (so
    this never triggers its own API calls). Confusion matrix treats
    relationship_tracing as the 'should escalate' class (see _should_escalate)."""
    escalated_correctly, escalated_unnecessarily, missed_escalation, kept_correctly = [], [], [], []
    for tc in cases:
        decision = decisions[tc["query_id"]]
        should = _should_escalate(tc)
        qid = tc["query_id"]
        if should and decision == "hybrid":
            escalated_correctly.append(qid)
        elif not should and decision == "hybrid":
            escalated_unnecessarily.append(qid)
        elif should and decision == "vector":
            missed_escalation.append(qid)
        else:
            kept_correctly.append(qid)

    n_vector = sum(1 for d in decisions.values() if d == "vector")
    n_hybrid = sum(1 for d in decisions.values() if d == "hybrid")

    confusion_df = pd.DataFrame([{
        "Router": label, "Total Queries": len(cases), "Routed to Vector": n_vector, "Routed to Hybrid": n_hybrid,
        "Escalated Correctly": len(escalated_correctly),
        "Escalated Unnecessarily": len(escalated_unnecessarily),
        "Missed Escalation": len(missed_escalation),
        "Kept Correctly (vector, no escalation needed)": len(kept_correctly),
        "Escalated Correctly IDs": ", ".join(escalated_correctly),
        "Escalated Unnecessarily IDs": ", ".join(escalated_unnecessarily),
        "Missed Escalation IDs": ", ".join(missed_escalation),
    }])

    escalated_ids = sorted(escalated_correctly + escalated_unnecessarily)
    detail_rows = []
    for qid in escalated_ids:
        tc = next(t for t in cases if t["query_id"] == qid)
        detail_rows.append({
            "Router": label, "Query ID": qid, "Sub Category": tc.get("sub_category", ""),
            "Question": tc["question"],
            "Necessary": _should_escalate(tc),
        })
    detail_df = pd.DataFrame(detail_rows)

    print(f"\n--- Routing confusion matrix: {label} (vs ground-truth sub_category) ---")
    print(f"  Routed to vector: {n_vector}  |  Routed to hybrid: {n_hybrid}")
    print(f"  Escalated correctly:     {len(escalated_correctly)}  {escalated_correctly}")
    print(f"  Escalated unnecessarily: {len(escalated_unnecessarily)}  {escalated_unnecessarily}")
    print(f"  Missed escalation:       {len(missed_escalation)}  {missed_escalation}")
    print(f"  Kept correctly:          {len(kept_correctly)}")
    print("--- end routing confusion matrix ---\n")

    return confusion_df, detail_df


def _decide_route(strategy: str, question: str) -> tuple[str, dict]:
    """Returns (agent_name, route_usage_stage). route_usage_stage is the zero-cost
    empty stage for always-vector/always-hybrid/keyword-routed (no classification
    call), or the real token usage for llm-routed's classification call."""
    spec = STRATEGIES[strategy]
    if spec["fixed_agent"]:
        return spec["fixed_agent"], llm_router._empty_usage_stage()
    if spec["router"] == "keyword":
        return keyword_route(question), llm_router._empty_usage_stage()
    if spec["router"] == "llm":
        return llm_router.classify(question)
    raise ValueError(f"Unknown strategy: {strategy}")


def run_single(agent_name: str, tc: dict, strategy: str, run_idx: int, route_usage: dict) -> dict:
    node_fn = AGENT_NODES[agent_name]
    query_id = tc.get("query_id", "?")
    category = tc.get("category", "")
    sub_category = tc.get("sub_category", "")
    query = tc.get("question", "")
    must_reject = tc.get("must_reject", False)
    expected_claims = tc.get("expected_claims", [])
    # Same "how many claims must this answer satisfy" convention as evaluator.py's
    # run_agent_pass, kept here only for display parity in the Results sheet.
    expected_total = 1 if must_reject else (len(expected_claims) if expected_claims else 1)

    state = {"query": query, "workspace_id": WORKSPACE_ID, "vector_path": VECTOR_PATH, "top_k": TOP_K, "log": []}

    start = time.monotonic()
    try:
        result = node_fn(state)
    except Exception as e:
        result = {"final_answer": f"Error: {e}", "log": [str(e)]}
    latency = time.monotonic() - start

    final_answer = result.get("final_answer", "")
    usage = result.get("usage") or _empty_usage()
    timing = result.get("timing") or {}
    tp, tn, fp, fn = check_answer(must_reject, expected_claims, final_answer)
    cost_fields = compute_cost_fields(usage)

    routing_tokens = route_usage.get("total_tokens", 0)
    routing_cost = _price_usage_stage(route_usage)
    cost_fields["Cost (USD)"] += routing_cost

    return {
        "Strategy": strategy, "Run": run_idx,
        "Query ID": query_id, "Category": category, "Sub Category": sub_category,
        "Query": query, "Must Reject": must_reject, "Route Taken": agent_name,
        "Expected Claims": ", ".join(str(c) for c in expected_claims),
        "Agent Answer": final_answer,
        "TP": tp, "TN": tn, "FP": fp, "FN": fn, "Confusion Total": expected_total,
        "Fully Correct": (fn == 0 and fp == 0),
        "Retrieval Latency (s)": round(timing.get("retrieval_s", 0.0), 3),
        "Graph Latency (s)": round(timing.get("graph_s", 0.0), 3),
        "Synthesis Latency (s)": round(timing.get("synthesis_s", 0.0), 3),
        "Total Latency (s)": round(latency, 3),
        **cost_fields,
        "Routing Tokens": routing_tokens,
        "Routing Cost (USD)": routing_cost,
        "Total Tokens": result.get("total_tokens", 0) + routing_tokens,
        "Cypher Query": result.get("cypher_query", ""),
        "Vector Result": result.get("vector_result", ""),
        "Graph Result": result.get("graph_result", ""),
        "Logs": "\n".join(result.get("log", [])),
    }


def run_strategy(strategy: str, cases: list, run_idx: int) -> list:
    rows = []
    for idx, tc in enumerate(cases, start=1):
        agent_name, route_usage = _decide_route(strategy, tc["question"])
        print(f"[{strategy}][run {run_idx}][{idx}/{len(cases)}] {tc.get('query_id')} -> {agent_name} | {tc['question'][:45]}...")
        rows.append(run_single(agent_name, tc, strategy, run_idx, route_usage))
    return rows


def build_runs_summary(results_df: pd.DataFrame) -> pd.DataFrame:
    """One row per (Strategy, Run) — the raw per-run numbers BEFORE averaging across
    --runs, saved as its own sheet (mirrors evaluator.py's 'Summary Per Run') so a
    suspicious mean can be traced back to which individual run drove it."""
    per_run_rows = []
    for (strategy, run), g in results_df.groupby(["Strategy", "Run"]):
        row = summarize_group(g)
        row["Strategy"] = strategy
        row["Run"] = run
        # p95 latency per run, over that run's queries — mean/std of THIS across runs
        # (via _aggregate_mean_std below) rather than one p95 pooled over every run,
        # so it stays consistent with every other metric being reported as
        # mean +/- std over --runs full passes.
        row["P95 Latency (s)"] = float(np.percentile(g["Total Latency (s)"], 95))
        per_run_rows.append(row)
    return pd.DataFrame(per_run_rows)


def build_summary(runs_summary_df: pd.DataFrame) -> pd.DataFrame:
    return _aggregate_mean_std(runs_summary_df, ["Strategy"])


def build_category_breakdown(results_df: pd.DataFrame) -> pd.DataFrame:
    """Strategy x Category x Sub Category, mean +/- std across runs — mirrors
    evaluator.py's Category Breakdown sheet, so e.g. 'llm-routed' vs 'always-hybrid' on
    just the relationship_tracing rows can be compared directly."""
    per_run_rows = []
    for (strategy, category, sub_category, run), g in results_df.groupby(
        ["Strategy", "Category", "Sub Category", "Run"]
    ):
        row = summarize_group(g)
        row.update({"Strategy": strategy, "Category": category, "Sub Category": sub_category, "Run": run})
        per_run_rows.append(row)
    per_run_df = pd.DataFrame(per_run_rows)
    return _aggregate_mean_std(per_run_df, ["Strategy", "Category", "Sub Category"])


def build_strategy_comparison(results_df: pd.DataFrame, strategies: list) -> pd.DataFrame:
    """One row per query_id, per-strategy columns (fully-correct rate across runs, mean
    TP/FN/FP, tokens/cost/latency, and which agent it was actually routed to) — mirrors
    evaluator.py's Agent Comparison sheet. This is the sheet that answers 'which exact
    queries does a router handle differently from always-hybrid?'."""
    per_query_rows = []
    for (strategy, qid), g in results_df.groupby(["Strategy", "Query ID"]):
        per_query_rows.append({
            "Strategy": strategy, "Query ID": qid,
            "Category": g["Category"].iloc[0], "Sub Category": g["Sub Category"].iloc[0],
            "Query": g["Query"].iloc[0], "Must Reject": bool(g["Must Reject"].iloc[0]),
            "RouteTaken": g["Route Taken"].iloc[0],
            "FullyCorrectRate": fully_correct_mask(g).mean(),
            "TP": g["TP"].mean(), "FN": g["FN"].mean(), "FP": g["FP"].mean(),
            "Tokens": g["Total Tokens"].mean(), "Cost": g["Cost (USD)"].mean(),
            "Latency_s": g["Total Latency (s)"].mean(),
        })
    pq_df = pd.DataFrame(per_query_rows)
    if pq_df.empty:
        return pq_df

    base = pq_df[["Query ID", "Category", "Sub Category", "Query", "Must Reject"]].drop_duplicates("Query ID")
    comparison_df = base.set_index("Query ID")

    metric_cols = ["RouteTaken", "FullyCorrectRate", "TP", "FN", "FP", "Tokens", "Cost", "Latency_s"]
    for strategy in strategies:
        sub = pq_df[pq_df["Strategy"] == strategy].set_index("Query ID")
        for m in metric_cols:
            comparison_df[f"{strategy}_{m}"] = sub[m]

    return comparison_df.reset_index()


def print_summary_table(summary_df: pd.DataFrame) -> None:
    print("\n" + "=" * 78)
    print("SUMMARY (mean +/- std across runs)")
    print("=" * 78)
    for _, row in summary_df.iterrows():
        std_note = "" if row["Runs"] > 1 else "  (single run - no std)"
        print(f"\n{row['Strategy']}  ({int(row['Runs'])} run(s)){std_note}")
        print(f"  Precision: {row['Precision_mean']:.3f} +/- {row['Precision_std']:.3f}  "
              f"Recall: {row['Recall_mean']:.3f} +/- {row['Recall_std']:.3f}  "
              f"F1: {row['F1_mean']:.3f} +/- {row['F1_std']:.3f}  "
              f"Accuracy: {row['Accuracy_mean']:.3f} +/- {row['Accuracy_std']:.3f}")
        print(f"  Specificity (TN/(TN+all FP)): {row['Specificity (all FP)_mean']:.3f} +/- "
              f"{row['Specificity (all FP)_std']:.3f}")
        print(f"  Fully correct: {row['Fully Correct Queries_mean']:.1f} +/- {row['Fully Correct Queries_std']:.1f} "
              f"/ {row['Queries_mean']:.0f}")
        print(f"  Cost/query: ${row['Avg Cost/Query (USD)_mean']:.6f} +/- ${row['Avg Cost/Query (USD)_std']:.6f}  "
              f"Cost/correct: ${row['Cost per Correct Answer (USD)_mean']:.6f}  "
              f"Total cost: ${row['Total Cost (USD)_mean']:.6f}")
        print(f"  Latency mean: {row['Avg Total Latency (s)_mean']:.2f}s +/- {row['Avg Total Latency (s)_std']:.2f}s  "
              f"Latency p95: {row['P95 Latency (s)_mean']:.2f}s +/- {row['P95 Latency (s)_std']:.2f}s")
    print("=" * 78)


def print_verdict(summary_df: pd.DataFrame) -> None:
    by_strategy = {row["Strategy"]: row for _, row in summary_df.iterrows()}
    if "always-hybrid" not in by_strategy:
        print("\n(Skipping verdict: need 'always-hybrid' in this run to compare against.)")
        return
    hybrid = by_strategy["always-hybrid"]
    hybrid_f1, hybrid_cost = hybrid["F1_mean"], hybrid["Avg Cost/Query (USD)_mean"]

    for routed_name in ("keyword-routed", "llm-routed"):
        if routed_name not in by_strategy:
            continue
        routed = by_strategy[routed_name]
        routed_f1, routed_cost = routed["F1_mean"], routed["Avg Cost/Query (USD)_mean"]
        saving_pct = ((hybrid_cost - routed_cost) / hybrid_cost * 100) if hybrid_cost else 0.0
        delta_f1 = hybrid_f1 - routed_f1
        print(
            f"\nVERDICT ({routed_name}): reaches F1 {routed_f1:.3f} (hybrid = {hybrid_f1:.3f}) at cost "
            f"${routed_cost:.4f}/query (hybrid = ${hybrid_cost:.4f}), saving {saving_pct:.1f}% "
            f"while staying within {delta_f1:+.3f} of hybrid's F1."
        )


def run_routing_only(cases: list, args) -> None:
    """Cheap validation path: no vector/hybrid agent calls, no FAISS, no Neo4j — only
    keyword_router (free) and llm_router.classify() (small classification calls, one
    per question) are exercised. Use this to sanity-check both routers' decisions
    against ground truth before committing to the expensive full pipeline."""
    check_few_shot_leakage(cases)
    print_route_validation(cases)

    print(f"Classifying all {len(cases)} questions with keyword_router (free)...")
    keyword_decisions = compute_keyword_decisions(cases)
    print(f"Classifying all {len(cases)} questions with llm_router ({len(cases)} small calls)...")
    llm_decisions = compute_llm_decisions(cases)

    kw_confusion_df, kw_detail_df = build_routing_analysis(cases, keyword_decisions, "keyword")
    llm_confusion_df, llm_detail_df = build_routing_analysis(cases, llm_decisions, "llm")

    agree = sum(1 for tc in cases if keyword_decisions[tc["query_id"]] == llm_decisions[tc["query_id"]])
    print(f"Keyword vs LLM agreement: {agree}/{len(cases)} questions routed the same way.")

    os.makedirs("Results", exist_ok=True)
    if args.output:
        xlsx_path = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        xlsx_path = f"Results/router_routing_only_{timestamp}.xlsx"

    combined_confusion = pd.concat([kw_confusion_df, llm_confusion_df], ignore_index=True)
    combined_detail = pd.concat([kw_detail_df, llm_detail_df], ignore_index=True)
    decisions_df = pd.DataFrame([
        {"Query ID": tc["query_id"], "Sub Category": tc.get("sub_category", ""), "Question": tc["question"],
         "Keyword Decision": keyword_decisions[tc["query_id"]], "LLM Decision": llm_decisions[tc["query_id"]],
         "Agree": keyword_decisions[tc["query_id"]] == llm_decisions[tc["query_id"]]}
        for tc in cases
    ])

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        combined_confusion.to_excel(writer, sheet_name="Routing Analysis", index=False, startrow=0)
        if not combined_detail.empty:
            combined_detail.to_excel(writer, sheet_name="Routing Analysis", index=False, startrow=len(combined_confusion) + 3)
        decisions_df.to_excel(writer, sheet_name="Per-Question Decisions", index=False)

    print(f"\nRouting-only results saved to: {xlsx_path}  (sheets: Routing Analysis, Per-Question Decisions)")
    print("No vector/hybrid agent calls were made. Run without --routing-only for the full cost/F1 evaluation.")


def run_stability_check(cases: list, repeats: int, args) -> None:
    """Reproducibility check for llm_router: temperature=0.0 does not guarantee an
    identical response on every call (see evaluator.py's note on Cypher-gen varying
    ~90% between identical runs even at temp 0) — repeats classify() `repeats` times
    per question and reports how often the label flips. keyword_router is a pure
    deterministic function (same input -> same output, always), so it needs no repeat
    and isn't included. Still no vector/hybrid agent calls: only classification cost."""
    print(f"\n--- LLM router stability check: {repeats}x classify() per question, {len(cases)} questions "
          f"= {repeats * len(cases)} calls ---")
    rows = []
    n_flips = 0
    for idx, tc in enumerate(cases, start=1):
        labels = []
        for _ in range(repeats):
            label, _usage = llm_router.classify(tc["question"])
            labels.append(label)
        stable = len(set(labels)) == 1
        n_flips += 0 if stable else 1
        majority = max(set(labels), key=labels.count)
        print(f"  [{idx}/{len(cases)}] {tc['query_id']}: {labels} {'' if stable else '<-- FLIP'}")
        rows.append({
            "Query ID": tc["query_id"], "Sub Category": tc.get("sub_category", ""), "Question": tc["question"],
            "Labels": ", ".join(labels), "Stable": stable, "Majority Label": majority,
        })

    df = pd.DataFrame(rows)
    n_stable = int(df["Stable"].sum())
    stability_pct = n_stable / len(df) * 100 if len(df) else 0.0
    print(f"\nStability: {n_stable}/{len(df)} questions gave the SAME label across all {repeats} calls "
          f"({stability_pct:.1f}%).")
    if n_flips:
        print("Questions where the label flipped across repeats:")
        for _, row in df[~df["Stable"]].iterrows():
            print(f"  {row['Query ID']}: [{row['Labels']}] | {row['Question'][:60]}")

    os.makedirs("Results", exist_ok=True)
    if args.output:
        xlsx_path = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        xlsx_path = f"Results/router_stability_{timestamp}.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Stability", index=False)
    print(f"\nStability results saved to: {xlsx_path}  (sheet: Stability)")


def main():
    global WORKSPACE_ID, VECTOR_PATH  # --workspace-id / --vector-path override these; defaults unchanged
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=3, help="Repeat each strategy N times; report mean +/- std (default: 3)")
    parser.add_argument("--n", type=int, default=None, help="Number of ground-truth questions to use (default: all 100)")
    parser.add_argument("--strategy", choices=["all", "vector", "hybrid", "keyword", "llm"], default="all",
                         help="Run all four strategies (default) or just one")
    parser.add_argument("--routing-only", action="store_true",
                         help="Only test routing decisions (keyword + LLM) against ground truth, "
                              "no vector/hybrid agent calls, no FAISS/Neo4j. Cheap sanity check.")
    parser.add_argument("--stability-check", action="store_true",
                         help="Only test llm_router reproducibility: classify() each question "
                              "--stability-runs times and report label flips. No agent calls.")
    parser.add_argument("--stability-runs", type=int, default=3,
                         help="Repeats per question for --stability-check (default: 3)")
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_FILE)
    parser.add_argument("--output", help="Path to save the .xlsx report (default: Results/router_eval_<timestamp>.xlsx)")
    parser.add_argument("--workspace-id", default=WORKSPACE_ID, help=f"Neo4j workspace (default: {WORKSPACE_ID})")
    parser.add_argument("--vector-path", default=VECTOR_PATH, help=f"FAISS store (default: {VECTOR_PATH})")
    args = parser.parse_args()
    WORKSPACE_ID, VECTOR_PATH = args.workspace_id, args.vector_path

    cases = load_ground_truth(args.ground_truth, args.n)
    if not cases:
        print("No test cases found. Exiting.")
        sys.exit(1)

    if args.stability_check:
        run_stability_check(cases, args.stability_runs, args)
        return

    if args.routing_only:
        run_routing_only(cases, args)
        return

    check_few_shot_leakage(cases)
    print_route_validation(cases)

    strategy_map = {"vector": "always-vector", "hybrid": "always-hybrid", "keyword": "keyword-routed", "llm": "llm-routed"}
    strategies = list(STRATEGIES.keys()) if args.strategy == "all" else [strategy_map[args.strategy]]

    all_rows = []
    for run_idx in range(1, args.runs + 1):
        for strategy in strategies:
            all_rows.extend(run_strategy(strategy, cases, run_idx))

    results_df = pd.DataFrame(all_rows)
    runs_summary_df = build_runs_summary(results_df)
    summary_df = build_summary(runs_summary_df)
    category_df = build_category_breakdown(results_df)
    comparison_df = build_strategy_comparison(results_df, strategies)

    routing_confusion_dfs, routing_detail_dfs = [], []
    keyword_decisions = compute_keyword_decisions(cases)
    kw_confusion_df, kw_detail_df = build_routing_analysis(cases, keyword_decisions, "keyword")
    routing_confusion_dfs.append(kw_confusion_df)
    routing_detail_dfs.append(kw_detail_df)
    if "llm-routed" in strategies:
        run1 = results_df[(results_df["Strategy"] == "llm-routed") & (results_df["Run"] == 1)]
        llm_decisions = dict(zip(run1["Query ID"], run1["Route Taken"]))
        llm_confusion_df, llm_detail_df = build_routing_analysis(cases, llm_decisions, "llm")
        routing_confusion_dfs.append(llm_confusion_df)
        routing_detail_dfs.append(llm_detail_df)
    confusion_df = pd.concat(routing_confusion_dfs, ignore_index=True)
    escalated_detail_df = pd.concat(routing_detail_dfs, ignore_index=True)

    print_summary_table(summary_df)
    print_verdict(summary_df)

    os.makedirs("Results", exist_ok=True)
    if args.output:
        xlsx_path = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        xlsx_path = f"Results/router_eval_{timestamp}.xlsx"

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        results_df.to_excel(writer, sheet_name="Results", index=False)
        runs_summary_df.to_excel(writer, sheet_name="Summary Per Run", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        category_df.to_excel(writer, sheet_name="Category Breakdown", index=False)
        if not comparison_df.empty:
            comparison_df.to_excel(writer, sheet_name="Strategy Comparison", index=False)
        confusion_df.to_excel(writer, sheet_name="Routing Analysis", index=False, startrow=0)
        if not escalated_detail_df.empty:
            escalated_detail_df.to_excel(writer, sheet_name="Routing Analysis", index=False, startrow=len(confusion_df) + 3)

    sheets = "Results, Summary Per Run, Summary, Category Breakdown" + \
             (", Strategy Comparison" if not comparison_df.empty else "") + ", Routing Analysis"
    print(f"\nResults saved to: {xlsx_path}  (sheets: {sheets})")
    print(f"Scored {len(cases)} questions x {args.runs} run(s) x {len(strategies)} strategy/ies "
          f"= {len(results_df)} total query executions.")


if __name__ == "__main__":
    main()
