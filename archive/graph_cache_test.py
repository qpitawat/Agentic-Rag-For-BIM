import os
import sys
import json
import time
import uuid
import argparse
from datetime import datetime

import pandas as pd
import mlflow
from dotenv import load_dotenv

load_dotenv()

from google import genai
from google.genai import types, errors

import model.GraphAgent as ga
from eval_common import check_answer, fully_correct_mask

# Everything this file borrows from GraphAgent lives here, in one place, instead of
# scattered `ga.xxx` calls throughout — these must stay the REAL production prompt/DB
# connection, cache split point, and cache helpers (copying them would just test a
# fork, not what actually ships).
GRAPH_DB = ga.GRAPH_DB
build_cypher_prompt = ga._build_cypher_prompt
build_answer_prompt = ga._build_answer_prompt
get_live_values = ga._get_live_values
split_cached_prompt = ga._split_cached_prompt
create_schema_cache = ga._create_schema_cache
usage_dict = ga._usage_dict

GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"
MODEL_NAME = ga.MODEL_NAME
CACHE_MARKER = ga.CACHE_MARKER
MODES = ["baseline", "cached"]

# Gemini 2.5 Flash pricing, USD per token — VERIFY against https://ai.google.dev/pricing
# before trusting any cost figure derived from these; rates change and vary by tier.
PRICE_INPUT_PER_TOKEN = 0.30 / 1_000_000
PRICE_CACHED_INPUT_PER_TOKEN = 0.03 / 1_000_000  # ~90% discount vs normal input, VERIFY
PRICE_OUTPUT_PER_TOKEN = 2.50 / 1_000_000


def load_ground_truth(filepath: str, n: int = None) -> list:
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            cases = json.load(f)
    except Exception as e:
        print(f"Error loading ground truth file: {e}")
        return []
    return cases if n is None else cases[:n]


def cache_bust(text: str) -> str:
    """Prepend a random, unique-per-call token so this request can never match a
    prior one. Gemini's *implicit* caching kicks in automatically for any repeated
    prefix, with or without an explicit `cached_content` — so without this, a
    "baseline" (no explicit cache) run would still get silently discounted by
    Gemini after the first call, and "baseline vs cached" would really just be
    measuring implicit vs explicit caching, not no-cache vs cache."""
    return f"<!-- {uuid.uuid4().hex} -->\n{text}"


def generate_cypher(client: genai.Client, static_prefix: str, dynamic_suffix: str, cache_name: str | None) -> tuple[str, dict, float]:
    # bust=True only when uncached (baseline mode) — see ga._generate_cypher's docstring.
    start = time.monotonic()
    cypher, usage = ga._generate_cypher(client, static_prefix, dynamic_suffix, cache_name, bust=(cache_name is None))
    elapsed = time.monotonic() - start
    return cypher, usage_dict(usage), elapsed


def generate_answer(client: genai.Client, graph_data: str, query: str) -> tuple[str, dict, float]:
    # Never explicitly cached in this test (same for both modes) — busted here too so an
    # accidental implicit-cache hit on the repeated instructions can't quietly discount
    # one mode's numbers relative to the other's.
    prompt = cache_bust(build_answer_prompt(graph_data, query))
    start = time.monotonic()
    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
        config=types.GenerateContentConfig(temperature=0.0),
    )
    elapsed = time.monotonic() - start
    return (response.text or "").strip(), usage_dict(response.usage_metadata), elapsed


def run_query(client: genai.Client, workspace_id: str, query: str, db_schema: str, cache_name: str | None) -> dict:
    static_prefix, dynamic_suffix = split_cached_prompt(workspace_id, query, db_schema)

    try:
        cypher, cypher_usage, cypher_latency = generate_cypher(client, static_prefix, dynamic_suffix, cache_name)
    except errors.APIError as e:
        return {
            "cypher": "", "graph_data": "", "exec_error": f"Cypher generation failed: {e}",
            "final_answer": "I don't know.", "cypher_usage": usage_dict(None), "cypher_latency": 0.0,
            "exec_latency": 0.0, "answer_usage": usage_dict(None), "answer_latency": 0.0, "row_count": 0,
        }

    exec_start = time.monotonic()
    try:
        rows = GRAPH_DB.query(cypher, params={"workspace_id": workspace_id})
        graph_data = str(rows) if rows else ""
        exec_error = ""
    except Exception as e:
        rows, graph_data, exec_error = None, "", str(e)
    exec_latency = time.monotonic() - exec_start

    if not graph_data:
        final_answer = "I don't know."
        answer_usage, answer_latency = usage_dict(None), 0.0
    else:
        try:
            final_answer, answer_usage, answer_latency = generate_answer(client, graph_data, query)
        except errors.APIError as e:
            final_answer = "I don't know."
            answer_usage, answer_latency = usage_dict(None), 0.0
            exec_error = exec_error or f"Answer generation failed: {e}"

    return {
        "cypher": cypher, "graph_data": graph_data, "exec_error": exec_error, "final_answer": final_answer,
        "cypher_usage": cypher_usage, "cypher_latency": cypher_latency, "exec_latency": exec_latency,
        "answer_usage": answer_usage, "answer_latency": answer_latency,
        "row_count": len(rows) if rows else 0,
    }


def run_evaluation(client, workspace_id, db_schema, cases, modes, cache_name, mlflow_experiment):
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment(mlflow_experiment)

    results = []
    for mode in modes:
        active_cache = cache_name if mode == "cached" else None
        print(f"\n{'=' * 60}\nMODE: {mode.upper()}\n{'=' * 60}")

        for idx, tc in enumerate(cases, start=1):
            query_id = tc.get("query_id", f"Q-{idx}")
            category = tc.get("category", "Unknown")
            sub_category = tc.get("sub_category", "")
            query = tc.get("question", "")
            must_reject = tc.get("must_reject", False)
            expected_claims = tc.get("expected_claims", [])
            expected_total = 1 if must_reject else (len(expected_claims) if expected_claims else 1)

            print(f"[{mode}][{idx}/{len(cases)}] {query_id} | {query[:45]}...")

            with mlflow.start_run(run_name=f"{query_id}_{mode}"):
                total_start = time.monotonic()
                r = run_query(client, workspace_id, query, db_schema, active_cache)
                total_latency = time.monotonic() - total_start

                tp, tn, fp, fn = check_answer(must_reject, expected_claims, r["final_answer"])
                cu, au = r["cypher_usage"], r["answer_usage"]

                if mode == "baseline" and (cu["cached_tokens"] or au["cached_tokens"]):
                    print(f"    WARNING: baseline got {cu['cached_tokens'] + au['cached_tokens']} cached "
                          f"tokens anyway — cache_bust() isn't fully defeating Gemini's implicit cache.")

                # "Full-price" = billed at Gemini's normal input rate. "Cache-discounted" = the
                # cached slice of that same prompt, billed at Google's reduced cached-content
                # rate (not free). Answer-gen isn't cached in this test, so all of its prompt
                # tokens count as full-price.
                cypher_full_price = max(cu["prompt_tokens"] - cu["cached_tokens"], 0)
                cypher_cached = cu["cached_tokens"]
                cypher_output = cu["candidates_tokens"] + cu["thoughts_tokens"]
                pct_cached = round(cypher_cached / cu["prompt_tokens"] * 100, 1) if cu["prompt_tokens"] else 0.0

                answer_full_price = au["prompt_tokens"]
                answer_output = au["candidates_tokens"] + au["thoughts_tokens"]

                total_full_price = cypher_full_price + answer_full_price

                if must_reject:
                    print(f"    -> [Negative] TN: {tn}/{expected_total} | FP: {fp} | "
                          f"full-price tok: {total_full_price} (cypher cached {cypher_cached}, {pct_cached:.0f}%) | {total_latency:.2f}s")
                else:
                    print(f"    -> [Positive] TP: {tp}/{expected_total} | FN: {fn}/{expected_total} | FP: {fp} | "
                          f"full-price tok: {total_full_price} (cypher cached {cypher_cached}, {pct_cached:.0f}%) | {total_latency:.2f}s")

                mlflow.log_params({
                    "mode": mode, "query_id": query_id, "query": query, "category": category,
                    "sub_category": sub_category, "must_reject": must_reject, "expected_claims": str(expected_claims),
                })
                mlflow.log_metrics({
                    "TP": tp, "TN": tn, "FP": fp, "FN": fn,
                    "total_latency_s": total_latency,
                    "cypher_latency_s": r["cypher_latency"],
                    "exec_latency_s": r["exec_latency"],
                    "answer_latency_s": r["answer_latency"],
                    "total_full_price_tokens": total_full_price,
                    "cypher_full_price_tokens": cypher_full_price,
                    "cypher_cached_tokens": cypher_cached,
                    "cypher_pct_from_cache": pct_cached,
                    "cypher_output_tokens": cypher_output,
                    "answer_full_price_tokens": answer_full_price,
                    "answer_output_tokens": answer_output,
                    "row_count": r["row_count"],
                })
                if r["graph_data"]:
                    mlflow.log_text(r["graph_data"], "graph_result.txt")
                if r["cypher"]:
                    mlflow.log_text(r["cypher"], "cypher_query.txt")

                results.append({
                    "Mode": mode, "Query ID": query_id, "Category": category, "Sub Category": sub_category,
                    "Query": query, "Must Reject": must_reject,
                    "Expected Claims": ", ".join(str(c) for c in expected_claims),
                    "Agent Answer": r["final_answer"],
                    "TP": tp, "TN": tn, "FP": fp, "FN": fn, "Confusion Total": expected_total,
                    "Total Full-Price Tokens (Cypher+Answer)": total_full_price,
                    "Cypher Cache-Discounted Tokens": cypher_cached,
                    "% Cypher Context From Cache": pct_cached,
                    "Cypher Full-Price Tokens": cypher_full_price,
                    "Cypher Output Tokens": cypher_output,
                    "Answer Full-Price Tokens": answer_full_price,
                    "Answer Output Tokens": answer_output,
                    "Total Latency (s)": round(total_latency, 3),
                    "Cypher Latency (s)": round(r["cypher_latency"], 3),
                    "Exec Latency (s)": round(r["exec_latency"], 3),
                    "Answer Latency (s)": round(r["answer_latency"], 3),
                    "Row Count": r["row_count"],
                    "Cypher Query": r["cypher"],
                    "Graph Result": r["graph_data"],
                    "Exec Error": r["exec_error"],
                })

    return results


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode, g in df.groupby("Mode"):
        total_tp, total_tn, total_fp, total_fn = int(g["TP"].sum()), int(g["TN"].sum()), int(g["FP"].sum()), int(g["FN"].sum())
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        specificity = total_tn / (total_tn + total_fp) if (total_tn + total_fp) else 0.0
        total_items = total_tp + total_tn + total_fp + total_fn
        accuracy = (total_tp + total_tn) / total_items if total_items else 0.0

        cypher_full = g["Cypher Full-Price Tokens"].sum()
        cypher_cached = g["Cypher Cache-Discounted Tokens"].sum()
        answer_full = g["Answer Full-Price Tokens"].sum()
        cypher_out = g["Cypher Output Tokens"].sum()
        answer_out = g["Answer Output Tokens"].sum()

        # "Input" includes cache-discounted tokens — the model still processed them,
        # they're just billed at a lower rate. Only output tokens are the other side.
        total_input = cypher_full + cypher_cached + answer_full
        total_output = cypher_out + answer_out
        total_tokens = total_input + total_output
        input_pct = total_input / total_tokens * 100 if total_tokens else 0.0
        output_pct = total_output / total_tokens * 100 if total_tokens else 0.0

        cost = (
            (cypher_full + answer_full) * PRICE_INPUT_PER_TOKEN
            + cypher_cached * PRICE_CACHED_INPUT_PER_TOKEN
            + total_output * PRICE_OUTPUT_PER_TOKEN
        )
        cost_per_query = cost / len(g) if len(g) else None

        n_correct = int(fully_correct_mask(g).sum())
        tokens_per_correct = total_tokens / n_correct if n_correct else None
        cost_per_correct = cost / n_correct if n_correct else None

        rows.append({
            "Mode": mode, "Queries": len(g),
            "TP": total_tp, "TN": total_tn, "FP": total_fp, "FN": total_fn,
            "Precision": round(precision, 4), "Recall": round(recall, 4), "F1": round(f1, 4),
            "Accuracy": round(accuracy, 4), "Specificity": round(specificity, 4),
            "Avg Full-Price Tokens/Query (Cypher+Answer)": round(g["Total Full-Price Tokens (Cypher+Answer)"].mean(), 1),
            "Total Full-Price Tokens (sample)": int(g["Total Full-Price Tokens (Cypher+Answer)"].sum()),
            "Avg Cypher Cache-Discounted Tokens": round(g["Cypher Cache-Discounted Tokens"].mean(), 1),
            "Avg % Cypher Context From Cache": round(g["% Cypher Context From Cache"].mean(), 1),
            "Avg Cypher Output Tokens/Query": round(g["Cypher Output Tokens"].mean(), 1),
            "Avg Answer Output Tokens/Query": round(g["Answer Output Tokens"].mean(), 1),
            "Avg Total Output Tokens/Query": round((g["Cypher Output Tokens"] + g["Answer Output Tokens"]).mean(), 1),
            "Total Output Tokens (sample)": int(total_output),
            "Input:Output Ratio": f"{input_pct:.0f}:{output_pct:.0f}",
            "Est. Cost (USD, sample)": round(cost, 4),
            "Est. Cost per Query (USD)": round(cost_per_query, 6) if cost_per_query is not None else None,
            "Fully Correct Queries": n_correct,
            "Tokens per Correct Answer": round(tokens_per_correct, 1) if tokens_per_correct is not None else None,
            "Est. Cost per Correct Answer (USD)": round(cost_per_correct, 6) if cost_per_correct is not None else None,
            "Avg Cypher Latency (s)": round(g["Cypher Latency (s)"].mean(), 3),
            "Avg Total Latency (s)": round(g["Total Latency (s)"].mean(), 3),
        })
    return pd.DataFrame(rows)


def build_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """Only meaningful when both modes ran: per-query diff of what caching changed."""
    base = df[df["Mode"] == "baseline"].set_index("Query ID")
    cached = df[df["Mode"] == "cached"].set_index("Query ID")
    common = base.index.intersection(cached.index)
    if len(common) == 0:
        return pd.DataFrame()

    rows = []
    for qid in common:
        b, c = base.loc[qid], cached.loc[qid]
        b_tok = b["Total Full-Price Tokens (Cypher+Answer)"]
        c_tok = c["Total Full-Price Tokens (Cypher+Answer)"]
        rows.append({
            "Query ID": qid, "Query": b["Query"],
            "Baseline Full-Price Tokens": b_tok,
            "Cached Full-Price Tokens": c_tok,
            "Tokens Saved": b_tok - c_tok,
            "% Saved": round((b_tok - c_tok) / b_tok * 100, 1) if b_tok else 0.0,
            "Baseline Cypher Latency (s)": b["Cypher Latency (s)"],
            "Cached Cypher Latency (s)": c["Cypher Latency (s)"],
            "Cypher Text Matches": b["Cypher Query"].strip() == c["Cypher Query"].strip(),
            "Final Answer Matches": b["Agent Answer"].strip() == c["Agent Answer"].strip(),
        })
    return pd.DataFrame(rows)


def count_tokens(client: genai.Client, text: str) -> int:
    return client.models.count_tokens(model=MODEL_NAME, contents=text).total_tokens if text else 0


def print_static_breakdown(client: genai.Client, raw_schema: str, live_values: str, static_prefix: str):
    """Printed once, not per query — schema/live-values/instructions don't change per
    query, so repeating this per row would just be noise. Uses Gemini's own tokenizer
    (client.models.count_tokens) so the numbers match what's actually billed."""
    schema_tok = count_tokens(client, raw_schema)
    live_tok = count_tokens(client, live_values)
    static_total = count_tokens(client, static_prefix)
    rest_tok = max(static_total - schema_tok - live_tok, 0)  # instructions + few-shot + rules

    print("\nStatic cypher-gen prompt breakdown (this whole block is what gets cached):")
    for label, tok in [("schema_structure", schema_tok), ("live_values", live_tok), ("instructions_and_rules", rest_tok)]:
        pct = tok / static_total * 100 if static_total else 0
        print(f"    {label:<22}: {tok:>6}  ({pct:5.1f}%)")
    print(f"    {'TOTAL (cached prefix)':<22}: {static_total:>6}")


def print_grand_total(df: pd.DataFrame):
    """The number that answers 'how many tokens did this run actually use, for real' —
    summed straight from Gemini's usage_metadata across every call that was made."""
    full_price = int(df["Total Full-Price Tokens (Cypher+Answer)"].sum())
    cached = int(df["Cypher Cache-Discounted Tokens"].sum())
    output = int((df["Cypher Output Tokens"] + df["Answer Output Tokens"]).sum())
    total = full_price + cached + output

    print("\n" + "=" * 70)
    print(f"GRAND TOTAL — REAL TOKEN USAGE THIS RUN ({len(df)} calls, from Gemini's usage_metadata)")
    print(f"  Full-price tokens (billed at normal input rate)  : {full_price:>10,}")
    print(f"  Cache-discounted tokens (billed at reduced rate) : {cached:>10,}")
    print(f"  Output tokens (answer text + model thinking)     : {output:>10,}")
    print(f"  {'TOTAL TOKENS PROCESSED':<50}: {total:>10,}")
    print("=" * 70)


def _fmt_usd(x) -> str:
    return f"${x:.5f}" if x is not None and not pd.isna(x) else "N/A (0 fully-correct queries)"


def print_summary(summary_df: pd.DataFrame, comparison_df: pd.DataFrame):
    print("\n" + "=" * 70)
    print("SCHEMA/LIVE-VALUES CACHE TEST SUMMARY")
    print("Headline number: 'Full-Price Tokens' = what's actually billed at Gemini's")
    print("normal input rate. Cache-discounted tokens are billed separately at a")
    print("reduced rate (not free) — lower full-price tokens is the win from caching.")
    print(summary_df.to_string(index=False))

    print("\nOutput-token / cost profile per mode:")
    for _, row in summary_df.iterrows():
        print(f"  {row['Mode']:<10} Input:Output = {row['Input:Output Ratio']:<7} | "
              f"cost/query = {_fmt_usd(row['Est. Cost per Query (USD)'])} | "
              f"cost/correct answer = {_fmt_usd(row['Est. Cost per Correct Answer (USD)'])} "
              f"({row['Fully Correct Queries']}/{row['Queries']} fully correct — FN=0 and FP=0)")

    modes_present = set(summary_df["Mode"])
    if {"baseline", "cached"}.issubset(modes_present):
        base_cost = summary_df.loc[summary_df["Mode"] == "baseline", "Est. Cost per Correct Answer (USD)"].iloc[0]
        cached_cost = summary_df.loc[summary_df["Mode"] == "cached", "Est. Cost per Correct Answer (USD)"].iloc[0]
        if base_cost and cached_cost and not pd.isna(base_cost) and not pd.isna(cached_cost):
            reduction_pct = (base_cost - cached_cost) / base_cost * 100
            print(f"\nCost per correct answer, baseline -> cached: {reduction_pct:+.1f}% "
                  f"({_fmt_usd(base_cost)} -> {_fmt_usd(cached_cost)})")

    if not comparison_df.empty:
        saved_avg = comparison_df["Tokens Saved"].mean()
        saved_pct = comparison_df["% Saved"].mean()
        match_rate = comparison_df["Cypher Text Matches"].mean() * 100
        answer_match_rate = comparison_df["Final Answer Matches"].mean() * 100
        latency_delta = comparison_df["Cached Cypher Latency (s)"].mean() - comparison_df["Baseline Cypher Latency (s)"].mean()
        print(f"\nAvg full-price tokens saved per query by caching: {saved_avg:.1f} ({saved_pct:.1f}%)")
        print(f"Cypher text identical between baseline/cached: {match_rate:.1f}% of queries")
        print(f"Final answer identical between baseline/cached: {answer_match_rate:.1f}% of queries")
        print(f"Cypher-gen latency delta (cached - baseline): {latency_delta:+.3f}s "
              f"(caching saves cost, not necessarily latency — small samples are noisy)")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Compare GraphAgent's cypher-gen cost/latency with no caching at all "
                     "(baseline, implicit caching defeated via cache_bust) vs Gemini explicit "
                     "context caching (cached).")
    parser.add_argument("--workspace-id", default="chamchuri_01")
    parser.add_argument("--n", type=int, default=None, help="Number of queries to pull from the ground-truth file (default: all)")
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_FILE)
    parser.add_argument("--query", action="append", help="Ad-hoc query to test instead of the ground-truth file (repeatable)")
    parser.add_argument("--mode", choices=["baseline", "cached", "both"], default="both")
    parser.add_argument("--ttl", type=int, default=1800, help="Cache TTL in seconds (default: 1800)")
    parser.add_argument("--keep-cache", action="store_true", help="Don't delete the Gemini cache when the run finishes")
    parser.add_argument("--output", help="Path to save the .xlsx report (default: Results/graph_cache_test_<timestamp>.xlsx)")
    args = parser.parse_args()

    if not GRAPH_DB:
        print("Neo4j is not connected — aborting.")
        sys.exit(1)

    if args.query:
        cases = [{"query_id": f"AdHoc-{i+1}", "category": "AdHoc", "question": q, "must_reject": False, "expected_claims": []}
                  for i, q in enumerate(args.query)]
    else:
        cases = load_ground_truth(args.ground_truth, args.n)
    if not cases:
        print("No queries to test. Provide --query or check the ground-truth file path.")
        sys.exit(1)

    modes = MODES if args.mode == "both" else [args.mode]

    client = genai.Client(api_key=os.getenv("Gemini_key"))

    print("Fetching schema + live values from Neo4j...")
    GRAPH_DB.refresh_schema()
    raw_schema = GRAPH_DB.schema
    live_values = get_live_values(args.workspace_id)
    db_schema = raw_schema + live_values
    static_prefix, _ = split_cached_prompt(args.workspace_id, "", db_schema)
    print_static_breakdown(client, raw_schema, live_values, static_prefix)

    # Cache TTL only counts down from creation, so it must be created right before the
    # "cached" loop starts — not up front. With --mode both, creating it before baseline
    # runs would burn a chunk of the TTL on 100 queries that never touch it, risking
    # expiry partway through the cached batch itself.
    results = []
    mlflow_experiment = "BIM_Evaluation_GRAPH_CACHE"

    if "baseline" in modes:
        results += run_evaluation(
            client, args.workspace_id, db_schema, cases, ["baseline"], None, mlflow_experiment,
        )

    if "cached" in modes:
        print(f"Creating Gemini context cache (ttl={args.ttl}s)...")
        cache_name = None
        try:
            cache = create_schema_cache(client, args.workspace_id, static_prefix, args.ttl)
            cache_name = cache.name
            print(f"Cache created: {cache_name} | cached tokens (billed): {cache.usage_metadata.total_token_count}")
        except errors.ClientError as e:
            print(f"Could not create cache (likely below the model's minimum cacheable size): {e}")

        if cache_name:
            try:
                results += run_evaluation(
                    client, args.workspace_id, db_schema, cases, ["cached"], cache_name, mlflow_experiment,
                )
            finally:
                if not args.keep_cache:
                    try:
                        client.caches.delete(name=cache_name)
                        print(f"\nDeleted cache {cache_name}")
                    except errors.APIError as e:
                        print(f"\nWarning: failed to delete cache {cache_name}: {e}")

    if not results:
        print("No results were produced (cache creation may have failed with no baseline requested).")
        sys.exit(1)

    df = pd.DataFrame(results)
    summary_df = build_summary(df)
    comparison_df = build_comparison(df)
    print_summary(summary_df, comparison_df)
    print_grand_total(df)

    os.makedirs("Results", exist_ok=True)
    if args.output:
        xlsx_path = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        xlsx_path = f"Results/graph_cache_test_{timestamp}.xlsx"

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Results", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        if not comparison_df.empty:
            comparison_df.to_excel(writer, sheet_name="Comparison", index=False)

    sheets = "Results, Summary" + (", Comparison" if not comparison_df.empty else "")
    print(f"\nSaved results to {xlsx_path}  (sheets: {sheets})")
    print("For detailed execution traces, run: mlflow ui")
