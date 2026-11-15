import os
import sys
import json
import time
import argparse
from datetime import datetime

import model.GraphAgent as ga

GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"


def load_queries(n, ground_truth_file: str) -> list:
    try:
        with open(ground_truth_file, "r", encoding="utf-8") as f:
            cases = json.load(f)
    except Exception as e:
        print(f"Could not load ground truth file '{ground_truth_file}': {e}")
        return []
    cases = cases if n is None else cases[:n]
    return [c["question"] for c in cases if c.get("question")]


def _count(text: str) -> int:
    """Real token count via Gemini's count_tokens API (not an approximation)."""
    return ga.llm.get_num_tokens(text) if text else 0


def measure_cypher_pieces(workspace_id: str, query: str) -> dict:
    """Standalone token counts for each chunk that goes into the cypher-gen
    prompt. Reads the same schema/live-values GraphAgent reads, just outside
    the node so each piece can be measured on its own."""
    ga.GRAPH_DB.refresh_schema()
    raw_schema = ga.GRAPH_DB.schema
    live_values = ga._get_live_values(workspace_id)
    return {
        "schema_structure": _count(raw_schema),
        "live_values": _count(live_values),
        "few_shot": _count(ga._FEW_SHOT_EXAMPLES),
        "user_query": _count(query),
    }


def measure_answer_pieces(graph_data: str, query: str) -> dict:
    """Standalone token counts for the chunks that go into the answer-gen prompt."""
    return {
        "retrieved_data": _count(graph_data),
        "user_query": _count(query),
    }


def patch_llm_for_tracking(call_log: list):
    """Wrap llm.invoke so every underlying call's token usage is captured
    (cypher-gen call vs answer-gen call), without touching GraphAgent.py.

    ga.llm is a pydantic model (ChatGoogleGenerativeAI), so instance
    attributes can't be reassigned directly — patch the bound method on
    the class instead."""
    llm_class = type(ga.llm)
    original_invoke = llm_class.invoke

    def tracking_invoke(self, *args, **kwargs):
        response = original_invoke(self, *args, **kwargs)
        usage = response.usage_metadata or {}
        call_log.append({
            "input_tokens": usage.get("input_tokens", 0),
            "output_tokens": usage.get("output_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        })
        return response

    llm_class.invoke = tracking_invoke


def run(queries: list, workspace_id: str) -> list:
    if not ga.GRAPH_DB:
        print("Neo4j is not connected — aborting.")
        return []

    call_log = []
    patch_llm_for_tracking(call_log)

    results = []
    for idx, query in enumerate(queries, start=1):
        call_log.clear()
        print(f"\n[{idx}/{len(queries)}] {query}")

        cypher_pieces = measure_cypher_pieces(workspace_id, query)

        state = {"query": query, "workspace_id": workspace_id, "log": []}
        start = time.monotonic()
        result = ga.graph_agent_node(state)
        elapsed = time.monotonic() - start

        empty_call = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
        cypher_call = call_log[0] if len(call_log) > 0 else empty_call
        answer_call = call_log[1] if len(call_log) > 1 else empty_call
        total_tokens = result.get("total_tokens", cypher_call["total_tokens"] + answer_call["total_tokens"])

        # "rules" bucket = whatever's left of the real input token count once the
        # known chunks (schema/live-values/few-shot/query) are subtracted out —
        # i.e. the static instruction/boilerplate text in the prompt template.
        cypher_known = sum(cypher_pieces.values())
        cypher_pieces["cypher_rules"] = max(cypher_call["input_tokens"] - cypher_known, 0)

        answer_pieces = measure_answer_pieces(result.get("graph_result", ""), query)
        answer_known = sum(answer_pieces.values())
        answer_pieces["answer_rules"] = max(answer_call["input_tokens"] - answer_known, 0) if answer_call["input_tokens"] else 0

        print(f"    Cypher-gen input breakdown (total in={cypher_call['input_tokens']}):")
        print(f"        schema_structure : {cypher_pieces['schema_structure']}")
        print(f"        live_values      : {cypher_pieces['live_values']}")
        print(f"        few_shot         : {cypher_pieces['few_shot']}")
        print(f"        cypher_rules     : {cypher_pieces['cypher_rules']}")
        print(f"        user_query       : {cypher_pieces['user_query']}")
        print(f"    Cypher-gen tokens : in={cypher_call['input_tokens']} out={cypher_call['output_tokens']} total={cypher_call['total_tokens']}")
        print(f"    Answer-gen input breakdown (total in={answer_call['input_tokens']}):")
        print(f"        retrieved_data   : {answer_pieces['retrieved_data']}")
        print(f"        answer_rules     : {answer_pieces['answer_rules']}")
        print(f"        user_query       : {answer_pieces['user_query']}")
        print(f"    Answer-gen tokens : in={answer_call['input_tokens']} out={answer_call['output_tokens']} total={answer_call['total_tokens']}")
        print(f"    Total tokens      : {total_tokens}")
        print(f"    Latency           : {elapsed:.2f}s")

        results.append({
            "query": query,
            "cypher_schema_structure": cypher_pieces["schema_structure"],
            "cypher_live_values": cypher_pieces["live_values"],
            "cypher_few_shot": cypher_pieces["few_shot"],
            "cypher_rules": cypher_pieces["cypher_rules"],
            "cypher_user_query": cypher_pieces["user_query"],
            "cypher_input_tokens": cypher_call["input_tokens"],
            "cypher_output_tokens": cypher_call["output_tokens"],
            "cypher_tokens": cypher_call["total_tokens"],
            "answer_retrieved_data": answer_pieces["retrieved_data"],
            "answer_rules": answer_pieces["answer_rules"],
            "answer_user_query": answer_pieces["user_query"],
            "answer_input_tokens": answer_call["input_tokens"],
            "answer_output_tokens": answer_call["output_tokens"],
            "answer_tokens": answer_call["total_tokens"],
            "total_tokens": total_tokens,
            "latency_s": round(elapsed, 2),
            "answer": result.get("final_answer", ""),
        })

    return results


CYPHER_BREAKDOWN_KEYS = [
    ("cypher_schema_structure", "schema_structure"),
    ("cypher_live_values", "live_values"),
    ("cypher_few_shot", "few_shot"),
    ("cypher_rules", "cypher_rules"),
    ("cypher_user_query", "user_query"),
]
ANSWER_BREAKDOWN_KEYS = [
    ("answer_retrieved_data", "retrieved_data"),
    ("answer_rules", "answer_rules"),
    ("answer_user_query", "user_query"),
]


def build_summary(results: list) -> dict:
    n = len(results)

    def avg(key: str) -> float:
        return sum(r[key] for r in results) / n

    def total(key: str) -> int:
        return sum(r[key] for r in results)

    summary = {
        "queries_tested": n,
        "avg_cypher_input_tokens": avg("cypher_input_tokens"),
        "avg_cypher_output_tokens": avg("cypher_output_tokens"),
        "avg_cypher_total_tokens": avg("cypher_tokens"),
        "avg_answer_input_tokens": avg("answer_input_tokens"),
        "avg_answer_output_tokens": avg("answer_output_tokens"),
        "avg_answer_total_tokens": avg("answer_tokens"),
        "avg_total_tokens_per_query": avg("total_tokens"),
        "total_tokens_all_queries": total("total_tokens"),
    }
    for key, label in CYPHER_BREAKDOWN_KEYS:
        summary[f"avg_{label}"] = avg(key)
    for key, label in ANSWER_BREAKDOWN_KEYS:
        summary[f"avg_answer_{label}"] = avg(key)
    return summary


def print_summary(results: list):
    if not results:
        print("\nNo results to summarize.")
        return

    s = build_summary(results)
    cypher_in_avg = s["avg_cypher_input_tokens"]
    answer_in_avg = s["avg_answer_input_tokens"]

    print("\n" + "=" * 60)
    print("GRAPH AGENT TOKEN USAGE SUMMARY")
    print(f"Queries tested         : {s['queries_tested']}")
    print(f"Avg cypher-gen tokens  : in={cypher_in_avg:.1f} "
          f"out={s['avg_cypher_output_tokens']:.1f} total={s['avg_cypher_total_tokens']:.1f}")

    print("  Cypher-gen input breakdown (avg, % of avg input):")
    for _, label in CYPHER_BREAKDOWN_KEYS:
        v = s[f"avg_{label}"]
        pct = (v / cypher_in_avg * 100) if cypher_in_avg else 0
        print(f"    {label:<16} : {v:8.1f}  ({pct:5.1f}%)")

    print(f"Avg answer-gen tokens  : in={answer_in_avg:.1f} "
          f"out={s['avg_answer_output_tokens']:.1f} total={s['avg_answer_total_tokens']:.1f}")

    print("  Answer-gen input breakdown (avg, % of avg input):")
    for _, label in ANSWER_BREAKDOWN_KEYS:
        v = s[f"avg_answer_{label}"]
        pct = (v / answer_in_avg * 100) if answer_in_avg else 0
        print(f"    {label:<16} : {v:8.1f}  ({pct:5.1f}%)")

    print(f"Avg total tokens/query : {s['avg_total_tokens_per_query']:.1f}")
    print(f"Total tokens (sample)  : {s['total_tokens_all_queries']}")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure how many tokens the Graph Agent uses per query.")
    parser.add_argument("--workspace-id", default="chamchuri_01")
    parser.add_argument("--n", type=int, default=None, help="Number of queries to pull from the ground-truth file (default: all)")
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_FILE)
    parser.add_argument("--query", action="append", help="Ad-hoc query to test instead of the ground-truth file (repeatable)")
    parser.add_argument("--output", help="Path to save the .xlsx report (default: Results/graph_token_test_<timestamp>.xlsx)")
    args = parser.parse_args()

    queries = args.query if args.query else load_queries(args.n, args.ground_truth)
    if not queries:
        print("No queries to test. Provide --query or check the ground-truth file path.")
        sys.exit(1)

    results = run(queries, args.workspace_id)
    print_summary(results)

    if results:
        import pandas as pd

        if args.output:
            xlsx_path = args.output
        else:
            os.makedirs("Results", exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            xlsx_path = f"Results/graph_token_test_{timestamp}.xlsx"

        results_df = pd.DataFrame(results)
        summary_df = pd.DataFrame([build_summary(results)])

        with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
            results_df.to_excel(writer, sheet_name="Results", index=False)
            summary_df.to_excel(writer, sheet_name="Summary", index=False)

        print(f"\nSaved results to {xlsx_path}  (sheets: Results, Summary)")
