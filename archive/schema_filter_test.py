import argparse
import json
import os
import time
from datetime import datetime

import pandas as pd
from langchain_neo4j.graphs.neo4j_graph import format_schema

import model.GraphAgent as ga
import model.VectorAgent as va

GROUND_TRUTH_FILE = "Data/Chamchuri/ground_truth.json"

KEEP_LABELS = {"Asset", "Project", "Site", "Building", "BuildingStorey"}


def filter_schema(structured_schema: dict) -> dict:
    return {
        "node_props": {label: props for label, props in structured_schema["node_props"].items() if label in KEEP_LABELS},
        "rel_props": structured_schema["rel_props"],
        "relationships": [r for r in structured_schema["relationships"] if r["start"] in KEEP_LABELS and r["end"] in KEEP_LABELS],
    }


def verify_cypher_unaffected(workspace_id: str, original_schema: str, filtered_schema: str, live_values: str, n: int):
    """Optional sanity check: generate cypher for a few real ground-truth questions
    with both schema versions and show whether the output changed."""
    with open(GROUND_TRUTH_FILE, "r", encoding="utf-8") as f:
        cases = json.load(f)[:n]

    print(f"\nSanity check — cypher-gen output on {len(cases)} real queries (original vs filtered schema):")
    for tc in cases:
        query = tc["question"]
        original_cypher = ga.llm.invoke(ga._build_cypher_prompt(workspace_id, query, original_schema + live_values))
        filtered_cypher = ga.llm.invoke(ga._build_cypher_prompt(workspace_id, query, filtered_schema + live_values))
        original_text = ga._extract_text(original_cypher).strip()
        filtered_text = ga._extract_text(filtered_cypher).strip()
        same = "SAME" if original_text == filtered_text else "DIFFERENT"
        print(f"  [{same}] {tc['query_id']} | {query[:50]}")
        if same == "DIFFERENT":
            print(f"      original : {original_text}")
            print(f"      filtered : {filtered_text}")


# --- Dynamic, per-query live-values filtering --------------------------------------

# category -> (keywords for exact match, description for similarity match)
CATEGORIES = {
    "floor": (["floor", "storey", "story", "level"], "which floor, storey, or level the equipment is located on"),
    "type": (["type", "kind"], "the type, kind, or classification of the equipment"),
    "system_category": (["system", "category"], "which building system the equipment belongs to, such as CCTV, elevator, air conditioning, fire, drainage, electrical"),
    "refrigerant_type": (["refrigerant", "coolant"], "the refrigerant or coolant type used by the equipment"),
    "brand": (["brand", "manufacturer", "maker"], "the brand or manufacturer of the equipment"),
}


def _line_categories(line: str) -> set[str]:
    """Which of the 5 categories a live-values line belongs to (supports any alias like a., b., Asset.)"""
    # Extract property name before ' values: ' and remove the prefix alias (e.g. 'a.')
    prop_part = line.split(" values: ")[0].split(".")[-1].lower()
    return {cat for cat in CATEGORIES if cat in prop_part}


def _rebuild(live_values: str, keep_categories: set[str]) -> str:
    kept_lines = []
    for line in live_values.split("\n"):
        if " values: " in line:
            cats_in_line = _line_categories(line)
            # ถ้าเป็น property ที่ไม่ได้อยู่ใน 5 หมวดหมู่เป้าหมาย ให้เก็บไว้เลย (เช่น name, status)
            if not cats_in_line:
                kept_lines.append(line)
            # ถ้าเป็น property ใน 5 หมวดหมู่เป้าหมาย จะเก็บไว้ก็ต่อเมื่อแมตช์กับ keep_categories
            elif cats_in_line & keep_categories:
                kept_lines.append(line)
            # กรณีที่เหลือคือ property อยู่ในหมวดหมู่ที่ต้องการกรองทิ้ง (ไม่นำใส่ kept_lines)
        else:
            kept_lines.append(line)
    return "\n".join(kept_lines)


def filter_live_values_exact(live_values: str, query: str) -> str:
    """Keep a category only if one of its keywords literally appears in the question."""
    query_lower = query.lower()
    relevant = {cat for cat, (keywords, _) in CATEGORIES.items() if any(kw in query_lower for kw in keywords)}
    return _rebuild(live_values, relevant)


def _cosine(a: list, b: list) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = sum(x * x for x in a) ** 0.5
    norm_b = sum(y * y for y in b) ** 0.5
    return dot / (norm_a * norm_b) if norm_a and norm_b else 0.0


def filter_live_values_similarity(live_values: str, query: str, category_embeddings: dict, top_k: int = 2) -> str:
    """Keep the top-K categories whose description embedding is closest to the question's embedding."""
    query_emb = va._embedding.embed_query(query)
    ranked = sorted(CATEGORIES, key=lambda cat: _cosine(query_emb, category_embeddings[cat]), reverse=True)
    return _rebuild(live_values, set(ranked[:top_k]))


def load_ground_truth(filepath: str, n: int = None) -> list:
    with open(filepath, "r", encoding="utf-8") as f:
        cases = json.load(f)
    return cases if n is None else cases[:n]


def check_answer(must_reject: bool, expected_claims: list, actual_answer: str) -> tuple[int, int, int, int]:
    """Same grading logic as evaluator.py's check_answer."""
    actual_lower = actual_answer.lower()
    rejection_phrases = ["i don't know", "none", "not found", "no data"]
    is_rejection = any(phrase in actual_lower for phrase in rejection_phrases)

    if must_reject:
        return (0, 1, 0, 0) if is_rejection else (0, 0, 1, 0)

    if is_rejection:
        return (0, 0, 0, len(expected_claims))
    if not expected_claims:
        return (0, 0, 1, 0)

    total_expected = len(expected_claims)
    tp_count = sum(1 for claim in expected_claims if str(claim).lower() in actual_lower)
    fn_count = total_expected - tp_count
    fp_count = 1 if tp_count == 0 else 0
    return (tp_count, 0, fp_count, fn_count)


def usage_dict(response) -> dict:
    if response is None:
        return {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    usage = response.usage_metadata or {}
    return {
        "input_tokens": usage.get("input_tokens", 0),
        "output_tokens": usage.get("output_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
    }


def run_query_full(workspace_id: str, query: str, schema: str, live_values: str) -> dict:
    """Full pipeline for one query: cypher-gen -> execute -> answer-gen"""
    start = time.monotonic()
    cypher_response = ga.llm.invoke(ga._build_cypher_prompt(workspace_id, query, schema + live_values))
    cypher_latency = time.monotonic() - start
    cypher = ga._extract_text(cypher_response).replace("```cypher", "").replace("```", "").strip()

    exec_start = time.monotonic()
    try:
        rows = ga.GRAPH_DB.query(cypher, params={"workspace_id": workspace_id})
        graph_data = str(rows) if rows else ""
        exec_error = ""
    except Exception as e:
        rows, graph_data, exec_error = None, "", str(e)
    exec_latency = time.monotonic() - exec_start

    if not graph_data:
        final_answer = "I don't know."
        answer_response, answer_latency = None, 0.0
    else:
        start = time.monotonic()
        answer_response = ga.llm.invoke(ga._build_answer_prompt(graph_data, query))
        answer_latency = time.monotonic() - start
        final_answer = ga._extract_text(answer_response).strip()

    return {
        "cypher": cypher, "graph_data": graph_data, "exec_error": exec_error, "final_answer": final_answer,
        "cypher_usage": usage_dict(cypher_response), "answer_usage": usage_dict(answer_response),
        "cypher_latency": cypher_latency, "exec_latency": exec_latency, "answer_latency": answer_latency,
        "row_count": len(rows) if rows else 0,
    }


def run_evaluation(workspace_id: str, schema: str, live_values: str, cases: list) -> list:
    category_embeddings = {cat: va._embedding.embed_query(desc) for cat, (_, desc) in CATEGORIES.items()}
    variants = {
        "none": lambda q: live_values,
        "exact": lambda q: filter_live_values_exact(live_values, q),
        "similarity": lambda q: filter_live_values_similarity(live_values, q, category_embeddings),
    }

    results = []
    for mode, build_live_values in variants.items():
        print(f"\n{'=' * 60}\nMODE: {mode.upper()}\n{'=' * 60}")
        for idx, tc in enumerate(cases, start=1):
            query_id = tc.get("query_id", f"Q-{idx}")
            category = tc.get("category", "Unknown")
            query = tc.get("question", "")
            must_reject = tc.get("must_reject", False)
            expected_claims = tc.get("expected_claims", [])
            expected_total = 1 if must_reject else (len(expected_claims) if expected_claims else 1)

            lv = build_live_values(query)
            lv_tokens = ga.llm.get_num_tokens(lv)

            r = run_query_full(workspace_id, query, schema, lv)
            tp, tn, fp, fn = check_answer(must_reject, expected_claims, r["final_answer"])
            total_tokens = r["cypher_usage"]["total_tokens"] + r["answer_usage"]["total_tokens"]
            total_latency = r["cypher_latency"] + r["exec_latency"] + r["answer_latency"]

            print(f"[{mode}][{idx}/{len(cases)}] {query_id} | TP {tp} TN {tn} FP {fp} FN {fn} | "
                  f"live-values tok {lv_tokens} | total tok {total_tokens} | {total_latency:.2f}s | {query[:40]}")

            results.append({
                "Mode": mode, "Query ID": query_id, "Category": category, "Query": query,
                "Must Reject": must_reject,
                "Expected Claims": ", ".join(str(c) for c in expected_claims),
                "Agent Answer": r["final_answer"],
                "TP": tp, "TN": tn, "FP": fp, "FN": fn, "Confusion Total": expected_total,
                "Total Tokens (Cypher+Answer)": total_tokens,
                "Live-Values Tokens": lv_tokens,
                "Cypher Input Tokens": r["cypher_usage"]["input_tokens"],
                "Cypher Output Tokens": r["cypher_usage"]["output_tokens"],
                "Answer Input Tokens": r["answer_usage"]["input_tokens"],
                "Answer Output Tokens": r["answer_usage"]["output_tokens"],
                "Total Latency (s)": round(total_latency, 3),
                "Cypher Latency (s)": round(r["cypher_latency"], 3),
                "Row Count": r["row_count"],
                "Cypher Query": r["cypher"],
                "Graph Result": r["graph_data"],
                "Exec Error": r["exec_error"],
            })
    return results


def build_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for mode, g in df.groupby("Mode", sort=False):
        total_tp, total_tn, total_fp, total_fn = int(g["TP"].sum()), int(g["TN"].sum()), int(g["FP"].sum()), int(g["FN"].sum())
        precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
        recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
        f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        specificity = total_tn / (total_tn + total_fp) if (total_tn + total_fp) else 0.0
        total_items = total_tp + total_tn + total_fp + total_fn
        accuracy = (total_tp + total_tn) / total_items if total_items else 0.0

        rows.append({
            "Mode": mode, "Queries": len(g),
            "TP": total_tp, "TN": total_tn, "FP": total_fp, "FN": total_fn,
            "Precision": round(precision, 4), "Recall": round(recall, 4), "F1": round(f1, 4),
            "Accuracy": round(accuracy, 4), "Specificity": round(specificity, 4),
            "Avg Live-Values Tokens": round(g["Live-Values Tokens"].mean(), 1),
            "Avg Total Tokens/Query": round(g["Total Tokens (Cypher+Answer)"].mean(), 1),
            "Total Tokens (sample)": int(g["Total Tokens (Cypher+Answer)"].sum()),
            "Avg Latency (s)": round(g["Total Latency (s)"].mean(), 3),
        })
    return pd.DataFrame(rows)


def print_summary(summary_df: pd.DataFrame):
    print("\n" + "=" * 70)
    print("SCHEMA FILTER EVALUATION SUMMARY (none = full schema, as GraphAgent uses today)")
    print(summary_df.to_string(index=False))
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare the full (unfiltered) schema against exact-match and embedding-similarity live-values filtering, with real accuracy + token measurements.")
    parser.add_argument("--workspace-id", default="chamchuri_01")
    parser.add_argument("--n", type=int, default=None, help="Number of ground-truth queries to test (default: all)")
    parser.add_argument("--ground-truth", default=GROUND_TRUTH_FILE)
    parser.add_argument("--verify-n", type=int, default=0, help="Also run cypher-gen on N real ground-truth queries with both schema versions to check the static label filter didn't break anything (costs real API calls; default 0 = skip)")
    parser.add_argument("--output", help="Path to save the .xlsx report (default: Results/schema_filter_test_<timestamp>.xlsx)")
    args = parser.parse_args()

    if not ga.GRAPH_DB:
        print("Neo4j is not connected — aborting.")
        raise SystemExit(1)

    ga.GRAPH_DB.refresh_schema()
    original_schema = ga.GRAPH_DB.schema
    live_values = ga._get_live_values(args.workspace_id)

    # 1. จัดการสร้าง Filtered Schema ไว้สำหรับใช้งานตลอดทั้งสคริปต์
    filtered_schema_dict = filter_schema(ga.GRAPH_DB.structured_schema)
    filtered_schema_text = format_schema(filtered_schema_dict, is_enhanced=False)

    if args.verify_n > 0:
        dropped_labels = sorted(set(ga.GRAPH_DB.structured_schema["node_props"]) - KEEP_LABELS)
        print(f"Dropped {len(dropped_labels)} labels never queried directly: {dropped_labels}")
        verify_cypher_unaffected(args.workspace_id, original_schema, filtered_schema_text, live_values, args.verify_n)

    cases = load_ground_truth(args.ground_truth, args.n)
    if not cases:
        print("No queries to test. Check the ground-truth file path.")
        raise SystemExit(1)

    # 2. แก้ไขส่ง filtered_schema_text เข้าไปเทสต์แทน original_schema
    results = run_evaluation(args.workspace_id, filtered_schema_text, live_values, cases)

    df = pd.DataFrame(results)
    summary_df = build_summary(df)
    print_summary(summary_df)

    os.makedirs("Results", exist_ok=True)
    if args.output:
        xlsx_path = args.output
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        xlsx_path = f"Results/schema_filter_test_{timestamp}.xlsx"

    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name="Results", index=False)
        summary_df.to_excel(writer, sheet_name="Summary", index=False)

    print(f"\nSaved results to {xlsx_path}  (sheets: Results, Summary)")