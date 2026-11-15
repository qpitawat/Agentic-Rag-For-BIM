"""
Standalone HybridAgent harness: gets BOTH loops — the vector side's k-growth loop
(STEP 2) and the graph side's Cypher self-repair loop (STEP 3) — composed around the
same production HybridAgent pieces (imported, never copy-pasted). Both engines
(loop_common.run_kgrowth_loop / loop_common.run_cypher_repair_loop) are reused as-is
from loop_common.py; only the small agent-specific wiring lives here, mirroring how
graph_test.py wires the same repair engine to GraphAgent.

--loop off replicates hybrid_agent_node()'s exact flow (one vector retrieval at a fixed
top_k, one cached cypher-gen, one exec, one synthesis call) using HybridAgent's real
internals, so it matches production.

--loop on note on ordering — HybridAgent has NO standalone vector-only answer (unlike
VectorAgent, it only ever synthesizes vector+graph together in one combined call), so
there is nothing to "answer, count items, grow k" against without re-running the
(expensive) combined synthesis at every k step. Instead the k-growth loop here measures
item growth directly on the raw retrieved-chunk text (same relevance guard, same
loop_common.run_kgrowth_loop engine — it doesn't care whether the "answer" it's handed
is LLM-generated or raw chunk text). This also sidesteps an ordering problem: Hybrid's
cypher-gen prompt is seeded with a truncated vector-context hint, so the vector side is
resolved first, then the graph side (with repair) runs once against that final
vector context, then exactly one synthesis call combines both. Cost of growing k here is
therefore just extra embedding+retrieval calls, not repeated LLM synthesis.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from google.genai import types

import model.HybridAgent as hy
import loop_common as lc

AGENT_NAME = "hybrid"


def _format_chunks(scored_docs) -> str:
    return "\n".join(f"- {d.page_content}" for d, _score in scored_docs)


def _repair_gen_fn(workspace_id: str, query: str, log: list):
    def _gen(failed_cypher: str, error_msg: str):
        prompt = lc.build_repair_prompt(workspace_id, query, failed_cypher, error_msg)
        response = hy._genai_client.models.generate_content(
            model=hy.MODEL_NAME,
            contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        cypher = (response.text or "").replace("```cypher", "").replace("```", "").strip()
        log.append(f"[Hybrid] Repair attempt generated new Cypher (uncached, full-price): {cypher[:120]}...")
        return cypher, hy._usage_dict(response.usage_metadata)
    return _gen


def _run_graph_side(workspace_id: str, query: str, vector_context: str, use_repair: bool, max_repairs: int, log: list) -> dict:
    """Cypher-gen (with the production vector-hint injection) + exec, optionally with
    the repair loop on top — same production pieces hybrid_agent_node() itself uses."""
    usage_cypher = dict(lc._EMPTY_STAGE)
    if not hy.GRAPH_DB:
        return {"cypher": "", "graph_data": "", "exec_error": "Graph database unavailable.",
                "row_count": 0, "cypher_usage": usage_cypher, "attempts": 0, "repair_trace": [], "outcome": "no_db"}

    try:
        wstate = hy._get_workspace_state(workspace_id)
        _, dynamic_suffix = hy._split_cached_prompt(workspace_id, query, wstate["db_schema"])
        if vector_context:
            dynamic_suffix = (
                "\nHint from Vector Agent (use the exact names/IDs below in your WHERE clauses):\n"
                f"{vector_context[:hy.VECTOR_HINT_CHAR_LIMIT]}\n"
            ) + dynamic_suffix
        cypher, cypher_usage = hy._generate_cypher_cached(workspace_id, wstate, dynamic_suffix, log)
        usage_cypher = hy._usage_dict(cypher_usage)
    except Exception as e:
        return {"cypher": "", "graph_data": "", "exec_error": f"Cypher generation failed: {e}",
                "row_count": 0, "cypher_usage": usage_cypher, "attempts": 0, "repair_trace": [], "outcome": "cypher_gen_failed"}

    def exec_fn(cy: str):
        return hy.GRAPH_DB.query(cy, params={"workspace_id": workspace_id})

    if use_repair:
        repair = lc.run_cypher_repair_loop(cypher, usage_cypher, exec_fn, _repair_gen_fn(workspace_id, query, log), max_repairs=max_repairs)
        cypher, rows, exec_error = repair["cypher"], repair["rows"], repair["exec_error"]
        attempts, repair_trace, outcome, usage_cypher = repair["attempts"], repair["repair_trace"], repair["outcome"], repair["cypher_usage"]
    else:
        try:
            rows = exec_fn(cypher)
            exec_error, outcome = "", "success"
        except Exception as e:
            rows, exec_error, outcome = None, str(e), "failed_no_repair"
        attempts, repair_trace = 0, []

    graph_data = str(rows) if rows else ""
    return {"cypher": cypher, "graph_data": graph_data, "exec_error": exec_error,
            "row_count": len(rows) if rows else 0, "cypher_usage": usage_cypher,
            "attempts": attempts, "repair_trace": repair_trace, "outcome": outcome}


def run_baseline(workspace_id: str, vector_path: str, query: str, top_k: int, use_repair: bool, max_repairs: int, log: list) -> dict:
    """Mirrors hybrid_agent_node()'s exact flow: one retrieval, one (optionally
    repaired) graph pass, one synthesis call."""
    usage = lc.empty_usage()

    vector_data = ""
    if vector_path:
        try:
            retriever = hy._get_retriever(vector_path, top_k)
            docs = retriever.invoke(query)
            vector_data = "\n".join(f"- {d.page_content}" for d in docs)
            usage["embedding"]["prompt_tokens"] = hy._count_embedding_tokens(query)
        except Exception as e:
            log.append(f"Vector search failed: {e}")

    graph = _run_graph_side(workspace_id, query, vector_data, use_repair, max_repairs, log)
    usage["cypher"] = graph["cypher_usage"]

    if not vector_data and not graph["graph_data"]:
        final_answer = "I don't know."
    else:
        prompt = hy._build_synthesis_prompt(graph["graph_data"], vector_data, query)
        try:
            response = hy.llm.invoke(prompt)
            final_answer = hy._extract_text(response).strip()
            usage["answer"] = hy._usage_stage_from_langchain(response.usage_metadata)
        except Exception as e:
            final_answer = "I don't know."
            log.append(f"Synthesis failed: {e}")

    return {
        "final_answer": final_answer, "cypher": graph["cypher"], "row_count": graph["row_count"],
        "exec_error": graph["exec_error"], "usage": usage,
        "vector_iterations": 1, "vector_trace": [], "vector_hit_cap": False,
        "graph_attempts": graph["attempts"], "graph_trace": graph["repair_trace"], "graph_outcome": graph["outcome"],
    }


def run_with_loops(workspace_id: str, vector_path: str, query: str, top_k: int, step: int, k_max: int, cap: int,
                    max_repairs: int, log: list) -> dict:
    usage = lc.empty_usage()

    # --- vector side: k-growth measured directly on retrieved-chunk text (see module
    # docstring for why there is no standalone vector-only answer to grow here). ---
    def get_chunks_and_docs(k: int):
        t0 = time.monotonic()
        scored_docs = lc.get_scored_docs(hy._get_vectorstore, vector_path, query, k)
        latency = time.monotonic() - t0
        chunk_text = _format_chunks(scored_docs)
        step_usage = lc.empty_usage()
        step_usage["embedding"]["prompt_tokens"] = lc.count_embedding_tokens(hy.EMBEDDING_MODEL_NAME, query)
        return chunk_text, scored_docs, step_usage, latency

    (vector_context, vec_usage, vec_latency, vec_trace, vec_iterations,
     vec_stop_reason, _vec_escalated_unused, vec_hit_cap) = lc.run_kgrowth_loop(
        get_chunks_and_docs, top_k=top_k, step=step, k_max=k_max, cap=cap,
    )
    lc.merge_usage(usage, vec_usage)
    log.append(f"[Hybrid] Vector k-growth stopped: {vec_stop_reason} after {vec_iterations} iteration(s), "
               f"final k={vec_trace[-1]['k'] if vec_trace else top_k}")

    # --- graph side: cypher-gen (seeded with the vector hint above) + repair loop. ---
    graph = _run_graph_side(workspace_id, query, vector_context, True, max_repairs, log)
    usage["cypher"] = graph["cypher_usage"]

    # --- one combined synthesis call. ---
    if not vector_context and not graph["graph_data"]:
        final_answer = "I don't know."
    else:
        prompt = hy._build_synthesis_prompt(graph["graph_data"], vector_context, query)
        try:
            response = hy.llm.invoke(prompt)
            final_answer = hy._extract_text(response).strip()
            usage["answer"] = hy._usage_stage_from_langchain(response.usage_metadata)
        except Exception as e:
            final_answer = "I don't know."
            log.append(f"Synthesis failed: {e}")

    return {
        "final_answer": final_answer, "cypher": graph["cypher"], "row_count": graph["row_count"],
        "exec_error": graph["exec_error"], "usage": usage,
        "vector_iterations": vec_iterations, "vector_trace": vec_trace, "vector_hit_cap": vec_hit_cap,
        "vector_stop_reason": vec_stop_reason, "vector_latency_s": vec_latency,
        "graph_attempts": graph["attempts"], "graph_trace": graph["repair_trace"], "graph_outcome": graph["outcome"],
    }


def evaluate(cases: list, args, run_idx: int) -> list[lc.QueryResult]:
    rows = []
    for idx, tc in enumerate(cases, start=1):
        query_id = tc.get("query_id", f"Q-{idx}")
        category = tc.get("category", "Unknown")
        sub_category = tc.get("sub_category", "")
        question = tc.get("question", "")
        must_reject = tc.get("must_reject", False)
        expected_claims = tc.get("expected_claims", [])

        print(f"[hybrid][run {run_idx}][{idx}/{len(cases)}] {query_id} | {question[:50]}...")

        log = []
        t0 = time.monotonic()
        if args.loop == "off":
            result = run_baseline(args.workspace_id, args.vector_path, question, args.top_k, False, args.max_repairs, log)
        else:
            result = run_with_loops(args.workspace_id, args.vector_path, question, args.top_k,
                                     args.step, args.k_max, args.cap, args.max_repairs, log)
        latency = time.monotonic() - t0

        tp, tn, fp, fn = lc.check_answer(expected_claims, must_reject, result["final_answer"], tc.get("answer_type"))
        loop_iterations = result["vector_iterations"] + result["graph_attempts"]
        hit_cap = result.get("vector_hit_cap", False) or (result["graph_outcome"] == "cap_reached")
        escalated = lc.is_rejection(result["final_answer"])

        print(f"    -> TP:{tp} TN:{tn} FP:{fp} FN:{fn} | vector_iters:{result['vector_iterations']} "
              f"graph_repairs:{result['graph_attempts']} ({result['graph_outcome']}) | escalated:{escalated} | {latency:.2f}s")

        rows.append(lc.build_result(
            query_id=query_id, category=category, sub_category=sub_category,
            must_reject=must_reject, question=question, expected_claims=expected_claims,
            agent_answer=result["final_answer"], tp=tp, tn=tn, fp=fp, fn=fn,
            loop_iterations=loop_iterations, escalated=escalated, usage=result["usage"], latency_s=latency,
            cypher_query=result["cypher"], rows_returned=result["row_count"], exec_error=result["exec_error"],
            loop_trace={
                "vector": {"stop_reason": result.get("vector_stop_reason", "n/a (loop off)"), "steps": result["vector_trace"]},
                "graph": {"outcome": result["graph_outcome"], "repair_trace": result["graph_trace"]},
            },
            run=run_idx, hit_iteration_cap=hit_cap,
        ))
    return rows


def main():
    parser = lc.build_arg_parser("HybridAgent standalone harness (vector k-growth + graph repair loops vs baseline)")
    parser.add_argument("--top-k", type=int, default=hy.DEFAULT_TOP_K, help="Starting/baseline top_k (default: 10, matches HybridAgent's default)")
    parser.add_argument("--step", type=int, default=10, help="k-growth step size (loop on only)")
    parser.add_argument("--k-max", type=int, default=50, help="Max k the vector k-growth loop will grow to")
    parser.add_argument("--cap", type=int, default=5, help="Hard iteration cap for the vector k-growth loop")
    parser.add_argument("--max-repairs", type=int, default=3, help="Hard cap on Cypher repair attempts (loop on only)")
    args = parser.parse_args()

    if not hy.GRAPH_DB:
        print("Neo4j is not connected — HybridAgent's graph side cannot answer meaningfully. Aborting.")
        sys.exit(1)

    lc.print_leaked_list()
    cases = lc.load_ground_truth(args.ground_truth, args.n, args.exclude_leaked)
    if not cases:
        print("No test cases to run.")
        sys.exit(1)

    all_rows = []
    for run_idx in range(1, args.runs + 1):
        print(f"\n{'=' * 60}\nHYBRID AGENT — loop={args.loop} — RUN {run_idx}/{args.runs}\n{'=' * 60}")
        all_rows.extend(evaluate(cases, args, run_idx))

    df = lc.results_to_df(all_rows)
    xlsx_path = lc.output_path(AGENT_NAME, args.loop == "on", args.output)
    summary_df, _ = lc.write_report(df, xlsx_path)
    lc.print_summary(summary_df, f"HYBRID AGENT SUMMARY (loop={args.loop}, mean +/- std across {args.runs} run(s))")


if __name__ == "__main__":
    main()
