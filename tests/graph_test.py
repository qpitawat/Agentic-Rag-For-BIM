"""
Standalone GraphAgent harness: measures the agent WITH and WITHOUT a Cypher self-repair
loop.

Neither path calls model.GraphAgent.graph_agent_node() as a black box — like
graph_cache_test.py already does, this replicates graph_agent_node()'s own flow using
its REAL internal pieces (imported, never copy-pasted): the same cached first Cypher
generation (_generate_cypher_cached, same prompt, same Gemini explicit-cache), the same
Neo4j connection (GRAPH_DB), and the same answer prompt (_build_answer_prompt). This is
necessary (not just convenient) because graph_agent_node() itself swallows the raw
Neo4j error into "I don't know" and never returns it — there is no way to build a
repair loop, or even report `exec_error`, by calling the node function as-is.

--loop off therefore executes the exact same sequence of calls graph_agent_node() makes
(same cache, same prompts) and so matches it exactly; it just also surfaces exec_error/
row_count, which the production node discards.

--loop on adds exactly one new thing on top of that: if execution fails, the failed
Cypher + the exact Neo4j error are sent back to the model on a brand-new, uncached
prompt (loop_common.build_repair_prompt) asking it to fix the query, capped at
--max-repairs. The FIRST generation's prompt/cache is never touched.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

from google.genai import types

import model.GraphAgent as ga
import loop_common as lc

AGENT_NAME = "graph"


def _repair_gen_fn(workspace_id: str, query: str, log: list):
    def _gen(failed_cypher: str, error_msg: str):
        prompt = lc.build_repair_prompt(workspace_id, query, failed_cypher, error_msg)
        response = ga._genai_client.models.generate_content(
            model=ga.MODEL_NAME,
            contents=[types.Content(role="user", parts=[types.Part(text=prompt)])],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        cypher = (response.text or "").replace("```cypher", "").replace("```", "").strip()
        log.append(f"Repair attempt generated new Cypher (uncached, full-price): {cypher[:120]}...")
        return cypher, ga._usage_dict(response.usage_metadata)
    return _gen


def run_query(workspace_id: str, query: str, use_repair: bool, max_repairs: int, log: list) -> dict:
    usage = lc.empty_usage()

    if not ga.GRAPH_DB:
        return {
            "final_answer": "Error: Graph database unavailable.", "cypher": "", "graph_data": "",
            "exec_error": "Graph database unavailable.", "row_count": 0, "usage": usage,
            "attempts": 0, "repair_trace": [], "outcome": "no_db",
        }

    try:
        wstate = ga._get_workspace_state(workspace_id)
    except Exception as e:
        return {
            "final_answer": "I don't know.", "cypher": "", "graph_data": "",
            "exec_error": f"Failed to fetch Neo4j schema: {e}", "row_count": 0, "usage": usage,
            "attempts": 0, "repair_trace": [], "outcome": "schema_fetch_failed",
        }

    _, dynamic_suffix = ga._split_cached_prompt(workspace_id, query, wstate["db_schema"])

    try:
        cypher, cypher_usage = ga._generate_cypher_cached(workspace_id, wstate, dynamic_suffix, log)
        usage["cypher"] = ga._usage_dict(cypher_usage)
    except Exception as e:
        return {
            "final_answer": "I don't know.", "cypher": "", "graph_data": "",
            "exec_error": f"Cypher generation failed: {e}", "row_count": 0, "usage": usage,
            "attempts": 0, "repair_trace": [], "outcome": "cypher_gen_failed",
        }

    def exec_fn(cy: str):
        return ga.GRAPH_DB.query(cy, params={"workspace_id": workspace_id})

    if use_repair:
        repair = lc.run_cypher_repair_loop(
            cypher, usage["cypher"], exec_fn, _repair_gen_fn(workspace_id, query, log), max_repairs=max_repairs,
        )
        usage["cypher"] = repair["cypher_usage"]
        cypher = repair["cypher"]
        rows = repair["rows"]
        exec_error = repair["exec_error"]
        attempts = repair["attempts"]
        repair_trace = repair["repair_trace"]
        outcome = repair["outcome"]
    else:
        try:
            rows = exec_fn(cypher)
            exec_error = ""
            outcome = "success"
        except Exception as e:
            rows = None
            exec_error = str(e)
            outcome = "failed_no_repair"
        attempts = 0
        repair_trace = []

    graph_data = str(rows) if rows else ""
    row_count = len(rows) if rows else 0

    if not graph_data:
        final_answer = "I don't know."
    else:
        prompt = ga._build_answer_prompt(graph_data, query)
        try:
            response = ga.llm.invoke(prompt)
            final_answer = ga._extract_text(response).strip()
            usage["answer"] = ga._usage_stage_from_langchain(response.usage_metadata)
        except Exception as e:
            final_answer = "I don't know."
            exec_error = exec_error or f"Answer generation failed: {e}"

    return {
        "final_answer": final_answer, "cypher": cypher, "graph_data": graph_data,
        "exec_error": exec_error, "row_count": row_count, "usage": usage,
        "attempts": attempts, "repair_trace": repair_trace, "outcome": outcome,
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

        print(f"[graph][run {run_idx}][{idx}/{len(cases)}] {query_id} | {question[:50]}...")

        log = []
        t0 = time.monotonic()
        result = run_query(args.workspace_id, question, args.loop == "on", args.max_repairs, log)
        latency = time.monotonic() - t0

        tp, tn, fp, fn = lc.check_answer(expected_claims, must_reject, result["final_answer"], tc.get("answer_type"))
        hit_cap = result["outcome"] == "cap_reached"
        escalated = lc.is_rejection(result["final_answer"])

        print(f"    -> TP:{tp} TN:{tn} FP:{fp} FN:{fn} | repair_attempts:{result['attempts']} "
              f"({result['outcome']}) | escalated:{escalated} | {latency:.2f}s")

        rows.append(lc.build_result(
            query_id=query_id, category=category, sub_category=sub_category,
            must_reject=must_reject, question=question, expected_claims=expected_claims,
            agent_answer=result["final_answer"], tp=tp, tn=tn, fp=fp, fn=fn,
            loop_iterations=result["attempts"], escalated=escalated, usage=result["usage"], latency_s=latency,
            cypher_query=result["cypher"], rows_returned=result["row_count"], exec_error=result["exec_error"],
            loop_trace={"outcome": result["outcome"], "repair_trace": result["repair_trace"]},
            run=run_idx, hit_iteration_cap=hit_cap,
        ))
    return rows


def main():
    parser = lc.build_arg_parser("GraphAgent standalone harness (Cypher self-repair loop vs baseline)")
    parser.add_argument("--max-repairs", type=int, default=3, help="Hard cap on repair attempts (loop on only)")
    args = parser.parse_args()

    if not ga.GRAPH_DB:
        print("Neo4j is not connected — GraphAgent cannot answer anything meaningfully. Aborting.")
        sys.exit(1)

    lc.print_leaked_list()
    cases = lc.load_ground_truth(args.ground_truth, args.n, args.exclude_leaked)
    if not cases:
        print("No test cases to run.")
        sys.exit(1)

    all_rows = []
    for run_idx in range(1, args.runs + 1):
        print(f"\n{'=' * 60}\nGRAPH AGENT — loop={args.loop} — RUN {run_idx}/{args.runs}\n{'=' * 60}")
        all_rows.extend(evaluate(cases, args, run_idx))

    df = lc.results_to_df(all_rows)
    xlsx_path = lc.output_path(AGENT_NAME, args.loop == "on", args.output)
    summary_df, _ = lc.write_report(df, xlsx_path)
    lc.print_summary(summary_df, f"GRAPH AGENT SUMMARY (loop={args.loop}, mean +/- std across {args.runs} run(s))")


if __name__ == "__main__":
    main()
