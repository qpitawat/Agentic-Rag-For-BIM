"""
Standalone VectorAgent harness: measures the agent WITH and WITHOUT a k-growth loop.

--loop off is a single call into the real model.VectorAgent.vector_agent_node() at a
fixed top_k — byte-for-byte the same code path as production, so it is the baseline.

--loop on grows top_k step by step, re-answering each time, and stops once the
(relevance-guarded) distinct-item count in the answer stops increasing — see
loop_common.run_kgrowth_loop() for the shared engine. VectorAgent.py itself is never
modified; the only piece replicated outside it is direct FAISS score access (see
loop_common.get_scored_docs()'s docstring for why vector_agent_node() cannot supply
that on its own).
"""
import sys
import time
import copy
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))

import model.VectorAgent as va
import loop_common as lc

AGENT_NAME = "vector"


def run_baseline(query: str, vector_path: str, top_k: int) -> tuple[dict, float]:
    """Exactly what production does: one vector_agent_node() call at a fixed top_k."""
    state = {"query": query, "vector_path": vector_path, "top_k": top_k, "log": []}
    t0 = time.monotonic()
    result = va.vector_agent_node(state)
    latency = time.monotonic() - t0
    return result, latency


def run_kgrowth(query: str, vector_path: str, top_k: int, step: int, k_max: int, cap: int):
    def get_answer_and_docs(k: int):
        state = {"query": query, "vector_path": vector_path, "top_k": k, "log": []}
        t0 = time.monotonic()
        result = va.vector_agent_node(state)
        latency = time.monotonic() - t0

        scored_docs = lc.get_scored_docs(va._get_vectorstore, vector_path, query, k)
        # The guard's own similarity_search_with_score() call issues a fresh
        # embed_query(), separate from the one vector_agent_node() already did
        # internally — that extra embedding cost is real and counted here, not
        # assumed free, per "cost must include the loop's extra calls".
        usage = copy.deepcopy(result["usage"])
        usage["embedding"]["prompt_tokens"] += lc.count_embedding_tokens(va.EMBEDDING_MODEL_NAME, query)

        return result["final_answer"], scored_docs, usage, latency, result

    # run_kgrowth_loop only threads back (answer, usage, latency) — capture the full
    # per-k `result` dict too (for vector_result / final row count) via a side list.
    calls = []

    def get_answer_and_docs_wrapped(k: int):
        answer, scored_docs, usage, latency, result = get_answer_and_docs(k)
        calls.append(result)
        return answer, scored_docs, usage, latency

    final_answer, agg_usage, total_latency, trace, iterations, stop_reason, escalated, hit_cap = (
        lc.run_kgrowth_loop(get_answer_and_docs_wrapped, top_k=top_k, step=step, k_max=k_max, cap=cap)
    )
    last_result = calls[-1] if calls else {"vector_result": ""}
    return final_answer, agg_usage, total_latency, trace, iterations, stop_reason, escalated, hit_cap, last_result


def _count_chunks(vector_result_text: str) -> int:
    return vector_result_text.count("Content: ") if vector_result_text else 0


def evaluate(cases: list, args, run_idx: int) -> list[lc.QueryResult]:
    rows = []
    for idx, tc in enumerate(cases, start=1):
        query_id = tc.get("query_id", f"Q-{idx}")
        category = tc.get("category", "Unknown")
        sub_category = tc.get("sub_category", "")
        question = tc.get("question", "")
        must_reject = tc.get("must_reject", False)
        expected_claims = tc.get("expected_claims", [])

        print(f"[vector][run {run_idx}][{idx}/{len(cases)}] {query_id} | {question[:50]}...")

        if args.loop == "off":
            result, latency = run_baseline(question, args.vector_path, args.top_k)
            final_answer = result["final_answer"]
            usage = result["usage"]
            trace = []
            iterations = 1
            stop_reason = "n/a (loop off)"
            escalated = lc.is_rejection(final_answer)
            hit_cap = False
            rows_returned = _count_chunks(result.get("vector_result", ""))
        else:
            (final_answer, usage, latency, trace, iterations, stop_reason,
             escalated, hit_cap, last_result) = run_kgrowth(
                question, args.vector_path, args.top_k, args.step, args.k_max, args.cap
            )
            rows_returned = _count_chunks(last_result.get("vector_result", ""))

        tp, tn, fp, fn = lc.check_answer(expected_claims, must_reject, final_answer, tc.get("answer_type"))

        print(f"    -> TP:{tp} TN:{tn} FP:{fp} FN:{fn} | iterations:{iterations} ({stop_reason}) "
              f"| escalated:{escalated} | {latency:.2f}s")

        rows.append(lc.build_result(
            query_id=query_id, category=category, sub_category=sub_category,
            must_reject=must_reject, question=question, expected_claims=expected_claims,
            agent_answer=final_answer, tp=tp, tn=tn, fp=fp, fn=fn,
            loop_iterations=iterations, escalated=escalated, usage=usage, latency_s=latency,
            rows_returned=rows_returned, loop_trace={"stop_reason": stop_reason, "steps": trace},
            run=run_idx, hit_iteration_cap=hit_cap,
        ))
    return rows


def main():
    parser = lc.build_arg_parser("VectorAgent standalone harness (k-growth loop vs baseline)")
    parser.add_argument("--top-k", type=int, default=va.DEFAULT_TOP_K, help="Starting/baseline top_k (default: 10, matches VectorAgent's default)")
    parser.add_argument("--step", type=int, default=10, help="k-growth step size (loop on only)")
    parser.add_argument("--k-max", type=int, default=50, help="Max k the loop will grow to")
    parser.add_argument("--cap", type=int, default=5, help="Hard iteration cap for the k-growth loop")
    args = parser.parse_args()

    lc.print_leaked_list()
    cases = lc.load_ground_truth(args.ground_truth, args.n, args.exclude_leaked)
    if not cases:
        print("No test cases to run.")
        sys.exit(1)

    all_rows = []
    for run_idx in range(1, args.runs + 1):
        print(f"\n{'=' * 60}\nVECTOR AGENT — loop={args.loop} — RUN {run_idx}/{args.runs}\n{'=' * 60}")
        all_rows.extend(evaluate(cases, args, run_idx))

    df = lc.results_to_df(all_rows)
    xlsx_path = lc.output_path(AGENT_NAME, args.loop == "on", args.output)
    summary_df, _ = lc.write_report(df, xlsx_path)
    lc.print_summary(summary_df, f"VECTOR AGENT SUMMARY (loop={args.loop}, mean +/- std across {args.runs} run(s))")


if __name__ == "__main__":
    main()
