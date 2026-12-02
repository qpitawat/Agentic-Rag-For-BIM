import os
import sys
import time
from typing import Literal
from pathlib import Path

from pydantic import BaseModel, Field
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

_src_dir = str(Path(__file__).parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

llm_judge = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
    google_api_key=os.getenv("Gemini_key"),
)

_CONTEXT_LIMIT = 600  # chars shown to judge from each raw result


class JudgeOutput(BaseModel):
    verdict: Literal["PASS", "PARTIAL", "RETRIEVAL_MISS", "HALLUCINATION"] = Field(
        description=(
            "PASS: answer is complete and grounded in retrieved data. "
            "PARTIAL: correct but misses part of the query. "
            "RETRIEVAL_MISS: retrieval returned nothing useful. "
            "HALLUCINATION: answer claims facts absent from retrieved context."
        )
    )
    reasoning: str = Field(
        description="One or two sentences explaining why this verdict was chosen."
    )
    retry_hint: str = Field(
        description=(
            "Concrete suggestion for the next attempt: e.g. 'switch route to both', "
            "'search for refrigerant_type property', 'query correct — no retry needed'."
        )
    )


def _trim(text: str, limit: int = _CONTEXT_LIMIT) -> str:
    if not text:
        return "(empty)"
    return text[:limit] + ("..." if len(text) > limit else "")


def _build_judge_prompt(query: str, route: str, cypher: str,
                         graph_result: str, vector_result: str, answer: str) -> str:
    return f"""You are a Quality Judge for a BIM AI retrieval system.
Classify the answer with exactly one of four verdicts.

=== USER QUERY ===
{query}

=== WHAT THE AGENTS DID ===
Route used      : {route}
Cypher generated: {_trim(cypher)}
Graph DB result : {_trim(graph_result)}
Vector result   : {_trim(vector_result)}

=== FINAL ANSWER GIVEN TO USER ===
{answer}

=== VERDICT DEFINITIONS ===
RETRIEVAL_MISS  — BOTH the Graph DB result AND Vector result are completely empty, irrelevant, or errors. If one source fails but the other successfully returns data, DO NOT use this verdict.

HALLUCINATION   — Answer states specific facts (names, numbers, floor, brand, IDs) that are NOT present in EITHER the Graph DB result OR the Vector result.
                  CRITICAL: Even if the Graph DB result shows an "execution error", if the facts exist in the Vector result, IT IS STRICTLY NOT A HALLUCINATION. Do not let an error in one source invalidate the data from the other.

PARTIAL         — Answer is factually grounded in the provided context, but does not address all aspects of the user query.

PASS            — Answer is complete, accurate, and every claim is strictly backed by either the Graph DB or Vector result above.

Be strict about HALLUCINATION — only flag it when the answer mentions a specific fact absent from BOTH contexts, not mere vagueness or hedging.
"""


def judge_agent_node(state: dict) -> dict:
    """
    Evaluate answer quality using intermediate retrieval context.
    Returns judge_verdict, reasoning, retry_hint, and increments iterations.
    """
    structured_llm = llm_judge.with_structured_output(JudgeOutput)

    query         = state.get("query", "")
    answer        = state.get("final_answer", "")
    route         = state.get("route", "unknown")
    cypher        = state.get("cypher_query", "(none)")
    graph_result  = state.get("graph_result", "")
    vector_result = state.get("vector_result", "")
    iterations    = state.get("iterations", 0)
    workspace_id  = state.get("workspace_id", "")

    print(
        "Judge evaluating — iteration=%d  workspace=%s  route=%s  answer_chars=%d"
        % (iterations, workspace_id, route, len(answer))
    )

    prompt = _build_judge_prompt(query, route, cypher, graph_result, vector_result, answer)

    t0 = time.monotonic()
    decision = structured_llm.invoke(prompt)
    judge_sec = time.monotonic() - t0

    new_iteration = iterations + 1
    log = state.get("log", [])

    print(
        "Judge verdict=%s  iteration=%d  (%.2fs)"
        % (decision.verdict, new_iteration, judge_sec)
    )
    if decision.verdict != "PASS":
        print("  reasoning : %s" % (decision.reasoning,))
        print("  retry_hint: %s" % (decision.retry_hint,))

    log.append(
        f"Judge [{decision.verdict}] iter={new_iteration} | "
        f"{decision.reasoning[:100]} | hint: {decision.retry_hint[:80]}"
    )

    return {
        "judge_verdict":   decision.verdict,
        "judge_status":    "PASS" if decision.verdict == "PASS" else "RETRY",  # backward compat
        "judge_reasoning": decision.reasoning,
        "retry_hint":      decision.retry_hint,
        "feedback":        decision.retry_hint,   # backward compat
        "iterations":      new_iteration,
        "log":             log,
    }
