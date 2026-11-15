import os
import sys
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()

_SRC_DIR = str(Path(__file__).resolve().parent.parent)
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from model.VectorAgent import vector_agent_node  # noqa: E402  (read-only import)
from model.GraphAgent import graph_agent_node  # noqa: E402  (read-only import)

DEFAULT_TOP_K = 50

# Signal (a): default confidence signal. See module docstring point 1.
_REFUSAL_PHRASES = ["i don't know", "none", "not found", "no data"]

# Signal (b): optional, OFF by default. UNVALIDATED threshold — chosen as a plausible
# starting point, not tuned against any labeled data. If enabling this, sweep it the
# same way k was swept before trusting a specific value.
ENABLE_SIMILARITY_SIGNAL = False
TOP_CHUNK_DISTANCE_THRESHOLD = 1.0  # FAISS L2 distance; LARGER than this = "not confident"

EMBEDDING_MODEL_NAME = "models/gemini-embedding-2"  # must match VectorAgent.py's constant
_embedding = GoogleGenerativeAIEmbeddings(model=EMBEDDING_MODEL_NAME, google_api_key=os.getenv("Gemini_key"))
_vectorstore_cache: dict = {}


def _is_refusal(answer: str) -> bool:
    answer_lower = (answer or "").lower()
    return any(phrase in answer_lower for phrase in _REFUSAL_PHRASES)


def _get_vectorstore(vector_path: str):
    if vector_path not in _vectorstore_cache:
        _vectorstore_cache[vector_path] = FAISS.load_local(
            vector_path, _embedding, allow_dangerous_deserialization=True
        )
    return _vectorstore_cache[vector_path]


def _get_top_chunk_distance(vector_path: str, query: str, k: int) -> float | None:
    """L2 distance of the closest retrieved chunk, or None if retrieval itself failed
    (caller treats that as 'signal unavailable', not as 'not confident')."""
    vdb = _get_vectorstore(vector_path)
    results = vdb.similarity_search_with_score(query, k=k)
    if not results:
        return None
    return float(results[0][1])


def _empty_usage_stage() -> dict:
    return {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}


def _merge_usage(a: dict | None, b: dict | None) -> dict:
    a = a or {}
    b = b or {}
    merged = {"embedding": {"prompt_tokens": 0}, "cypher": _empty_usage_stage(), "answer": _empty_usage_stage()}
    merged["embedding"]["prompt_tokens"] = (
        a.get("embedding", {}).get("prompt_tokens", 0) + b.get("embedding", {}).get("prompt_tokens", 0)
    )
    for stage in ("cypher", "answer"):
        a_stage = a.get(stage, {})
        b_stage = b.get(stage, {})
        for k in merged[stage]:
            merged[stage][k] = (a_stage.get(k, 0) or 0) + (b_stage.get(k, 0) or 0)
    return merged


def _merge_timing(a: dict | None, b: dict | None) -> dict:
    a = a or {}
    b = b or {}
    return {
        "retrieval_s": (a.get("retrieval_s", 0.0) or 0.0) + (b.get("retrieval_s", 0.0) or 0.0),
        "graph_s": (a.get("graph_s", 0.0) or 0.0) + (b.get("graph_s", 0.0) or 0.0),
        "synthesis_s": (a.get("synthesis_s", 0.0) or 0.0) + (b.get("synthesis_s", 0.0) or 0.0),
        "total_s": 0.0,  # overwritten by the caller with a real wall-clock measurement
    }


def graph_fallback_router_node(state: dict) -> dict:
    log = state.get("log", [])
    start_total = time.monotonic()

    vec_state = dict(state)
    vec_state["top_k"] = state.get("top_k", DEFAULT_TOP_K)
    vec_state["log"] = []
    vec_result = vector_agent_node(vec_state)
    log.extend(vec_result.get("log", []))

    not_confident_reasons = []
    if _is_refusal(vec_result.get("final_answer", "")):
        not_confident_reasons.append("refusal")

    if ENABLE_SIMILARITY_SIGNAL:
        try:
            top_distance = _get_top_chunk_distance(
                state.get("vector_path", ""), state.get("query", ""), vec_state["top_k"]
            )
            if top_distance is not None and top_distance > TOP_CHUNK_DISTANCE_THRESHOLD:
                not_confident_reasons.append(f"low_similarity(distance={top_distance:.3f})")
        except Exception as e:
            log.append(f"Router: similarity signal failed, ignoring signal (b) for this query: {e}")

    if not not_confident_reasons:
        log.append("Router: escalated=False, answered_by=vector")
        result = dict(vec_result)
        timing = dict(vec_result.get("timing") or {})
        timing["total_s"] = time.monotonic() - start_total
        result["timing"] = timing
        result["log"] = log
        return result

    log.append(f"Router: not confident ({', '.join(not_confident_reasons)}), escalating to graph")

    graph_state = dict(state)
    graph_state["log"] = []
    graph_result = graph_agent_node(graph_state)
    log.extend(graph_result.get("log", []))
    log.append("Router: escalated=True, answered_by=graph")

    combined_usage = _merge_usage(vec_result.get("usage"), graph_result.get("usage"))
    combined_timing = _merge_timing(vec_result.get("timing"), graph_result.get("timing"))
    combined_timing["total_s"] = time.monotonic() - start_total
    total_tokens = (vec_result.get("total_tokens", 0) or 0) + (graph_result.get("total_tokens", 0) or 0)

    return {
        "final_answer": graph_result.get("final_answer", ""),
        "vector_result": vec_result.get("vector_result", ""),
        "graph_result": graph_result.get("graph_result", ""),
        "cypher_query": graph_result.get("cypher_query", ""),
        "usage": combined_usage,
        "timing": combined_timing,
        "total_tokens": total_tokens,
        "log": log,
    }
