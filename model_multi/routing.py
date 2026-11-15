"""
Routing สำหรับ model_multi — เลือกว่า agent ไหนใน 3 ตัวจะตอบ (ไม่ใช่ agent ตัวที่ 4: ไม่มีการค้นหรือตอบเอง)
ตรรกะเดียวกับ router/ ของชุดอาคารเดียว แต่เรียก agent ใน model_multi

  route_fallback: Vector ก่อน ถ้าปฏิเสธจึงส่งต่อ Graph (router/graph_fallback_router.py)
  route_llm:      LLM จำแนกคำถามเป็น vector / hybrid (router/llm_router.py)
  route_keyword:  กฎคำสำคัญเลือก vector / hybrid (router/keyword_router.py)

ทุกแบบคืน result["route"] = {"strategy", "chosen", "escalated"} เพื่อตรวจย้อนได้ว่าข้อนั้นถูกส่งไปไหน
"""

import sys
import time
from pathlib import Path

_src_dir = str(Path(__file__).parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from model_multi.GraphAgent import graph_agent_node  # noqa: E402
from model_multi.HybridAgent import hybrid_agent_node  # noqa: E402
from model_multi.VectorAgent import vector_agent_node  # noqa: E402
from router import keyword_router, llm_router  # noqa: E402

_REFUSAL_PHRASES = ["i don't know", "none", "not found", "no data"]  # เท่ากับ router/graph_fallback_router.py
_NODES = {"vector": vector_agent_node, "hybrid": hybrid_agent_node}


def _is_refusal(answer: str) -> bool:
    answer_lower = (answer or "").lower()
    return any(phrase in answer_lower for phrase in _REFUSAL_PHRASES)


def _add_usage(a: dict, b: dict) -> dict:
    out = {"embedding": {"prompt_tokens": a.get("embedding", {}).get("prompt_tokens", 0) + b.get("embedding", {}).get("prompt_tokens", 0)}}
    for stage in ("cypher", "answer"):
        keys = set(a.get(stage, {})) | set(b.get(stage, {}))
        out[stage] = {k: (a.get(stage, {}).get(k, 0) or 0) + (b.get(stage, {}).get(k, 0) or 0) for k in keys}
    return out


def _add_timing(a: dict, b: dict) -> dict:
    return {k: (a.get(k, 0.0) or 0.0) + (b.get(k, 0.0) or 0.0) for k in ("retrieval_s", "graph_s", "synthesis_s")}


def route_fallback_node(state: dict) -> dict:
    t0 = time.monotonic()
    log = state.get("log", [])
    vec = vector_agent_node({**state, "log": []})
    log.extend(vec.get("log", []))
    if not _is_refusal(vec.get("final_answer", "")) and not str(vec.get("final_answer", "")).startswith("Error"):
        timing = {**_add_timing(vec.get("timing") or {}, {}), "total_s": time.monotonic() - t0}
        return {**vec, "timing": timing, "log": log,
                "route": {"strategy": "fallback", "chosen": "vector", "escalated": False}}
    gr = graph_agent_node({**state, "log": []})
    log.extend(gr.get("log", []))
    timing = {**_add_timing(vec.get("timing") or {}, gr.get("timing") or {}), "total_s": time.monotonic() - t0}
    return {**gr, "vector_result": vec.get("vector_result", ""), "retrieved": vec.get("retrieved", []),
            "vector_answer_before_escalation": vec.get("final_answer", ""),
            "usage": _add_usage(vec.get("usage") or {}, gr.get("usage") or {}), "timing": timing,
            "total_tokens": (vec.get("total_tokens", 0) or 0) + (gr.get("total_tokens", 0) or 0), "log": log,
            "route": {"strategy": "fallback", "chosen": "graph", "escalated": True}}


def route_llm_node(state: dict) -> dict:
    t0 = time.monotonic()
    label, router_usage = llm_router.classify(state.get("query", ""))
    r = _NODES[label](state)
    usage = _add_usage(r.get("usage") or {}, {"answer": router_usage})
    timing = {**_add_timing(r.get("timing") or {}, {}), "total_s": time.monotonic() - t0}
    return {**r, "usage": usage, "timing": timing, "total_tokens": (r.get("total_tokens", 0) or 0) + router_usage["total_tokens"],
            "route": {"strategy": "llm", "chosen": label, "escalated": False}}


def route_keyword_node(state: dict) -> dict:
    label = keyword_router.route(state.get("query", ""))
    return {**_NODES[label](state), "route": {"strategy": "keyword", "chosen": label, "escalated": False}}
