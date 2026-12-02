"""
ทดสอบหลายอาคาร (model_multi) — แยกจาก evaluator.py ของการทดสอบอาคารเดียว

  python evaluator_multi.py --questions Data/QuestionSets/<ชุด>/questions.json --name <ชื่อรอบ> \\
      --strategies vector,graph,hybrid,route_fallback,route_llm,route_keyword

ผลอยู่ใน Results/multi/<ชื่อรอบ>/
  results.xlsx   สรุปต่อวิธี, แยกประเภท, เทียบรายข้อ, รายละเอียดทุกข้อ
  trace.jsonl    ต่อข้อต่อวิธี: คำตอบ, ผลราย item, Cypher, แถวดิบจาก graph, chunk ที่ค้นเจอ (global_id), เส้นทาง routing
                 เขียนทีละข้อ รันต่อจากเดิมได้ถ้าหยุดกลางทาง
  manifest.json  commit, SHA256 ของชุดคำถาม/ข้อมูล/โค้ด agent, ขนาด vector store

คำนวณ metric ใหม่จาก trace เดิมโดยไม่รัน agent (ได้ results_metrics.xlsx ไม่ทับ results.xlsx):
  python evaluator_multi.py --questions <ชุด>/questions.json --name <ชื่อรอบ> --summarize-only

ให้คะแนนใหม่จาก trace เดิมด้วย grader ปัจจุบัน โดยไม่รัน agent และไม่แก้ trace.jsonl:
  python evaluator_multi.py --questions <ชุด>/questions.json --name <ชื่อรอบ> --regrade
  ได้ trace_regrade_<เวอร์ชัน>.jsonl และ results_regrade_<เวอร์ชัน>.xlsx

ไม่ import evaluator.py และไม่บันทึกลง mlflow.db เดิม — สูตรสรุปผลและค่าใช้จ่ายคัดลอกมาจาก evaluator.py เพื่อให้เทียบกันได้
"""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import re
from collections import Counter
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from eval_common import answer_metrics, check_items_llm, fully_correct_mask, GRADER_MODEL, ITEMS_GRADER_VERSION  # noqa: E402
from model_multi import campus  # noqa: E402
from model_multi.GraphAgent import graph_agent_node  # noqa: E402
from model_multi.HybridAgent import hybrid_agent_node  # noqa: E402
from model_multi.VectorAgent import vector_agent_node  # noqa: E402
from model_multi.routing import route_fallback_node, route_keyword_node, route_llm_node  # noqa: E402
from model_multi import HybridAgent as _hybrid_mod, VectorAgent as _vector_mod  # noqa: E402

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC / "src"))
NODES = {"vector": vector_agent_node, "graph": graph_agent_node, "hybrid": hybrid_agent_node,
         "route_fallback": route_fallback_node, "route_llm": route_llm_node, "route_keyword": route_keyword_node}
NEEDS_VECTOR = {"vector", "hybrid", "route_fallback", "route_llm", "route_keyword"}


# Gemini 2.5 Flash pricing, USD per token — VERIFY against https://ai.google.dev/pricing
# before trusting any cost figure derived from these; rates change and vary by tier.
PRICE_INPUT_PER_TOKEN = 0.30 / 1_000_000
PRICE_CACHED_INPUT_PER_TOKEN = 0.03 / 1_000_000
PRICE_OUTPUT_PER_TOKEN = 2.50 / 1_000_000
# gemini-embedding-001 standard-tier pricing per ai.google.dev/gemini-api/docs/pricing
# (checked 2026-07-23): $0.15 / 1M input tokens. LOUD CAVEAT: this codebase actually
# calls the model "models/gemini-embedding-2" (see model/VectorAgent.py), which is NOT
# the same model id as the pricing page's "gemini-embedding-001" — this constant
# ASSUMES they're priced the same. VERIFY against current pricing before trusting any
# embedding cost figure; if the assumption is wrong, every embedding-cost number below
# is wrong by whatever the real ratio is.
PRICE_EMBEDDING_PER_TOKEN = 0.15 / 1_000_000

_EMPTY_USAGE_STAGE = {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}


def compute_cost_fields(usage: dict) -> dict:
    """Break usage['cypher']/['answer'] into full-price vs cache-discounted vs output
    tokens (mirrors graph_cache_test.py's accounting) and price everything, including
    embedding tokens, which the old total_tokens-only contract silently dropped."""
    emb = usage.get("embedding", {}).get("prompt_tokens", 0)
    cy = usage.get("cypher", _EMPTY_USAGE_STAGE)
    an = usage.get("answer", _EMPTY_USAGE_STAGE)

    cypher_full = max(cy["prompt_tokens"] - cy["cached_tokens"], 0)
    cypher_cached = cy["cached_tokens"]
    cypher_output = cy["candidates_tokens"] + cy["thoughts_tokens"]

    answer_full = max(an["prompt_tokens"] - an["cached_tokens"], 0)
    answer_cached = an["cached_tokens"]
    answer_output = an["candidates_tokens"] + an["thoughts_tokens"]

    cost = (
        (cypher_full + answer_full) * PRICE_INPUT_PER_TOKEN
        + (cypher_cached + answer_cached) * PRICE_CACHED_INPUT_PER_TOKEN
        + (cypher_output + answer_output) * PRICE_OUTPUT_PER_TOKEN
        + emb * PRICE_EMBEDDING_PER_TOKEN
    )

    return {
        "Embedding Tokens": emb,
        "Cypher Full-Price Tokens": cypher_full,
        "Cypher Cached Tokens": cypher_cached,
        "Cypher Output Tokens": cypher_output,
        "Answer Full-Price Tokens": answer_full,
        "Answer Cached Tokens": answer_cached,
        "Answer Output Tokens": answer_output,
        "Cost (USD)": cost,
    }


def summarize_group(g: pd.DataFrame) -> dict:
    """All headline metrics for one (agent, run[, category]) slice of results. Used
    both for the overall Summary sheet and the Category Breakdown sheet, aggregated
    across runs afterward — see build_summary()/build_category_breakdown()."""
    total_tp, total_tn = int(g["TP"].sum()), int(g["TN"].sum())
    total_fn = int(g["FN"].sum())
    fp_negative = int(g.loc[g["Must Reject"], "FP"].sum())
    fp_positive = int(g.loc[~g["Must Reject"], "FP"].sum())
    total_fp = fp_negative + fp_positive

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    total_items = total_tp + total_tn + total_fp + total_fn
    accuracy = (total_tp + total_tn) / total_items if total_items else 0.0

    # Specificity, two ways — the single-formula version conflates "correctly rejected
    # a must_reject query" with "answered a positive query but got it completely
    # wrong" because both land in the same FP bucket. "All FP" is kept only for
    # continuity with earlier numbers; "Negatives only" is the statistically correct
    # definition (restricted to the must_reject subset, where TN also lives).
    specificity_all_fp = total_tn / (total_tn + total_fp) if (total_tn + total_fp) else 0.0
    specificity_neg_only = total_tn / (total_tn + fp_negative) if (total_tn + fp_negative) else 0.0

    n_correct = int(fully_correct_mask(g).sum())
    total_tokens = int(g["Total Tokens"].sum())
    total_cost = float(g["Cost (USD)"].sum())

    return {
        "Queries": len(g),
        "TP": total_tp, "TN": total_tn, "FP": total_fp, "FN": total_fn,
        "FP (Negative rows)": fp_negative, "FP (Positive rows)": fp_positive,
        "Precision": precision, "Recall": recall, "F1": f1, "Accuracy": accuracy,
        # สูตรเดิม เก็บไว้เทียบกับผลเก่าเท่านั้น ตัวเลขนี้ปน TN ของ item ที่แนบท้ายคำถามปกติ — ใช้ Refusal Accuracy แทน
        "Specificity legacy (TN/(TN+all FP))": specificity_all_fp,
        "Specificity legacy (TN/(TN+FP on must-reject rows))": specificity_neg_only,
        **answer_metrics(g),
        "Total Tokens": total_tokens,
        "Total Cost (USD)": total_cost,
        "Avg Tokens/Query": total_tokens / len(g) if len(g) else 0.0,
        "Avg Cost/Query (USD)": total_cost / len(g) if len(g) else 0.0,
        "Fully Correct Queries": n_correct,
        "Tokens per Correct Answer": total_tokens / n_correct if n_correct else None,
        "Cost per Correct Answer (USD)": total_cost / n_correct if n_correct else None,
        "Avg Retrieval Latency (s)": g["Retrieval Latency (s)"].mean(),
        "Avg Graph Latency (s)": g["Graph Latency (s)"].mean(),
        "Avg Synthesis Latency (s)": g["Synthesis Latency (s)"].mean(),
        "Avg Total Latency (s)": g["Total Latency (s)"].mean(),
    }


def _aggregate_mean_std(per_run_df: pd.DataFrame, group_cols: list) -> pd.DataFrame:
    """Given one summary row per (group_cols..., Run), aggregate to one row per
    group_cols with {metric}_mean / {metric}_std across the Runs column. std is NaN
    when there's only one run — pandas' default ddof=1 gives this for free, which
    correctly communicates 'not enough runs to estimate variance' rather than a
    misleading 0.0."""
    metric_cols = [c for c in per_run_df.columns if c not in group_cols and c != "Run"]
    rows = []
    for keys, g in per_run_df.groupby(group_cols):
        keys = keys if isinstance(keys, tuple) else (keys,)
        row = dict(zip(group_cols, keys))
        row["Runs"] = len(g)
        for c in metric_cols:
            row[f"{c}_mean"] = g[c].mean()
            row[f"{c}_std"] = g[c].std()
        rows.append(row)
    return pd.DataFrame(rows)


def build_runs_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (agent, run), g in df.groupby(["Agent", "Run"]):
        row = summarize_group(g)
        row["Agent"] = agent
        row["Run"] = run
        rows.append(row)
    return pd.DataFrame(rows)


def build_summary(runs_summary_df: pd.DataFrame) -> pd.DataFrame:
    """The system is nondeterministic even at temperature 0 (generated Cypher differs
    ~90% between identical runs), so a single run's numbers aren't trustworthy on
    their own — every metric here is a mean ± std across --runs full passes."""
    return _aggregate_mean_std(runs_summary_df, ["Agent"])


def build_category_breakdown(df: pd.DataFrame) -> pd.DataFrame:
    per_run_rows = []
    for (agent, category, sub_category, run), g in df.groupby(["Agent", "Category", "Sub Category", "Run"]):
        row = summarize_group(g)
        row.update({"Agent": agent, "Category": category, "Sub Category": sub_category, "Run": run})
        per_run_rows.append(row)
    per_run_df = pd.DataFrame(per_run_rows)
    return _aggregate_mean_std(per_run_df, ["Agent", "Category", "Sub Category"])


def build_comparison(df: pd.DataFrame, agents: list) -> pd.DataFrame:
    """One row per query_id, per-agent columns (fully-correct rate across runs, mean
    TP/FN/FP, mean tokens/cost/latency) — designed to show which queries the cheap
    Vector agent already answers correctly vs which genuinely need Graph or Hybrid, to
    inform a routing strategy."""
    per_query_agent_rows = []
    for (agent, qid), g in df.groupby(["Agent", "Query ID"]):
        per_query_agent_rows.append({
            "Agent": agent, "Query ID": qid,
            "Category": g["Category"].iloc[0], "Sub Category": g["Sub Category"].iloc[0],
            "Query": g["Query"].iloc[0], "Must Reject": bool(g["Must Reject"].iloc[0]),
            "FullyCorrectRate": fully_correct_mask(g).mean(),
            "TP": g["TP"].mean(), "FN": g["FN"].mean(), "FP": g["FP"].mean(),
            "Tokens": g["Total Tokens"].mean(), "Cost": g["Cost (USD)"].mean(),
            "Latency_s": g["Total Latency (s)"].mean(),
        })
    pq_df = pd.DataFrame(per_query_agent_rows)
    if pq_df.empty:
        return pq_df

    base = pq_df[["Query ID", "Category", "Sub Category", "Query", "Must Reject"]].drop_duplicates("Query ID")
    comparison_df = base.set_index("Query ID")

    metric_cols = ["FullyCorrectRate", "TP", "FN", "FP", "Tokens", "Cost", "Latency_s"]
    for agent in agents:
        sub = pq_df[pq_df["Agent"] == agent].set_index("Query ID")
        for m in metric_cols:
            comparison_df[f"{agent}_{m}"] = sub[m]

    return comparison_df.reset_index()


def build_slice(df: pd.DataFrame, col: str, label: str) -> pd.DataFrame:
    """1 แถวต่อ (วิธี, ค่าของ col) — ใช้แยกตามประเภทคำถามและตามอาคาร"""
    rows = []
    for (agent, key), g in df.groupby(["Agent", col]):
        rows.append({"Agent": agent, label: key, "Fully Correct %": fully_correct_mask(g).mean(), **summarize_group(g)})
    return pd.DataFrame(rows)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest(args, questions_path: Path) -> dict:
    from bim_rag.question_gen.common import BUILDINGS
    git = lambda *a: subprocess.run(["git", *a], capture_output=True, text=True, cwd=SRC).stdout.strip()  # noqa: E731
    import vector_campus
    cm = vector_campus.load_manifest(campus.CAMPUS_VECTOR_PATH)
    data = {}
    for ws, b in BUILDINGS.items():
        data[ws] = {"name": b["name"], "excel_sha256": sha256(b["excel"]), "json_sha256": sha256(b["json"]),
                    "vector_store": cm["workspaces"].get(ws)}  # ช่วง id ใน store รวม + store ต้นทาง + sha ต้นทาง
    return {
        "campus_vector_store": {"path": str(campus.CAMPUS_VECTOR_PATH), "index_sha256": cm.get("index_sha256"),
                                "ntotal": cm.get("ntotal"), "created_at": cm.get("created_at")},
        "search_workspaces": args.search_workspaces.split(",") if args.search_workspaces else "ตาม workspace_ids ของแต่ละข้อ",
        "created": datetime.now().isoformat(timespec="seconds"), "git_commit": git("rev-parse", "HEAD"),
        "git_uncommitted_files": git("status", "--short").splitlines(),
        "strategies": args.strategies.split(","), "questions": str(questions_path), "questions_sha256": sha256(questions_path),
        "grader": GRADER_MODEL, "grader_version": ITEMS_GRADER_VERSION, "buildings": data,
        "top_k_requested": args.top_k,
        "top_k_effective": {"vector": args.top_k if args.top_k is not None else _vector_mod.DEFAULT_TOP_K,
                            "hybrid": args.top_k if args.top_k is not None else _hybrid_mod.DEFAULT_TOP_K},
        "agent_code_sha256": {p.name: sha256(p) for p in sorted((SRC / "model_multi").glob("*.py"))},
    }


def effective_top_k(strategy: str, route: dict | None, top_k: int | None) -> int | None:
    """k ที่ฝั่ง vector ใช้จริงในข้อนั้น (None = ไม่ได้ค้น vector) · routing ส่ง state ทั้งก้อนต่อให้ agent จึงได้ top_k เดียวกัน"""
    chosen = (route or {}).get("chosen")
    if strategy == "graph":
        return None
    if strategy == "hybrid" or (strategy in ("route_llm", "route_keyword") and chosen == "hybrid"):
        return top_k if top_k is not None else _hybrid_mod.DEFAULT_TOP_K
    return top_k if top_k is not None else _vector_mod.DEFAULT_TOP_K  # vector, route_* -> vector, fallback (vector รันก่อนเสมอ)


_UNWIND_LITERAL = re.compile(r"UNWIND\s*\[([^\]]*)\]\s*AS\s+ws\b", re.I)
_WS_LITERAL = re.compile(r"workspace_id\s*(?:=|IN)\s*\[?\s*'([^']+)'", re.I)


def cypher_workspace_use(cypher: str) -> dict:
    """Cypher ใช้ $workspace_ids หรือฝังรายชื่ออาคารเอง (ฝังเอง = ค้นแค่อาคารที่ฝังไว้ ไม่มีอะไรเตือน)"""
    if not cypher:
        return {"has_cypher": False, "uses_param": None, "literal_ws": []}
    lit = sorted({w.strip().strip("'\"") for m in _UNWIND_LITERAL.findall(cypher) for w in m.split(",") if w.strip()}
                 | set(_WS_LITERAL.findall(cypher)))
    return {"has_cypher": True, "uses_param": "$workspace_ids" in cypher, "literal_ws": lit}


def retrieval_stats(retrieved: list, target_ws: list, searched_ws: list) -> dict:
    """chunk ที่ได้ต่ออาคาร + อาคารเป้าหมายที่ได้ 0 chunk (ถูกอาคารอื่นเบียดออกจาก top-k)"""
    per = Counter(r.get("workspace") for r in retrieved or [])
    return {"chunks_per_workspace": {w: per.get(w, 0) for w in searched_ws},
            "target_chunks": sum(per.get(w, 0) for w in target_ws),
            "target_ws_zero_chunks": [w for w in target_ws if w in searched_ws and per.get(w, 0) == 0] if retrieved else []}


def run_one(strategy: str, tc: dict, top_k: int | None = None, search_ws: list | None = None) -> dict:
    """search_ws = อาคารที่ส่งให้ agent ค้น (ไม่ระบุ = workspace_ids ของข้อ) · การให้คะแนนใช้เฉลยของข้อเหมือนเดิม"""
    query, items = tc["question"], tc["items"]
    searched = list(search_ws) if search_ws else list(tc["workspace_ids"])
    state = {"query": query, "workspace_ids": searched, "log": []}
    if top_k is not None:  # ไม่ระบุ = ไม่ใส่ใน state = ค่าเริ่มต้นของแต่ละ agent (พฤติกรรมเดิม)
        state["top_k"] = top_k
    t0 = time.monotonic()
    try:
        result = NODES[strategy](state)
    except Exception as e:  # noqa: BLE001 — ข้อเดียวล้มต้องไม่ทำให้ทั้งรอบล้ม แต่ต้องเห็นใน trace
        result = {"final_answer": f"Error: {e}", "log": [str(e)]}
    latency = time.monotonic() - t0
    answer = result.get("final_answer", "")
    ir = check_items_llm(query, items, answer, tc.get("list_answer", False))
    usage = result.get("usage") or {"embedding": {"prompt_tokens": 0}}
    empty = {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}
    usage = {"embedding": usage.get("embedding", {"prompt_tokens": 0}), "cypher": usage.get("cypher") or empty, "answer": usage.get("answer") or empty}
    timing = result.get("timing") or {}
    return {
        "strategy": strategy, "query_id": tc["query_id"], "type": tc["type"], "template": tc["provenance"]["template"],
        "pair_of": tc.get("pair_of"), "no_answer_source": tc.get("no_answer_source"),
        "params": tc["params"], "workspace_ids": tc["workspace_ids"], "question": query, "must_reject": tc["must_reject"],
        "items": items, "answer": answer, "item_outcomes": ir["outcomes"],
        "item_verdicts": {k: v["verdict"] for k, v in ir["grade"]["items"].items()}, "grader_version": ITEMS_GRADER_VERSION,
        "TP": ir["TP"], "TN": ir["TN"], "FP": ir["FP"], "FN": ir["FN"],
        "FP_fabricated": ir["FP_fabricated"], "FP_wrong": ir["FP_wrong"], "FP_extra": ir["FP_extra"],
        "extra_values": ir["grade"].get("extra_values_code") or ir["grade"].get("extra_values") or [],
        "grader_note": ir["grade"].get("note", ""),
        "route": result.get("route"), "vector_answer_before_escalation": result.get("vector_answer_before_escalation"),
        "cypher": result.get("cypher_query", ""), "graph_rows": result.get("graph_result", ""),
        "retrieved": result.get("retrieved", []), "vector_context": result.get("vector_result", ""),
        "search_workspace_ids": searched, "domain": tc.get("domain"),
        **retrieval_stats(result.get("retrieved", []), tc["workspace_ids"], searched),
        "cypher_workspace_use": cypher_workspace_use(result.get("cypher_query", "")),
        "log": result.get("log", []), "usage": usage, "timing": timing, "latency_s": latency,
        "total_tokens": result.get("total_tokens", 0),
        "top_k_requested": top_k, "top_k_effective": effective_top_k(strategy, result.get("route"), top_k),
    }


def regrade_trace(t: dict, case: dict) -> dict:
    """ให้คะแนนคำตอบเดิมใหม่ ไม่เรียก agent"""
    ir = check_items_llm(t["question"], t["items"], t["answer"], case.get("list_answer", False))
    return {**t, "item_outcomes": ir["outcomes"], "item_verdicts": {k: v["verdict"] for k, v in ir["grade"]["items"].items()},
            "grader_version": ITEMS_GRADER_VERSION, "TP": ir["TP"], "TN": ir["TN"], "FP": ir["FP"], "FN": ir["FN"],
            "FP_fabricated": ir["FP_fabricated"], "FP_wrong": ir["FP_wrong"], "FP_extra": ir["FP_extra"],
            "extra_values": ir["grade"].get("extra_values_code") or ir["grade"].get("extra_values") or [],
            "grader_note": ir["grade"].get("note", "")}


def to_row(t: dict, case: dict | None = None) -> dict:
    """case = ข้อนั้นในชุดคำถาม ใช้เติม field ที่ trace เก่ายังไม่มี"""
    timing = t["timing"]
    case = case or {}
    return {
        "Agent": t["strategy"], "Run": 1, "Query ID": t["query_id"], "Category": t["template"], "Sub Category": t["type"],
        "Building": t["workspace_ids"][0] if len(t["workspace_ids"]) == 1 else "cross",
        "Pair Of": t.get("pair_of", case.get("pair_of")), "No-Answer Source": t.get("no_answer_source", case.get("no_answer_source")),
        "Query": t["question"], "Must Reject": t["must_reject"], "Top K": t.get("top_k_effective"),
        "Answer Key": "; ".join(f"{i['id']}:{i.get('value', 'NOT IN DATA')}" for i in t["items"]),
        "Agent Answer": t["answer"], "Item Outcomes": json.dumps(t["item_outcomes"]),
        "TP": t["TP"], "TN": t["TN"], "FP": t["FP"], "FN": t["FN"], "Confusion Total": len(t["items"]),
        "FP (fabricated)": t["FP_fabricated"], "FP (wrong)": t["FP_wrong"], "FP (extra)": t["FP_extra"],
        "Extra Values": "; ".join(map(str, t["extra_values"])), "Grader Note": t["grader_note"],
        "Routed To": (t["route"] or {}).get("chosen", ""), "Escalated": (t["route"] or {}).get("escalated", ""),
        "Retrieved Chunks": len(t["retrieved"]), "Domain": t.get("domain", case.get("domain")),
        "Search Workspaces": ",".join(t.get("search_workspace_ids") or t["workspace_ids"]),
        "Chunks Per Workspace": json.dumps(t.get("chunks_per_workspace") or {}), "Target Chunks": t.get("target_chunks"),
        "Target Zero Chunks": ",".join(t.get("target_ws_zero_chunks") or []),
        "Cypher Uses $workspace_ids": (t.get("cypher_workspace_use") or {}).get("uses_param"),
        "Cypher Literal Workspaces": ",".join((t.get("cypher_workspace_use") or {}).get("literal_ws") or []),
        "Cypher Query": t["cypher"], "Graph Result": str(t["graph_rows"])[:32000],
        "Retrieval Latency (s)": round(timing.get("retrieval_s", 0.0), 3), "Graph Latency (s)": round(timing.get("graph_s", 0.0), 3),
        "Synthesis Latency (s)": round(timing.get("synthesis_s", 0.0), 3), "Total Latency (s)": round(t["latency_s"], 3),
        **compute_cost_fields(t["usage"]), "Total Tokens": t["total_tokens"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--questions", required=True)
    ap.add_argument("--name", required=True, help="ชื่อรอบ -> Results/multi/<name>/")
    ap.add_argument("--strategies", default="vector,graph,hybrid,route_fallback,route_llm,route_keyword")
    ap.add_argument("--top-k", type=int, default=None,
                    help="k ของการค้น vector ทุกวิธีที่ใช้ vector (รวม routing) · ไม่ระบุ = ค่าเริ่มต้นเดิม (Vector 25, Hybrid 50)")
    ap.add_argument("--search-workspaces", default=None,
                    help="อาคารที่ส่งให้ agent ค้นทุกข้อ คั่นด้วย , (เช่น chamchuri_01,chamchuri_02) · ไม่ระบุ = workspace_ids ของแต่ละข้อ")
    ap.add_argument("--summarize-only", action="store_true", help="คำนวณ metric จาก trace เดิม ไม่รัน agent ไม่ใช้ API")
    ap.add_argument("--regrade", action="store_true", help="ให้คะแนนใหม่จาก trace เดิมด้วย grader ปัจจุบัน ไม่รัน agent ไม่แก้ trace.jsonl")
    args = ap.parse_args()
    strategies = args.strategies.split(",")
    assert all(s in NODES for s in strategies), f"วิธีที่มี: {list(NODES)}"

    qpath = Path(args.questions)
    cases = json.loads(qpath.read_text(encoding="utf-8"))
    out = SRC / "Results" / "multi" / args.name
    out.mkdir(parents=True, exist_ok=True)
    trace_path = out / "trace.jsonl"
    traces = [json.loads(l) for l in trace_path.read_text(encoding="utf-8").splitlines()] if trace_path.exists() else []
    if args.regrade:
        by_id = {c["query_id"]: c for c in cases}
        with ThreadPoolExecutor(8) as ex:
            traces = list(ex.map(lambda t: regrade_trace(t, by_id[t["query_id"]]), traces))
        with open(out / f"trace_regrade_{ITEMS_GRADER_VERSION}.jsonl", "w", encoding="utf-8", newline="") as f:
            for t in traces:
                f.write(json.dumps(t, ensure_ascii=False, default=str) + "\n")
    if not args.summarize_only and not args.regrade:
        if any(s in NEEDS_VECTOR for s in strategies):
            need = set(args.search_workspaces.split(",")) if args.search_workspaces else {w for c in cases for w in c["workspace_ids"]}
            lacking = sorted(w for w in need if not campus.has_vector(w))
            assert not lacking, f"ยังไม่มี vector store ของ {lacking}"
        (out / "manifest.json").write_text(json.dumps(manifest(args, qpath), ensure_ascii=False, indent=1), encoding="utf-8")
        old_k = {t.get("top_k_requested") for t in traces}
        assert not traces or old_k == {args.top_k}, f"trace เดิมใช้ --top-k {old_k} ไม่ตรงกับ {args.top_k} ให้ใช้ --name ใหม่"
        sw = args.search_workspaces.split(",") if args.search_workspaces else None
        old_sw = {tuple(t.get("search_workspace_ids") or t["workspace_ids"]) if sw else None for t in traces}
        assert not traces or not sw or old_sw == {tuple(sw)}, f"trace เดิมค้นอาคาร {old_sw} ไม่ตรงกับ {sw} ให้ใช้ --name ใหม่"
        done = {(t["strategy"], t["query_id"]) for t in traces}
        with open(trace_path, "a", encoding="utf-8") as f:
            for s in strategies:
                for n, tc in enumerate(cases, start=1):
                    if (s, tc["query_id"]) in done:
                        continue
                    try:
                        t = run_one(s, tc, args.top_k, sw)
                    except RuntimeError as e:  # grader ล้ม: ไม่นับคะแนน ไม่ลงใน trace รอบหน้ารันข้อนี้ใหม่ แต่ต้องเห็นชัด
                        print(f"[{s}][{n}/{len(cases)}] {tc['query_id']} GRADER FAILED: {str(e)[:200]}", flush=True)
                        with open(out / "ungraded.jsonl", "a", encoding="utf-8", newline="") as bad:
                            bad.write(json.dumps({"strategy": s, "query_id": tc["query_id"], "error": str(e)[:1000]}, ensure_ascii=False) + "\n")
                        continue
                    f.write(json.dumps(t, ensure_ascii=False, default=str) + "\n")
                    f.flush()
                    traces.append(t)
                    print(f"[{s}][{n}/{len(cases)}] {tc['query_id']} TP={t['TP']} TN={t['TN']} FP={t['FP']} FN={t['FN']} "
                          f"route={(t['route'] or {}).get('chosen', '-')} {t['latency_s']:.1f}s", flush=True)

    by_id = {c["query_id"]: c for c in cases}
    df = pd.DataFrame([to_row(t, by_id.get(t["query_id"])) for t in traces if t["strategy"] in strategies])
    runs = build_runs_summary(df)
    runs.insert(0, "Fully Correct %", runs["Fully Correct Queries"] / runs["Queries"])
    target = f"results_regrade_{ITEMS_GRADER_VERSION}.xlsx" if args.regrade else "results_metrics.xlsx" if args.summarize_only else "results.xlsx"
    with pd.ExcelWriter(out / target) as w:
        runs.set_index("Agent").loc[[s for s in strategies if s in set(runs["Agent"])]].reset_index().to_excel(w, sheet_name="Summary", index=False)
        build_slice(df, "Sub Category", "Type").to_excel(w, sheet_name="Per type", index=False)
        build_slice(df, "Building", "Building").to_excel(w, sheet_name="Per building", index=False)
        build_category_breakdown(df).to_excel(w, sheet_name="Per template", index=False)
        build_comparison(df, strategies).to_excel(w, sheet_name="Per question", index=False)
        df[~fully_correct_mask(df)].to_excel(w, sheet_name="Wrong answers", index=False)
        df.to_excel(w, sheet_name="All answers", index=False)
    print(runs[["Agent", "Queries", "Fully Correct Queries", "Refusal Accuracy", "False-Refusal Rate", "Precision (answerable)",
                "Recall (answerable)", "F1 (answerable)", "Pair Accuracy", "Agent Errors", "Avg Tokens/Query", "Avg Total Latency (s)"]].to_string())
    print("->", out)


if __name__ == "__main__":
    main()
