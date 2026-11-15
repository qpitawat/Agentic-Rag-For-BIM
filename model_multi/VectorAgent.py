"""VectorAgent ที่ค้นได้หลายอาคาร: ค้น vector store แยกต่ออาคาร ติดป้ายอาคารทุก chunk แล้วตอบครั้งเดียว

state: {"query", "workspace_ids": [...]} — ไม่ระบุ = ทุกอาคารใน campus.BUILDINGS · ส่งอาคารเดียวก็ได้
"""

import sys
import os
import time
from pathlib import Path
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from dotenv import load_dotenv
from google import genai

load_dotenv()
gemini_api_key = os.getenv("Gemini_key")

_src_dir = str(Path(__file__).parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

from model_multi.campus import building_name, buildings_named_in, catalog_text, vector_path_of, workspace_ids_of  # noqa: E402

EMBEDDING_MODEL_NAME = "models/gemini-embedding-2"
ANSWER_MODEL_NAME = "gemini-2.5-flash"
# Matches the value that was hardcoded before top_k became configurable. Do not change
# this default without a separate ablation run — every existing benchmark number (and
# the upcoming three-way agent comparison) was produced at k=10.
DEFAULT_TOP_K = 25

_embedding = GoogleGenerativeAIEmbeddings(
    model=EMBEDDING_MODEL_NAME,
    google_api_key=gemini_api_key
)

_llm = ChatGoogleGenerativeAI(
    model=ANSWER_MODEL_NAME,
    google_api_key=gemini_api_key,
    temperature=0.0
)

# Only used to count embedding-query tokens (see _count_embedding_tokens) — neither
# LangChain's GoogleGenerativeAIEmbeddings.embed_query() (returns a bare list[float])
# nor the raw genai SDK's embed_content() expose any usage metadata.
_genai_client = genai.Client(api_key=gemini_api_key)


def _extract_text(response) -> str:
    """Gemini can return content as a plain string OR as a list of blocks
    (e.g. [{'type': 'text', 'text': '...'}]) — flatten either shape to plain text."""
    content = response.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for b in content:
            if isinstance(b, dict):
                if b.get("type") == "text":
                    parts.append(b.get("text", ""))
            elif hasattr(b, "text"):
                parts.append(b.text)
            else:
                parts.append(str(b))
        return "".join(parts)
    return str(content)


def _empty_usage_stage() -> dict:
    return {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}


def _empty_usage() -> dict:
    return {"embedding": {"prompt_tokens": 0}, "cypher": _empty_usage_stage(), "answer": _empty_usage_stage()}


def _empty_timing() -> dict:
    return {"retrieval_s": 0.0, "graph_s": 0.0, "synthesis_s": 0.0, "total_s": 0.0}


def _usage_stage_from_langchain(usage_metadata: dict | None) -> dict:
    """LangChain's ChatGoogleGenerativeAI usage_metadata DOES carry the same breakdown
    as google.genai's raw response — it's just nested differently:
    input_token_details.cache_read and output_token_details.reasoning. Verified
    empirically against a raw google.genai call for the same prompt: output_tokens is
    INCLUSIVE of reasoning tokens (candidates_tokens = output_tokens - reasoning). So
    this call does not need to be routed through the raw genai client to get real
    cached/thinking-token numbers — they're just read from a different place."""
    if not usage_metadata:
        return _empty_usage_stage()
    out_details = usage_metadata.get("output_token_details") or {}
    in_details = usage_metadata.get("input_token_details") or {}
    thoughts = out_details.get("reasoning", 0) or 0
    output_tokens = usage_metadata.get("output_tokens", 0) or 0
    return {
        "prompt_tokens": usage_metadata.get("input_tokens", 0) or 0,
        "cached_tokens": in_details.get("cache_read", 0) or 0,
        "candidates_tokens": max(output_tokens - thoughts, 0),
        "thoughts_tokens": thoughts,
        "total_tokens": usage_metadata.get("total_tokens", 0) or 0,
    }


def _count_embedding_tokens(text: str) -> int:
    """embed_query()/embed_content() return no usage metadata at all, so the embedding
    prompt-token count is obtained by counting the query text with Gemini's own
    tokenizer via count_tokens() against the SAME embedding model — this matches what's
    actually billed, it just isn't returned inline with the embed call itself."""
    if not text:
        return 0
    try:
        return _genai_client.models.count_tokens(model=EMBEDDING_MODEL_NAME, contents=text).total_tokens or 0
    except Exception:
        return 0


_vectorstore_cache: dict = {}

def _get_vectorstore(vector_path: str):
    if vector_path not in _vectorstore_cache:
        load_start = time.monotonic()
        vdb = FAISS.load_local(
            vector_path, _embedding, allow_dangerous_deserialization=True
        )
        load_sec = time.monotonic() - load_start
        _vectorstore_cache[vector_path] = vdb
        doc_count = vdb.index.ntotal if hasattr(vdb, "index") else "?"
        print(f"FAISS loaded — path={vector_path} | docs={doc_count} | load_time={load_sec:.2f}s")
    return _vectorstore_cache[vector_path]


def _get_retriever(vector_path: str, k: int = DEFAULT_TOP_K):
    # k is NOT baked into the cached vectorstore — only the (expensive) FAISS load is
    # cached; retriever construction itself is cheap, so it's rebuilt per call with
    # whatever k was requested instead of freezing the first caller's k for everyone.
    vdb = _get_vectorstore(vector_path)
    return vdb.as_retriever(search_kwargs={"k": k})


def _build_answer_prompt(context_text: str, query: str, campus_text: str) -> str:
    return f"""You are a helpful faculty manager answering questions based on the provided equipment and facility data from one or more buildings.

Buildings searched:
{campus_text}

Each chunk starts with the building it came from. Across buildings:
- Name buildings by the names above, never by workspace_id. A value from one building never applies to another.
- If the question does not name a building and the rows come from several, answer for each building by name.
- Compute comparisons, rankings and totals yourself from the per-building values. For "which building has the
  most", name the winner and its value. For "which buildings have X", name only the buildings that have it.
- A building without the floor asked about: say that
  floor does not exist in that building, never treat it as 0 and never subtract from it. If the question
  cannot be answered without that value (e.g. comparing a building that lacks the floor), say so instead of
  picking a winner or giving a difference. "Each building" questions still answer the other buildings.
- A total that needs a building or unit whose value is unknown is not complete: say which value is unknown
  rather than presenting a partial total as the total.

STRICT RULES:
1. Answer using ONLY the information in the Context below. Do not use outside knowledge or
   invent facts not present in the Context.
2. DEFAULT TO ANSWERING. If the Context is non-empty and contains chunks relevant to the
   question, you MUST attempt an answer — select, summarize, or compute from those chunks.
   Multiple chunks, duplicate-looking chunks, or chunks that only partially match are NEVER a
   reason to refuse by themselves — use whatever is genuinely relevant among them and answer
   with it.
3. Only respond with EXACTLY the three words "I don't know" (nothing else, no paraphrase like
   "not recorded"/"not specified"/"not available", and never the word "None" echoed from raw
   data) when EITHER:
   (a) the Context is completely empty, OR
   (b) the SPECIFIC detail the question asks about is not mentioned in ANY chunk — not merely
       because there are several chunks or the text looks messy or repetitive.
4. If the Context includes specific identifiers (tags, IDs, names) relevant to the question,
   name ALL of them in the answer — do not collapse a list of several matching items into a
   bare "Yes"/count when the underlying items are right there in the Context.

Context:
{context_text}

Question: {query}
Answer:"""


def vector_agent_node(state: dict) -> dict:
    log = state.get("log", [])
    query = state.get("query", "")
    top_k = state.get("top_k", DEFAULT_TOP_K)
    workspace_ids = workspace_ids_of(state)

    usage = _empty_usage()
    timing = _empty_timing()
    start_total = time.monotonic()

    # ค้นเฉพาะอาคารที่คำถามระบุชื่อ ถ้าระบุ · k เท่าเดิมต่ออาคาร (recall ต่ออาคารเท่า agent อาคารเดียว)
    targets = buildings_named_in(query, workspace_ids)
    missing = [ws for ws in targets if not vector_path_of(ws)]
    if missing:
        # ห้ามตอบจากบางอาคารแล้วเสมือนว่าครบ — คำตอบข้ามอาคารจะผิดโดยไม่มีใครรู้
        log.append(f"Vector Agent: no vector store for {missing}")
        timing["total_s"] = time.monotonic() - start_total
        return {
            "final_answer": "Error: Vector database unavailable for: " + ", ".join(building_name(w) for w in missing),
            "vector_result": "", "graph_result": "", "cypher_query": "",
            "usage": usage, "timing": timing, "total_tokens": 0, "log": log,
        }

    print(f"Vector Agent searching... query='{query}' | k={top_k} per building | buildings={targets}")
    search_start = time.monotonic()
    try:
        docs = [(ws, d) for ws in targets for d in _get_retriever(vector_path_of(ws), top_k).invoke(query)]
    except Exception as e:
        log.append(f"Vector Agent: search failed. Error: {e}")
        timing["total_s"] = time.monotonic() - start_total
        return {
            "final_answer": "Error: Vector database unavailable.",
            "vector_result": "", "graph_result": "", "cypher_query": "",
            "usage": usage, "timing": timing, "total_tokens": 0, "log": log,
        }
    search_sec = time.monotonic() - search_start
    timing["retrieval_s"] = search_sec
    usage["embedding"]["prompt_tokens"] = _count_embedding_tokens(query)
    print(f"Vector search complete — {search_sec:.3f}s | docs_returned={len(docs)} | k={top_k}")

    if not docs:
        log.append(f"Vector Agent — query: '{query}' | hits: 0 | k: {top_k}")
        timing["total_s"] = time.monotonic() - start_total
        return {
            "final_answer": "I don't know.",  # คืนค่าเป็น TN หรือ FN
            "vector_result": "", "graph_result": "", "cypher_query": "",
            "usage": usage, "timing": timing,
            "total_tokens": usage["embedding"]["prompt_tokens"],
            "log": log,
        }

    # รวบรวม Context ที่หาเจอ
    context_list = [f"[Building: {building_name(ws)}] Content: {d.page_content}" for ws, d in docs]
    context_text = "\n".join(context_list)

    log.append(
        f"Vector Agent — hits: {len(docs)} | k: {top_k} | time: {search_sec:.3f}s "
        f"| embedding_tokens: {usage['embedding']['prompt_tokens']}"
    )
    prompt = _build_answer_prompt(context_text, query, catalog_text(targets))

    synth_start = time.monotonic()
    try:
        response = _llm.invoke(prompt)
        final_answer = _extract_text(response).strip()
        usage["answer"] = _usage_stage_from_langchain(response.usage_metadata)
    except Exception as e:
        log.append(f"Vector Agent: answer generation failed: {e}")
        final_answer = "I don't know."
    timing["synthesis_s"] = time.monotonic() - synth_start
    timing["total_s"] = time.monotonic() - start_total

    total_tokens = usage["embedding"]["prompt_tokens"] + usage["answer"]["total_tokens"]

    print(f"Vector Agent Answer: {final_answer}")

    return {
        "final_answer": final_answer,
        "vector_result": context_text,
        "retrieved": [{"workspace": ws, **d.metadata} for ws, d in docs],
        "graph_result": "",
        "cypher_query": "",
        "usage": usage,
        "timing": timing,
        "total_tokens": total_tokens,
        "log": log,
    }
