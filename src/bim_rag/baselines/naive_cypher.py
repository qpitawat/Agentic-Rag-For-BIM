import os
import time

from dotenv import load_dotenv
from langchain_neo4j import Neo4jGraph
from google import genai
from google.genai import types

load_dotenv()

MODEL_NAME = "gemini-2.5-flash"

# prices for reference only, not used below (this baseline reports tokens)
# Gemini 2.5 Flash, USD per token: input 0.30/1M, cached 0.03/1M, output 2.50/1M
_PRICE_INPUT_PER_TOKEN = 0.30 / 1_000_000
_PRICE_CACHED_INPUT_PER_TOKEN = 0.03 / 1_000_000
_PRICE_OUTPUT_PER_TOKEN = 2.50 / 1_000_000

try:
    NAIVE_GRAPH_DB = Neo4jGraph(
        url=os.getenv("NEO4J_URI"),
        username=os.getenv("NEO4J_USERNAME"),
        password=os.getenv("NEO4J_PASSWORD"),
    )
    print("Neo4j Connected (naive_cypher).")
except Exception as e:
    NAIVE_GRAPH_DB = None
    print(f"Neo4j Connection Failed (naive_cypher): {e}")

_genai_client = genai.Client(api_key=os.getenv("Gemini_key"))

_schema_cache: dict[str, str] = {}


def _get_schema() -> str:
    if "schema" not in _schema_cache:
        NAIVE_GRAPH_DB.refresh_schema()
        _schema_cache["schema"] = NAIVE_GRAPH_DB.schema
    return _schema_cache["schema"]


def _build_cypher_prompt(schema: str, query: str) -> str:
    return f"""You are a Neo4j expert. Convert the question into a single Cypher query.

Graph schema:
{schema}

Every node that represents a piece of equipment is labeled Asset and carries a
`workspace_id` property. Every MATCH on an Asset must include
`WHERE a.workspace_id = $workspace_id`.

Output ONLY the raw Cypher query, no markdown fences, no explanation.

Question: "{query}"
Cypher:"""


def _build_answer_prompt(rows: str, query: str) -> str:
    return f"""Answer the question using ONLY the data below. If the data is empty or does
not contain the answer, respond with exactly: I don't know.

Data:
{rows}

Question: {query}
Answer:"""


def _extract_text(response) -> str:
    return (response.text or "").strip()


def _usage_dict(usage) -> dict:
    if usage is None:
        return {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}
    return {
        "prompt_tokens": usage.prompt_token_count or 0,
        "cached_tokens": usage.cached_content_token_count or 0,
        "candidates_tokens": usage.candidates_token_count or 0,
        "thoughts_tokens": usage.thoughts_token_count or 0,
        "total_tokens": usage.total_token_count or 0,
    }


def _empty_usage_stage() -> dict:
    return {"prompt_tokens": 0, "cached_tokens": 0, "candidates_tokens": 0, "thoughts_tokens": 0, "total_tokens": 0}


def _empty_usage() -> dict:
    # same usage dict shape as the other agents, so the evaluator's summary code works unchanged
    return {"embedding": {"prompt_tokens": 0}, "cypher": _empty_usage_stage(), "answer": _empty_usage_stage()}


def _empty_timing() -> dict:
    return {"retrieval_s": 0.0, "graph_s": 0.0, "synthesis_s": 0.0, "total_s": 0.0}


def naive_cypher_node(state: dict) -> dict:
    log = state.get("log", [])
    workspace_id = state.get("workspace_id", "")
    query = state.get("query", "")

    usage = _empty_usage()
    timing = _empty_timing()
    start_total = time.monotonic()

    if not NAIVE_GRAPH_DB:
        timing["total_s"] = time.monotonic() - start_total
        return {
            "final_answer": "Error: Graph database unavailable.",
            "vector_result": "", "graph_result": "", "cypher_query": "",
            "usage": usage, "timing": timing, "total_tokens": 0, "log": log,
        }

    start_graph = time.monotonic()
    try:
        schema = _get_schema()
    except Exception as e:
        log.append(f"Naive: failed to fetch schema: {e}")
        timing["graph_s"] = time.monotonic() - start_graph
        timing["total_s"] = time.monotonic() - start_total
        return {
            "final_answer": "I don't know.",
            "vector_result": "", "graph_result": "", "cypher_query": "",
            "usage": usage, "timing": timing, "total_tokens": 0, "log": log,
        }

    cypher_prompt = _build_cypher_prompt(schema, query)
    try:
        cypher_response = _genai_client.models.generate_content(
            model=MODEL_NAME,
            contents=[types.Content(role="user", parts=[types.Part(text=cypher_prompt)])],
            config=types.GenerateContentConfig(temperature=0.0),
        )
        cypher = (cypher_response.text or "").replace("```cypher", "").replace("```", "").strip()
        usage["cypher"] = _usage_dict(cypher_response.usage_metadata)
    except Exception as e:
        log.append(f"Naive: cypher generation failed: {e}")
        timing["graph_s"] = time.monotonic() - start_graph
        timing["total_s"] = time.monotonic() - start_total
        return {
            "final_answer": "I don't know.",
            "vector_result": "", "graph_result": "", "cypher_query": "",
            "usage": usage, "timing": timing,
            "total_tokens": usage["cypher"]["total_tokens"], "log": log,
        }

    # one attempt, no repair loop: this is the floor
    graph_data = ""
    try:
        rows = NAIVE_GRAPH_DB.query(cypher, params={"workspace_id": workspace_id})
        graph_data = str(rows) if rows else ""
        log.append(f"Naive: query ran | rows={len(rows) if rows else 0}")
    except Exception as e:
        log.append(f"Naive: cypher execution failed (no repair attempted): {e}")
        graph_data = ""
    timing["graph_s"] = time.monotonic() - start_graph

    start_synth = time.monotonic()
    if not graph_data:
        final_answer = "I don't know."
    else:
        answer_prompt = _build_answer_prompt(graph_data, query)
        try:
            answer_response = _genai_client.models.generate_content(
                model=MODEL_NAME,
                contents=[types.Content(role="user", parts=[types.Part(text=answer_prompt)])],
                config=types.GenerateContentConfig(temperature=0.0),
            )
            final_answer = _extract_text(answer_response)
            usage["answer"] = _usage_dict(answer_response.usage_metadata)
        except Exception as e:
            log.append(f"Naive: answer generation failed: {e}")
            final_answer = "I don't know."
    timing["synthesis_s"] = time.monotonic() - start_synth
    timing["total_s"] = time.monotonic() - start_total

    total_tokens = usage["cypher"]["total_tokens"] + usage["answer"]["total_tokens"]

    return {
        "final_answer": final_answer,
        "vector_result": "",
        "graph_result": graph_data,
        "cypher_query": cypher,
        "usage": usage,
        "timing": timing,
        "total_tokens": total_tokens,
        "log": log,
    }
