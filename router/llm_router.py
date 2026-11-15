import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

_src_dir = str(Path(__file__).parent.parent)
if _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

MODEL_NAME = "gemini-2.5-flash"
gemini_api_key = os.getenv("Gemini_key")

_llm = ChatGoogleGenerativeAI(
    model=MODEL_NAME,
    google_api_key=gemini_api_key,
    temperature=0.0,
)

_PROMPT_TEMPLATE = """You are a query router for a building-equipment Q&A system with two backends:

- VECTOR: fast semantic search over one entity's own attributes, or a simple
  single-condition filter list. Use this whenever the question can be answered by
  looking at ONE entity (or one flat list of entities matching one filter) at a time.
- HYBRID: slower graph + vector search with precise relational reasoning. Use this when
  the question connects TWO OR MORE entities/conditions through a shared attribute
  (same floor/brand/manufacturer/refrigerant as another entity, "served by", "shares"),
  or needs an aggregation computed ACROSS such a relationship (e.g. total capacity of
  units tied to one specific other unit).

EXAMPLES (fictional entities/vocabulary, deliberately unlike the real system's naming —
reason about the SHAPE of each question, not the words):

Q: "Tell me the rated voltage of Pump-B12."
A: vector (single entity's own attribute)

Q: "What zone is Sensor-Node-88 installed in?"
A: vector (single entity's own attribute)

Q: "List every compressor located in Zone 7."
A: vector (one filter condition, no cross-entity join)

Q: "Confirm whether Pump-B12 is rated above 5kW."
A: vector (single entity boolean check)

Q: "State the maintenance contact number for the elevator system."
A: vector (no relational reasoning needed, even if the honest answer ends up being a rejection)

Q: "Which Acme-brand sensor is used to monitor the parking garage?"
A: vector (two attributes -- brand AND function -- but both filter the SAME entity
   type; no second entity's own attribute is involved, so it's still one filter, not a join)

Q: "Who is the technician assigned to inspect Pump-B12?"
A: vector (asking about metadata tied to ONE named entity, even though that metadata
   isn't itself an equipment attribute -- there's no second entity to connect to)

Q: "Identify the manufacturer of whichever sensor shares Pump-B12's installation zone."
A: hybrid (needs Pump-B12's zone first, then a second entity matched on that shared zone)

Q: "Do the compressors in Zone 7 run on the same coolant as Pump-B12?"
A: hybrid ("same X as" -- a join between two entities/groups on a shared attribute)

Q: "Are any Acme-brand devices installed in zones reachable from Elevator Bank C?"
A: hybrid ("reachable from"/"served by" -- zones tied to one entity, filtered against another)

Q: "Name the zone that has both a unit rated above 5kW and an Acme-brand sensor."
A: hybrid (two separate entity conditions must both hold in the same zone)

Q: "Sum the rated output of every compressor wired into Transformer Unit 4."
A: hybrid (aggregation computed across a connection to one specific other entity)

Now classify this question, from the REAL system (different vocabulary/entity IDs than
the examples above — apply the same reasoning, don't look for literal word matches).
Respond with EXACTLY one word, "vector" or "hybrid", and nothing else -- no
punctuation, no explanation.

Q: "{question}"
A:"""


def _extract_text(response) -> str:
    """Gemini can return content as a plain string OR as a list of blocks — flatten
    either shape to plain text (same helper as VectorAgent.py/HybridAgent.py)."""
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


def _usage_stage_from_langchain(usage_metadata: dict | None) -> dict:
    """Same mapping VectorAgent.py/HybridAgent.py use for ChatGoogleGenerativeAI's
    usage_metadata (input_token_details.cache_read, output_token_details.reasoning)."""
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


def classify(question: str) -> tuple[str, dict]:
    
    prompt = _PROMPT_TEMPLATE.format(question=question)
    try:
        response = _llm.invoke(prompt)
        text = _extract_text(response).strip().lower()
        usage = _usage_stage_from_langchain(response.usage_metadata)
    except Exception:
        return "vector", _empty_usage_stage()

    label = "hybrid" if "hybrid" in text else "vector"
    return label, usage


def route(question: str) -> str:
    
    label, _ = classify(question)
    return label
