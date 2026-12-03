import os
import re

from pydantic import BaseModel, Field

import settings
import workspace as W

MAX_EVIDENCE = 300
_AGG = re.compile(r"\b(count|sum|avg|min|max|collect|percentileCont|percentileDisc|stDev)\s*\(", re.I)
_TAIL = re.compile(r"\s(ORDER\s+BY|SKIP|LIMIT)\s", re.I)


def is_decline(answer: str) -> bool:
    a = (answer or "").strip().lower().replace("’", "'")
    return a.startswith("i don't know") or a.startswith("error:")


# graph path

def _strip_strings(cypher: str) -> str:
    """Blank out string literals so keyword search does not look inside them."""
    return re.sub(r"'(?:[^'\\]|\\.)*'|\"(?:[^\"\\]|\\.)*\"", lambda m: " " * len(m.group(0)), cypher)


def _node_vars(cypher: str) -> list[str]:
    seen = []
    for v in re.findall(r"\(\s*([A-Za-z_][A-Za-z0-9_]*)\s*[:){]", _strip_strings(cypher)):
        if v not in seen:
            seen.append(v)
    return seen


def evidence_queries(cypher: str) -> list[tuple[str, str]]:
    """The agent's final Cypher, changed only so it also returns global_id of one node variable.

    Plain RETURN: add `v.global_id AS __gid` to the same RETURN, so ORDER BY / LIMIT still apply.
    RETURN with an aggregate (count, sum ...): return the global_ids of the rows before aggregation.
    """
    plain = _strip_strings(cypher).rstrip().rstrip(";")
    cypher = cypher.rstrip().rstrip(";")
    if re.search(r"\bUNION\b", plain, re.I):
        return []
    returns = [m.start() for m in re.finditer(r"\bRETURN\b", plain, re.I)]
    if not returns:
        return []
    r = returns[-1]
    head, ret = cypher[:r], cypher[r:]
    ret_plain = plain[r:]
    tail = _TAIL.search(ret_plain)
    proj_end = tail.start() if tail else len(ret)
    out = []
    for v in _node_vars(cypher):
        if _AGG.search(ret_plain[:proj_end]):
            q = f"{head}RETURN DISTINCT {v}.global_id AS __gid LIMIT {MAX_EVIDENCE}"
        else:
            q = f"{ret[:proj_end].rstrip()}, {v}.global_id AS __gid {ret[proj_end:].lstrip()}"
            q = f"{head}{q}"
        out.append((v, q))
    return out


def graph_evidence(cypher: str, ws: str, index: dict) -> list[dict]:
    """global_ids the final Cypher actually returned or counted (read-only queries)."""
    found = {}
    for var, q in evidence_queries(cypher or ""):
        try:
            rows = W.read_query(q, workspace_id=ws)
        except Exception:  # noqa: BLE001  variable not in scope at RETURN, skip it
            continue
        for row in rows:
            gid = row.get("__gid")
            if gid in index and gid not in found:
                found[gid] = f"returned by the graph query ({var})"
            if len(found) >= MAX_EVIDENCE:
                break
    return [{**_chip(index[g]), "why": why, "source": "graph"} for g, why in found.items()]


# vector path

class _Citations(BaseModel):
    chunk_ids: list[str] = Field(description="ids of the chunks that directly support the answer, [] if none")


def cite_chunks(question: str, answer: str, docs: list) -> tuple[list[str], int]:
    """Ask the model which retrieved chunks the answer used. Ids it makes up are dropped."""
    if not docs:
        return [], 0
    from langchain_google_genai import ChatGoogleGenerativeAI

    ids = [d.metadata.get("global_id", "") for d in docs]
    listing = "\n".join(f"[{i}] {d.page_content[:600]}" for i, d in zip(ids, docs))
    prompt = ("Below are numbered data chunks, a question and the answer that was given.\n"
              "Return the ids of the chunks whose content the answer is based on. "
              "Only use ids from the list. Return [] if the answer is not based on any chunk.\n\n"
              f"Chunks:\n{listing}\n\nQuestion: {question}\nAnswer: {answer}")
    llm = ChatGoogleGenerativeAI(model=settings.LLM_MODEL, temperature=0.0, google_api_key=os.getenv("Gemini_key"))
    raw = llm.with_structured_output(_Citations, include_raw=True).invoke(prompt)
    parsed = raw.get("parsed")
    usage = getattr(raw.get("raw"), "usage_metadata", None) or {}
    valid = set(ids)
    cited = [c for c in (parsed.chunk_ids if parsed else []) if c in valid]
    return list(dict.fromkeys(cited)), usage.get("total_tokens", 0) or 0


def vector_evidence(cited: list[str], index: dict) -> list[dict]:
    return [{**_chip(index[g]), "why": "cited chunk", "source": "vector"} for g in cited if g in index]


def _chip(e: dict) -> dict:
    return {"global_id": e["global_id"], "name": e["name"], "ifc_type": e["ifc_type"], "storey": e.get("storey")}


def merge(*lists: list[dict]) -> list[dict]:
    out = {}
    for lst in lists:
        for ev in lst:
            if ev["global_id"] in out:
                out[ev["global_id"]]["why"] += " + " + ev["why"]
            else:
                out[ev["global_id"]] = dict(ev)
    return list(out.values())


# decline reasons

def _storey_names(manifest: dict) -> list[str]:
    return [s["name"] for s in manifest.get("storeys", [])]


def missing_storey(question: str, manifest: dict) -> str | None:
    names = {n.lower() for n in _storey_names(manifest)}
    for m in re.finditer(r"\b(level|floor|storey|ชั้น)\s*([0-9]+)\b", question, re.I):
        label = f"{m.group(1)} {m.group(2)}"
        if label.lower() not in names and not any(m.group(2) == re.sub(r"\D", "", n) for n in names):
            return label
    return None


def missing_ids(question: str, index: dict) -> list[str]:
    """Id-like tokens (letters and digits, or 5+ digits) that match no element name or tag."""
    hay = " ".join(f"{e['name']} {e.get('tag', '')}" for e in index.values()).lower()
    out = []
    for tok in re.findall(r"[A-Za-z0-9][A-Za-z0-9_\-/.]{3,}", question):
        if (re.search(r"\d", tok) and re.search(r"[A-Za-z]", tok) and "-" in tok) or re.fullmatch(r"\d{5,}", tok):
            if tok.lower() not in hay:
                out.append(tok)
    return out


def decline_reason(question: str, result: dict, manifest: dict, index: dict) -> str:
    storey = missing_storey(question, manifest)
    if storey:
        names = _storey_names(manifest)
        return f'"{storey}" does not exist in this building (storeys: {", ".join(names)}).'
    ids = missing_ids(question, index)
    if ids:
        return f'No element in this model matches "{ids[0]}".'
    if (result.get("final_answer") or "").lower().startswith("error"):
        return result["final_answer"]
    if result.get("route") in ("graph", "hybrid"):
        failed = [x for x in result.get("log", []) if "Cypher execution failed" in x]
        if failed and not result.get("graph_result"):
            return f"The graph query failed after {len(failed)} attempts (repair loop)."
        if result.get("cypher_query") and not result.get("graph_result") and not result.get("vector_result"):
            return "The graph query ran but returned no matching elements."
    return "The retrieved data does not contain this information."
