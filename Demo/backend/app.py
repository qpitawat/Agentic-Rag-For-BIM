import asyncio
import json
import re
import sys
import time

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # research code prints Thai

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

import agents
import evidence as EV
import ingest
import questions
import settings
import workspace as W

app = FastAPI(title="BIM RAG demo")
app.add_middleware(CORSMiddleware, allow_origins=settings.FRONTEND_ORIGINS, allow_methods=["*"], allow_headers=["*"])

MODES = {"hybrid", "graph", "vector", "router"}


@app.on_event("startup")
def _startup():
    ingest.mark_interrupted()


def _ws(ws: str) -> dict:
    try:
        W.require_demo_ws(ws)
    except W.IsolationError as e:
        raise HTTPException(400, str(e))
    man = W.read_manifest(ws)
    if not man:
        raise HTTPException(404, f"unknown model {ws}")
    return man


def _index(ws: str) -> dict:
    return W.read_json(W.paths(ws)["index"]) or {}


@app.get("/api/health")
def health():
    return {"ok": True, "llm_model": settings.LLM_MODEL or None, "embedding_model": settings.EMBEDDING_MODEL}


@app.get("/api/models")
def list_models():
    return W.list_workspaces()


@app.post("/api/models")
async def upload(file: UploadFile = File(...)):
    if not (file.filename or "").lower().endswith(".ifc"):
        raise HTTPException(400, "Upload an .ifc file")
    data = await file.read()
    try:
        man = await asyncio.to_thread(ingest.parse, data, file.filename)
    except Exception as e:  # noqa: BLE001
        raise HTTPException(422, f"Could not parse the IFC: {type(e).__name__}: {e}")
    if man.get("status") == "ingesting":
        ingest.start(ingest.build_graph, man["workspace_id"])
    return man


@app.get("/api/models/{ws}")
def get_model(ws: str):
    return _ws(ws)


@app.get("/api/models/{ws}/ifc")
def get_ifc(ws: str):
    _ws(ws)
    return FileResponse(W.paths(ws)["ifc"], media_type="application/octet-stream", filename=f"{ws}.ifc")


@app.get("/api/models/{ws}/elements")
def get_elements(ws: str):
    _ws(ws)
    return _index(ws)


@app.get("/api/models/{ws}/questions")
def get_questions(ws: str):
    return questions.demo_questions(_ws(ws), _index(ws))


@app.post("/api/models/{ws}/embed")
def embed(ws: str):
    man = _ws(ws)
    if man.get("vector_ready"):
        return man
    if man.get("status") not in ("awaiting_confirmation", "failed") or not W.paths(ws)["index"].exists():
        raise HTTPException(409, f"model is {man.get('status')}, cannot embed now")
    if not man["estimate"]["allowed"]:
        raise HTTPException(400, f"{man['estimate']['chunks']} chunks is over the limit {settings.MAX_EMBED_CHUNKS}")
    man = W.update_manifest(ws, status="embedding", step="embed", error=None)
    ingest.start(ingest.embed, ws)
    return man


@app.delete("/api/models/{ws}")
def delete_model(ws: str):
    _ws(ws)
    agents.forget_workspace(ws, str(W.paths(ws)["vector"]))
    return W.delete_workspace(ws)


@app.get("/api/models/{ws}/progress")
async def progress(ws: str):
    """Server-sent events: every ingest step so far, then new ones as they happen."""
    _ws(ws)

    async def stream():
        sent = 0
        last = time.monotonic()
        while True:
            evs = await asyncio.to_thread(ingest.events_since, ws, sent, 10.0)
            for ev in evs:
                yield f"data: {json.dumps(ev, ensure_ascii=False)}\n\n"
            sent += len(evs)
            man = W.read_manifest(ws) or {}
            if not evs and time.monotonic() - last > 15:
                yield ": keep-alive\n\n"
                last = time.monotonic()
            if man.get("status") in ("ready", "failed") and not evs:
                yield f"data: {json.dumps({'step': 'status', 'state': man['status'], 'manifest': man}, ensure_ascii=False)}\n\n"
                return

    return StreamingResponse(stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"})


class ChatIn(BaseModel):
    question: str
    mode: str = "hybrid"


@app.post("/api/models/{ws}/chat")
def chat(ws: str, body: ChatIn):
    man = _ws(ws)
    mode = body.mode.lower()
    if mode not in MODES:
        raise HTTPException(400, f"mode must be one of {sorted(MODES)}")
    question = body.question.strip()
    if not question:
        raise HTTPException(400, "empty question")
    if man.get("status") in ("ingesting", "failed") or not W.paths(ws)["index"].exists():
        raise HTTPException(409, "the graph for this model is not ready")
    vec = W.paths(ws)["vector"]
    vector_path = str(vec) if (vec / "index.faiss").exists() else None
    index = _index(ws)

    t0 = time.monotonic()
    try:
        out = agents.run(mode, ws, vector_path, question)
    except (ValueError, RuntimeError) as e:
        raise HTTPException(409, str(e))
    answer = out.get("final_answer", "")
    docs = out["retrieved_docs"]
    tokens = (out.get("total_tokens") or 0) + out["router_tokens"]

    found = []
    if not EV.is_decline(answer):
        if out["route"] in ("graph", "hybrid") and out.get("graph_result"):
            found.append(EV.graph_evidence(out.get("cypher_query", ""), ws, index))
        if out["route"] in ("vector", "hybrid") and docs:
            cited, cite_tokens = EV.cite_chunks(question, answer, docs)
            tokens += cite_tokens
            found.append(EV.vector_evidence(cited, index))
    ev = EV.merge(*found)

    # the data itself shows the storey / asset id does not exist
    data_gap = not ev and (EV.missing_storey(question, man) or EV.missing_ids(question, index))
    declined = EV.is_decline(answer) or bool(data_gap)
    return {
        "question": question, "mode": mode, "answer": answer, "declined": declined,
        "decline_reason": EV.decline_reason(question, out, man, index) if declined else None,
        "evidence": [] if declined else ev,
        "route": out["route"], "cypher": out.get("cypher_query") or None,
        "retrieved_chunk_ids": [d.metadata.get("global_id") for d in docs],
        "retrieved_chunks": [{"id": d.metadata.get("global_id"), "text": d.page_content[:400]} for d in docs[:10]],
        "repair_attempts": sum(1 for x in out.get("log", []) if "Cypher fix attempt" in x),
        "latency_ms": round((time.monotonic() - t0) * 1000),
        "tokens": tokens, "model": settings.LLM_MODEL,
    }


# saved demo sessions (also kept in the browser; this copy survives a browser reset)

_NAME = re.compile(r"^[A-Za-z0-9_\-]{1,60}$")


@app.put("/api/replays/{name}")
def save_replay(name: str, body: dict):
    if not _NAME.match(name):
        raise HTTPException(400, "bad name")
    W.write_json(settings.REPLAY_DIR / f"{name}.json", body)
    return {"saved": name}


@app.get("/api/replays/{name}")
def load_replay(name: str):
    p = settings.REPLAY_DIR / f"{name}.json"
    if not _NAME.match(name) or not p.exists():
        raise HTTPException(404, "no such replay")
    return W.read_json(p)
