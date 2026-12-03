import hashlib
import json
import os
import threading
import time
from datetime import datetime

import ifcopenshell

import settings
import workspace as W
from bim_rag.ingest import graph_consolidated, ifc_to_json, vector_store

SPATIAL = {"IfcProject", "IfcSite", "IfcBuilding", "IfcBuildingStorey"}
STEPS = ["parse", "graph", "confirm", "embed", "ready"]
MAX_PROPS_PER_ELEMENT = 40

# live progress per workspace, read by the SSE endpoint
_events: dict[str, list[dict]] = {}
_cond = threading.Condition()


def emit(ws: str, step: str, state: str, message: str, **extra) -> None:
    ev = {"step": step, "state": state, "message": message, "t": datetime.now().isoformat(timespec="seconds"), **extra}
    with _cond:
        _events.setdefault(ws, []).append(ev)
        _cond.notify_all()


def events_since(ws: str, start: int, timeout: float) -> list[dict]:
    with _cond:
        if len(_events.get(ws, [])) <= start:
            _cond.wait(timeout)
        return _events.get(ws, [])[start:]


def storeys_of(model) -> list[dict]:
    out = [{"global_id": s.GlobalId, "name": s.Name or s.LongName or s.GlobalId,
            "elevation": float(s.Elevation) if s.Elevation is not None else None}
           for s in model.by_type("IfcBuildingStorey")]
    return sorted(out, key=lambda s: (s["elevation"] is None, s["elevation"] or 0.0))


def chunk_estimate(elements: list) -> dict:
    docs = [d for d in (vector_store._element_to_document(e) for e in elements) if d]
    chars = sum(len(d.page_content) for d in docs)
    return {"chunks": len(docs), "chars": chars, "est_tokens": chars // settings.CHARS_PER_TOKEN,
            "embedding_calls": len(docs), "embedding_model": settings.EMBEDDING_MODEL,
            "allowed": len(docs) <= settings.MAX_EMBED_CHUNKS, "max_chunks": settings.MAX_EMBED_CHUNKS}


def _reusable(ws: str) -> bool:
    """An earlier upload of the same file is complete and its graph is still in Neo4j."""
    man = W.read_manifest(ws)
    if not man:
        return False
    if man.get("status") in ("ingesting", "embedding"):
        return True  # a job is running
    if man.get("status") not in ("awaiting_confirmation", "ready") or not W.paths(ws)["index"].exists():
        return False
    return W.workspace_fingerprint(ws)["nodes"] > 0


def parse(file_bytes: bytes, filename: str) -> dict:
    """Save the IFC and extract JSON. IFC property sets only, no Excel. No API calls."""
    ws = W.workspace_id_for(file_bytes)
    P = W.paths(ws)
    if _reusable(ws):
        return W.read_manifest(ws)  # same file uploaded again
    P["dir"].mkdir(parents=True, exist_ok=True)
    P["ifc"].write_bytes(file_bytes)
    with _cond:
        _events[ws] = []
    emit(ws, "parse", "running", f"Parsing {filename}")
    t0 = time.monotonic()
    elements = ifc_to_json.run(str(P["ifc"]), [], str(P["json"]))
    model = ifcopenshell.open(str(P["ifc"]))
    projects = model.by_type("IfcBuilding") or model.by_type("IfcProject")
    building = (projects[0].Name if projects and projects[0].Name else "") or os.path.splitext(filename)[0]
    man = {
        "workspace_id": ws, "filename": filename, "name": building, "schema": model.schema,
        "ifc_sha256": hashlib.sha256(file_bytes).hexdigest(), "size_mb": round(len(file_bytes) / 1e6, 2),
        "elements": sum(1 for e in elements if e.get("metadata", {}).get("ifc_type") not in SPATIAL),
        "storeys": storeys_of(model), "estimate": chunk_estimate(elements),
        "status": "ingesting", "step": "graph", "vector_ready": False, "error": None,
        "created": datetime.now().isoformat(timespec="seconds"),
    }
    W.write_json(P["manifest"], man)
    emit(ws, "parse", "done", f"{man['elements']} elements, {len(man['storeys'])} storeys "
                              f"({time.monotonic() - t0:.1f}s)", manifest=man)
    return man


def _build_index(ws: str, elements: list) -> dict:
    storey = W.storey_of_elements(ws)
    index = {}
    for e in elements:
        meta = e.get("metadata", {})
        if meta.get("ifc_type") in SPATIAL or not e.get("global_id"):
            continue
        props, n = {}, 0
        for pset, values in (e.get("properties") or {}).items():
            keep = {k: v for k, v in values.items() if v not in (None, "", k)}
            if keep and n < MAX_PROPS_PER_ELEMENT:
                props[pset] = dict(list(keep.items())[:MAX_PROPS_PER_ELEMENT - n])
                n += len(props[pset])
        index[e["global_id"]] = {"global_id": e["global_id"], "name": meta.get("name", ""),
                                 "ifc_type": meta.get("ifc_type", ""), "tag": meta.get("tag", ""),
                                 "storey": storey.get(e["global_id"]), "psets": props}
    return index


def build_graph(ws: str) -> None:
    """Background job: JSON -> Neo4j (only this demo workspace), then the element index."""
    P = W.paths(ws)
    try:
        W.require_demo_ws(ws)  # build_graph_consolidated starts with DETACH DELETE of this workspace
        emit(ws, "graph", "running", "Building graph in Neo4j")
        t0 = time.monotonic()
        elements = json.loads(P["json"].read_text(encoding="utf-8"))
        man = W.read_manifest(ws)
        graph_consolidated.build_graph_consolidated(elements, ws, str(P["ifc"]), building_name=None)
        graph = W.workspace_fingerprint(ws)
        index = _build_index(ws, elements)
        W.write_json(P["index"], index)
        has_vector = (P["vector"] / "index.faiss").exists()  # same file embedded before: no need to pay again
        man = W.update_manifest(ws, graph=graph, elements=len(index), vector_ready=has_vector,
                                status="ready" if has_vector else "awaiting_confirmation",
                                step="ready" if has_vector else "confirm")
        emit(ws, "graph", "done", f"{graph['nodes']} nodes, {graph['relationships']} relationships "
                                  f"({time.monotonic() - t0:.1f}s)", graph=graph)
        if has_vector:
            emit(ws, "embed", "done", "Vector store from an earlier upload of this file")
            emit(ws, "ready", "done", "Ready")
            return
        est = man["estimate"]
        emit(ws, "confirm", "waiting", f"Embedding needs {est['embedding_calls']} calls "
                                       f"(~{est['est_tokens']:,} tokens). Confirm to continue.", estimate=est)
    except Exception as e:  # noqa: BLE001
        W.update_manifest(ws, status="failed", error=f"{type(e).__name__}: {e}")
        emit(ws, "graph", "failed", f"{type(e).__name__}: {e}")


def embed(ws: str) -> None:
    """Background job: one embedding call per element chunk (costs money; only after the user confirms)."""
    from langchain_community.vectorstores import FAISS
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    P = W.paths(ws)
    try:
        elements = json.loads(P["json"].read_text(encoding="utf-8"))
        docs = [d for d in (vector_store._element_to_document(e, ws) for e in elements) if d]
        if len(docs) > settings.MAX_EMBED_CHUNKS:
            raise ValueError(f"{len(docs)} chunks is more than DEMO_MAX_EMBED_CHUNKS={settings.MAX_EMBED_CHUNKS}")
        W.update_manifest(ws, status="embedding", step="embed")
        emit(ws, "embed", "running", f"Embedding {len(docs)} chunks", done=0, total=len(docs))
        emb = GoogleGenerativeAIEmbeddings(model=settings.EMBEDDING_MODEL, google_api_key=os.getenv("Gemini_key"))
        t0 = time.monotonic()
        vectors, failed = vector_store._embed_all(
            emb, docs, settings.EMBED_WORKERS, 10,
            lambda _v, done: emit(ws, "embed", "running", f"Embedded {done}/{len(docs)}", done=done, total=len(docs)))
        keep = [i for i, v in enumerate(vectors) if v is not None]
        if not keep:
            raise RuntimeError("every chunk failed to embed")
        vdb = FAISS.from_embeddings([(docs[i].page_content, vectors[i]) for i in keep], emb,
                                    metadatas=[docs[i].metadata for i in keep])
        W.demo_dir(ws)  # check the path again right before writing
        P["vector"].mkdir(parents=True, exist_ok=True)
        vdb.save_local(str(P["vector"]))
        W.update_manifest(ws, status="ready", step="ready", vector_ready=True,
                          vector={"chunks": len(keep), "failed": len(failed), "model": settings.EMBEDDING_MODEL,
                                  "seconds": round(time.monotonic() - t0, 1)})
        emit(ws, "embed", "done", f"{len(keep)}/{len(docs)} chunks embedded ({len(failed)} failed)")
        emit(ws, "ready", "done", "Ready")
    except Exception as e:  # noqa: BLE001
        W.update_manifest(ws, status="failed", step="embed", error=f"{type(e).__name__}: {e}")
        emit(ws, "embed", "failed", f"{type(e).__name__}: {e}")


def mark_interrupted() -> None:
    """Jobs die with the server; say so instead of showing them as running forever."""
    for man in W.list_workspaces():
        if man.get("status") in ("ingesting", "embedding"):
            W.update_manifest(man["workspace_id"], status="failed", error="interrupted by a server restart")


def start(target, ws: str) -> None:
    threading.Thread(target=target, args=(ws,), daemon=True, name=f"{target.__name__}-{ws}").start()
