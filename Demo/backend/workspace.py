import hashlib
import json
import os
import re
import shutil
from pathlib import Path

from neo4j import READ_ACCESS, GraphDatabase

import settings

_WS_RE = re.compile(r"^demo_[0-9a-f]{12}$")


class IsolationError(RuntimeError):
    pass


def workspace_id_for(file_bytes: bytes) -> str:
    return settings.WS_PREFIX + hashlib.sha256(file_bytes).hexdigest()[:12]


def require_demo_ws(ws: str) -> str:
    if not isinstance(ws, str) or not _WS_RE.match(ws) or ws in settings.PROTECTED_WORKSPACES:
        raise IsolationError(f"not a demo workspace id: {ws!r}")
    return ws


def demo_dir(ws: str) -> Path:
    d = (settings.DATA_DIR / require_demo_ws(ws)).resolve()
    if settings.DATA_DIR not in d.parents:
        raise IsolationError(f"path outside the demo data folder: {d}")
    for p in settings.PROTECTED_PATHS:
        if d == p.resolve() or p.resolve() in d.parents:
            raise IsolationError(f"path inside the research data: {d}")
    return d


def paths(ws: str) -> dict:
    d = demo_dir(ws)
    return {"dir": d, "ifc": d / "model.ifc", "json": d / "elements.json", "index": d / "index.json",
            "vector": d / "vector_store", "manifest": d / "manifest.json"}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def read_manifest(ws: str) -> dict | None:
    return read_json(paths(ws)["manifest"])


def update_manifest(ws: str, **changes) -> dict:
    man = read_manifest(ws) or {"workspace_id": ws}
    man.update(changes)
    write_json(paths(ws)["manifest"], man)
    return man


def list_workspaces() -> list[dict]:
    if not settings.DATA_DIR.exists():
        return []
    out = []
    for d in sorted(settings.DATA_DIR.iterdir()):
        if d.is_dir() and _WS_RE.match(d.name):
            m = read_manifest(d.name)
            if m:
                out.append(m)
    return sorted(out, key=lambda m: m.get("created", ""), reverse=True)


def driver():
    return GraphDatabase.driver(os.getenv("NEO4J_URI"), auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")),
                                notifications_min_severity="OFF")


def read_query(cypher: str, **params) -> list[dict]:
    with driver() as d, d.session(default_access_mode=READ_ACCESS) as s:
        return [r.data() for r in s.run(cypher, **params)]


def workspace_counts() -> dict:
    rows = read_query("MATCH (n) WHERE n.workspace_id IS NOT NULL RETURN n.workspace_id AS w, count(*) AS c")
    return {r["w"]: r["c"] for r in rows}


def workspace_fingerprint(ws: str) -> dict:
    """Node and relationship counts plus a hash of the sorted global_ids (read only)."""
    n = read_query("MATCH (n) WHERE n.workspace_id = $w RETURN count(n) AS c", w=ws)[0]["c"]
    r = read_query("MATCH (n)-[r]->() WHERE n.workspace_id = $w RETURN count(r) AS c", w=ws)[0]["c"]
    gids = [x["g"] for x in read_query("MATCH (n) WHERE n.workspace_id = $w AND n.global_id IS NOT NULL "
                                       "RETURN n.global_id AS g ORDER BY g", w=ws)]
    return {"nodes": n, "relationships": r, "gid_sha256": hashlib.sha256("\n".join(gids).encode()).hexdigest()}


def storey_of_elements(ws: str) -> dict:
    """global_id -> storey name, taken from the graph so it matches what the agents see."""
    rows = read_query("MATCH (f:BuildingStorey {workspace_id: $w})-[:CONTAINS_ELEMENT]->(a) "
                      "RETURN a.global_id AS g, f.name AS s", w=ws)
    return {r["g"]: r["s"] for r in rows}


def delete_workspace(ws: str) -> dict:
    require_demo_ws(ws)
    deleted = 0
    with driver() as d, d.session() as s:
        while True:
            c = s.run("MATCH (n) WHERE n.workspace_id = $w WITH n LIMIT 5000 DETACH DELETE n RETURN count(n) AS c",
                      w=ws).single()["c"]
            deleted += c
            if c == 0:
                break
    folder = demo_dir(ws)
    if folder.exists():
        shutil.rmtree(folder)
    return {"workspace_id": ws, "deleted_nodes": deleted}
