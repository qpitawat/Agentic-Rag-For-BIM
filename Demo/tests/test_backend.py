import hashlib
import json
import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "Demo/backend"))
os.environ["DEMO_DATA_DIR"] = tempfile.mkdtemp(prefix="demo_test_")
os.environ.setdefault("DEMO_LLM_MODEL", "test-model")

import settings  # noqa: E402
import workspace as W  # noqa: E402
import ingest  # noqa: E402
import evidence as EV  # noqa: E402

real_cite = EV.cite_chunks

IFC = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Data/DuplexTest/Duplex_A_20110907.ifc"
results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + name + ("" if ok or not detail else f"  -> {detail}"))


def folder_hash(p: Path) -> str:
    h = hashlib.sha256()
    for f in sorted(p.rglob("*")) if p.exists() else []:
        if f.is_file():
            st = f.stat()
            h.update(f"{f.relative_to(p)}|{st.st_size}|{st.st_mtime_ns}".encode())
    return h.hexdigest()


def others():
    names = set(W.workspace_counts()) | settings.PROTECTED_WORKSPACES
    return {w: W.workspace_fingerprint(w) for w in sorted(names) if not w.startswith(settings.WS_PREFIX)}


# guards
for bad in ("chamchuri_01_v1", "chamchuri_01", "demo_", "demo_../../Data", "demo_ABCDEF123456", "x_demo_0123456789ab"):
    try:
        W.require_demo_ws(bad)
        check(f"guard refuses {bad!r}", False)
    except W.IsolationError:
        check(f"guard refuses {bad!r}", True)

# Cypher rewrite for evidence
q = EV.evidence_queries("MATCH (f:BuildingStorey {name:'Level 1'})-[:CONTAINS_ELEMENT]->(d:IfcDoor) "
                        "WHERE f.workspace_id = $workspace_id RETURN d.name ORDER BY d.name LIMIT 3")
check("rewrite keeps ORDER BY / LIMIT", any("d.name, d.global_id AS __gid ORDER BY d.name LIMIT 3" in x for _, x in q), q)
q = EV.evidence_queries("MATCH (a:Asset) WHERE a.workspace_id=$workspace_id RETURN count(a) AS n")
check("rewrite of an aggregate returns the counted rows",
      any(x.endswith("RETURN DISTINCT a.global_id AS __gid LIMIT 300") for _, x in q), q)
check("strings are not searched for keywords",
      EV._node_vars("MATCH (a) WHERE a.name = '(x:Fake)' RETURN a") == ["a"])
check("UNION queries give no evidence", EV.evidence_queries("MATCH (a) RETURN a UNION MATCH (b) RETURN b") == [])

sentinel = None
if not any(not w.startswith(settings.WS_PREFIX) for w in W.workspace_counts()):
    sentinel = f"isolation_sentinel_{uuid.uuid4().hex[:8]}"
    with W.driver() as d, d.session() as s:
        s.run("CREATE (:Asset {global_id:'S1', workspace_id:$w})-[:HAS_PART]->(:Asset {global_id:'S2', workspace_id:$w})",
              w=sentinel)
    print(f"(no non-demo data in Neo4j, added sentinel workspace {sentinel})")

paper_store = ROOT / "Data/Chamchuri/vector_store"
store_before = folder_hash(paper_store)
try:
    before = others()
    data = IFC.read_bytes() + b" "  # own workspace id, so the real demo copy of this file is not touched
    man = ingest.parse(data, IFC.name)
    ws = man["workspace_id"]
    ingest.build_graph(ws)
    man = W.read_manifest(ws)
    index = W.read_json(W.paths(ws)["index"])
    check("ingest stops before embedding", man["status"] == "awaiting_confirmation" and not man["vector_ready"], man)
    check("estimate is ready before embedding", man["estimate"]["embedding_calls"] > 0)
    check("graph has nodes", man["graph"]["nodes"] > 0, man.get("graph"))
    check("element index has storeys", sum(1 for e in index.values() if e["storey"]) > 0)
    after = others()
    check("other workspaces unchanged (nodes, rels, global_id hash)", before == after)
    check("chamchuri_01_v1 unchanged", before.get("chamchuri_01_v1") == after.get("chamchuri_01_v1"))
    check("Data/Chamchuri/vector_store unchanged", folder_hash(paper_store) == store_before)
    check("same file again reuses the workspace", ingest.parse(data, IFC.name)["workspace_id"] == ws)
    check("files are inside DEMO_DATA_DIR", settings.DATA_DIR in W.paths(ws)["dir"].parents)

    # evidence from a real query on the demo graph
    cy = ("MATCH (f:BuildingStorey)-[:CONTAINS_ELEMENT]->(d:IfcDoor) WHERE f.workspace_id = $workspace_id "
          "RETURN f.name AS storey, count(d) AS doors")
    ev = EV.graph_evidence(cy, ws, index)
    check("graph evidence found", len(ev) > 0)
    check("every evidence id exists in the model", all(e["global_id"] in index for e in ev))
    check("evidence is the doors only", ev and all(index[e["global_id"]]["ifc_type"] == "IfcDoor" for e in ev))

    # API with the agents stubbed out
    from fastapi.testclient import TestClient
    import agents
    import app as appmod

    class Doc:
        def __init__(self, gid):
            self.metadata, self.page_content = {"global_id": gid}, f"chunk {gid}"

    some = list(index)[:3]

    def fake_run(answer, route="hybrid", cypher=""):
        return lambda mode, w, vp, q: {"final_answer": answer, "route": route, "cypher_query": cypher,
                                       "graph_result": "[{'x': 1}]" if cypher else "", "log": [], "total_tokens": 10,
                                       "router_tokens": 0, "retrieved_docs": [Doc(g) for g in some]}

    c = TestClient(appmod.app)
    agents.run = fake_run("I don't know.", cypher=cy)
    EV.cite_chunks = lambda q, a, d: (some, 5)
    r = c.post(f"/api/models/{ws}/chat", json={"question": "How many doors are on Level 9?", "mode": "hybrid"}).json()
    check("declined answer has empty evidence", r["declined"] and r["evidence"] == [], r)
    check("decline reason names the missing storey", "Level 9" in (r["decline_reason"] or ""), r["decline_reason"])

    agents.run = fake_run("There are 7 doors.", cypher=cy)
    EV.cite_chunks = lambda q, a, d: (some[:1] + ["made-up-id"], 5)
    r = c.post(f"/api/models/{ws}/chat", json={"question": "How many doors per storey?", "mode": "hybrid"}).json()
    ids = [e["global_id"] for e in r["evidence"]]
    check("answer evidence ids all exist", ids and all(g in index for g in ids), ids[:5])
    check("made-up chunk id is dropped", "made-up-id" not in ids)
    check("response has the documented fields", {"answer", "declined", "decline_reason", "evidence", "route", "cypher",
                                                 "retrieved_chunk_ids", "latency_ms", "tokens"} <= set(r))

    # the real citation filter, with a stub model that also returns an id it was not given
    import langchain_google_genai

    class StubLLM:
        def __init__(self, **kw):
            pass

        def with_structured_output(self, schema, include_raw=False):
            class R:
                def invoke(self, prompt):
                    return {"parsed": schema(chunk_ids=[some[1], "AHU-99-999", some[1]]), "raw": None}
            return R()

    saved = langchain_google_genai.ChatGoogleGenerativeAI
    langchain_google_genai.ChatGoogleGenerativeAI = StubLLM
    try:
        cited, _ = real_cite("q", "a", [Doc(g) for g in some])
    finally:
        langchain_google_genai.ChatGoogleGenerativeAI = saved
    check("citation filter keeps only retrieved ids, once each", cited == [some[1]], cited)

    check("ifc served", c.get(f"/api/models/{ws}/ifc").content == data)
    check("non-demo id refused", c.get("/api/models/chamchuri_01_v1").status_code == 400)
    check("delete refuses non-demo id", c.delete("/api/models/chamchuri_01_v1").status_code == 400)
    qs = c.get(f"/api/models/{ws}/questions").json()
    check("seven demo questions", len(qs) == 7, [x["kind"] for x in qs])
    print(json.dumps(qs, ensure_ascii=False, indent=1))
    check("unknown mode is refused", c.post(f"/api/models/{ws}/chat", json={"question": "x", "mode": "y"}).status_code == 400)

    res = c.delete(f"/api/models/{ws}").json()
    check("delete removes the demo workspace", W.workspace_fingerprint(ws)["nodes"] == 0 and not W.paths(ws)["dir"].exists(), res)
    check("other workspaces unchanged after delete", others() == before)
finally:
    if sentinel:
        with W.driver() as d, d.session() as s:
            s.run("MATCH (n) WHERE n.workspace_id = $w DETACH DELETE n", w=sentinel)
        print(f"(sentinel {sentinel} removed)")

print(f"\npassed {sum(results)}/{len(results)}")
sys.exit(0 if all(results) else 1)
