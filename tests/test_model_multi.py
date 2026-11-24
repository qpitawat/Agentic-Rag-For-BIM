"""
ทดสอบ model_multi แบบไม่ใช้ Neo4j / LLM จริง: prompt, การส่งอาคาร, การไม่รวมผลข้ามอาคารโดยเงียบ

  python tests/test_model_multi.py
"""

import re
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from model_multi import GraphAgent, HybridAgent, VectorAgent, campus  # noqa: E402

ALL = ["chamchuri_01", "chamchuri_02", "chamchuri_03"]
checks = []


def check(name, ok, detail=""):
    checks.append(ok)
    print(("PASS " if ok else "FAIL ") + name + (f" — {detail}" if detail and not ok else ""))


class FakeGraph:
    schema = "Node properties: Asset {tag}"

    def __init__(self):
        self.calls = []

    def refresh_schema(self):
        pass

    def query(self, q, params=None):
        self.calls.append((q, params))
        if "BuildingStorey" in q:
            return [{"n": "ระดับพื้นชั้น 1"}, {"n": "ระดับพื้นชั้น 2"}]
        if "UNWIND" in q:
            return [{"Building": w, "n": 1} for w in (params or {}).get("workspace_ids", [])]
        return []


def fake_doc(ws):
    return SimpleNamespace(page_content=f"doc of {ws}", metadata={"global_id": f"gid-{ws}", "workspace_id": ws})


search_calls = []


def fake_search(q, wss, k):
    """แทน _search ของ store รวม: ค้นครั้งเดียว คืน 1 chunk ต่ออาคารที่เลือก"""
    search_calls.append(list(wss))
    return [(w, fake_doc(w)) for w in wss]


fake_llm = SimpleNamespace(invoke=lambda p: SimpleNamespace(content="ANSWER", usage_metadata=None, prompt=p))
empty_usage = SimpleNamespace(prompt_token_count=0, cached_content_token_count=0, candidates_token_count=0,
                              thoughts_token_count=0, total_token_count=0)

# ---- ทะเบียนอาคาร
check("ไม่ระบุอาคาร = ทุกอาคาร", campus.workspace_ids_of({}) == ALL)
check("workspace_id เดียวยังใช้ได้", campus.workspace_ids_of({"workspace_id": "chamchuri_02"}) == ["chamchuri_02"])
check("เรียงและไม่ซ้ำ", campus.workspace_ids_of({"workspace_ids": ["chamchuri_03", "chamchuri_01", "chamchuri_03"]}) == ["chamchuri_01", "chamchuri_03"])
check("คำถามระบุชื่ออาคาร ค้นเฉพาะอาคารนั้น",
      campus.buildings_named_in("Which has more AC: Synthetic Chamchuri 03 or อาคารเฉลิมราชกุมารี 60 พรรษา?", ALL) == ["chamchuri_01", "chamchuri_03"])
check("คำถามไม่ระบุชื่อ ค้นทุกอาคาร", campus.buildings_named_in("Which building has the most AC?", ALL) == ALL)

# ---- prompt ของ Graph และ Hybrid
for mod in (GraphAgent, HybridAgent):
    n = mod.__name__.split(".")[-1]
    prompt = mod._build_cypher_prompt("CAMPUS-LIST", "Q?", "SCHEMA")
    check(f"{n}: ไม่เหลือ $workspace_id แบบอาคารเดียว", not re.search(r"\$workspace_id\b", prompt))
    check(f"{n}: มีรายชื่ออาคารใน prompt", "CAMPUS-LIST" in prompt)
    shots = mod._FEW_SHOT_EXAMPLES.split("Q: ")[1:]
    bad = [s[:40] for s in shots if "UNWIND" not in s or "ws AS Building" not in s]
    check(f"{n}: ตัวอย่างทุกข้อค้นทีละอาคารและคืนอาคาร ({len(shots)} ข้อ)", not bad, str(bad))
    bad = [s[:40] for s in shots for w in re.findall(r"(?m)^\s*WITH\b([^\n]*)", s) if not w.strip().startswith("ws")]
    check(f"{n}: ทุก WITH ในตัวอย่างพก ws", not bad, str(bad))
    s, d = mod._split_cached_prompt("CAMPUS-LIST", "Q?", "SCHEMA")
    check(f"{n}: ส่วน cache ไม่มีคำถาม และมีรายชื่ออาคาร", "CAMPUS-LIST" in s and "Q?" not in s and "Q?" in d)

# ---- GraphAgent: Cypher เดียว ส่งทุกอาคาร
fg = FakeGraph()
GraphAgent.GRAPH_DB = fg
GraphAgent._generate_cypher_cached = lambda *a, **k: ("UNWIND $workspace_ids AS ws RETURN ws AS Building", empty_usage)
seen = {}
GraphAgent.llm = SimpleNamespace(invoke=lambda p: (seen.update(p=p), SimpleNamespace(content="ANSWER", usage_metadata=None))[1])
r = GraphAgent.graph_agent_node({"query": "Which building has the most AC?", "workspace_ids": ALL, "log": []})
run = [c for c in fg.calls if c[0].startswith("UNWIND")]
check("GraphAgent: รัน Cypher ครั้งเดียว", len(run) == 1)
check("GraphAgent: ส่งครบทุกอาคาร", run[0][1] == {"workspace_ids": ALL})
check("GraphAgent: คำตอบผ่าน", r["final_answer"] == "ANSWER")
check("GraphAgent: prompt ตอบมีชื่ออาคารและชั้น", "Synthetic Chamchuri 03" in seen["p"] and "storeys" in seen["p"])
check("GraphAgent: มีกฎชั้นที่ไม่มีในอาคาร", "never treat it as 0" in seen["p"])
n_before = len([c for c in fg.calls if "refresh" in c[0]])
GraphAgent.graph_agent_node({"query": "Q2", "workspace_ids": ["chamchuri_02"], "log": []})
check("GraphAgent: ชุดอาคารต่างกัน state แยกกัน", len(GraphAgent._workspace_states) == 2)
GraphAgent.graph_agent_node({"query": "Q3", "workspace_ids": list(reversed(ALL)), "log": []})
check("GraphAgent: ลำดับอาคารไม่ทำให้ state ซ้ำ", len(GraphAgent._workspace_states) == 2)

# ---- VectorAgent: ค้นต่ออาคาร ติดป้าย / store ขาดต้องบอก
VectorAgent.has_vector = lambda ws: True
VectorAgent._search = fake_search
VectorAgent._count_embedding_tokens = lambda t: 1
vseen = {}
VectorAgent._llm = SimpleNamespace(invoke=lambda p: (vseen.update(p=p), SimpleNamespace(content="ANSWER", usage_metadata=None))[1])
r = VectorAgent.vector_agent_node({"query": "Which building has the most AC?", "workspace_ids": ALL, "log": []})
check("VectorAgent: ทุก chunk มีป้ายอาคาร", all(f"[Building: {campus.building_name(w)}] Content: doc of {w}" in r["vector_result"] for w in ALL))
r = VectorAgent.vector_agent_node({"query": "AC in Synthetic Chamchuri 02?", "workspace_ids": ALL, "log": []})
check("VectorAgent: ระบุชื่ออาคาร ค้นเฉพาะอาคารนั้น", "doc of chamchuri_02" in r["vector_result"] and "doc of chamchuri_01" not in r["vector_result"])
check("VectorAgent: ค้น store รวมครั้งเดียวต่อคำถาม พร้อมทุกอาคารที่เลือก", search_calls[-2:] == [ALL, ["chamchuri_02"]], str(search_calls))
VectorAgent.has_vector = lambda ws: ws != "chamchuri_03"
r = VectorAgent.vector_agent_node({"query": "Which building has the most AC?", "workspace_ids": ALL, "log": []})
check("VectorAgent: store ขาดอาคารเดียว ไม่ตอบจากอาคารที่เหลือ", r["final_answer"].startswith("Error") and "Synthetic Chamchuri 03" in r["final_answer"])

# ---- HybridAgent: ป้ายอาคารใน context, hint ครบทุกอาคาร, store ขาดต้องบอกใน context
fg = FakeGraph()
HybridAgent.GRAPH_DB = fg
HybridAgent.has_vector = lambda ws: ws != "chamchuri_03"
HybridAgent._search = fake_search
HybridAgent._count_embedding_tokens = lambda t: 1
sent = {}
HybridAgent._generate_cypher_cached = lambda key, ws, suffix, log: (sent.update(suffix=suffix), ("UNWIND $workspace_ids AS ws RETURN ws AS Building", empty_usage))[1]
hseen = {}
HybridAgent.llm = SimpleNamespace(invoke=lambda p: (hseen.update(p=p), SimpleNamespace(content="ANSWER", usage_metadata=None))[1])
r = HybridAgent.hybrid_agent_node({"query": "Which building has the most AC?", "workspace_ids": ALL, "log": []})
check("HybridAgent: chunk มีป้ายอาคาร", "[Building: Synthetic Chamchuri 02] doc of chamchuri_02" in r["vector_result"])
check("HybridAgent: hint มีทุกอาคารที่มี store", "doc of chamchuri_01" in sent["suffix"] and "doc of chamchuri_02" in sent["suffix"])
check("HybridAgent: แจ้งอาคารที่ไม่มี store ใน context", "No vector store available for: Synthetic Chamchuri 03" in hseen["p"])
check("HybridAgent: ส่งครบทุกอาคารให้ Cypher", [c for c in fg.calls if c[0].startswith("UNWIND")][0][1] == {"workspace_ids": ALL})
check("HybridAgent: ค้น store รวมครั้งเดียว เฉพาะอาคารที่มีใน store", search_calls[-1] == ["chamchuri_01", "chamchuri_02"], str(search_calls[-1:]))
check("HybridAgent: retrieved มี workspace_id ทุก chunk", all(r.get("workspace_id") == r["workspace"] for r in r["retrieved"]), str(r["retrieved"]))

print(f"\nผ่าน {sum(checks)}/{len(checks)}")
sys.exit(0 if all(checks) else 1)
