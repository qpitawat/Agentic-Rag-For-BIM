"""
เฟส 8 งานรายงาน 2: ไฟล์ภาคผนวกใน Results/report2/appendix/  (ไม่เรียก LLM)

  python experiments/phase8_appendix.py            ทุกส่วน
  python experiments/phase8_appendix.py --no-db    ข้ามส่วนที่อ่าน Neo4j (s331 จะไม่มีตารางจำนวน)

ส่วนที่ทำ:
  B_question_set.xlsx  legacy 100 ข้อ (+ เหตุผลข้อ Negative จาก mapping_legacy_negative.xlsx) + คลัง 231 ข้อ
  C_prompts.md         prompt ก่อนแก้ (tag pre-planB-2026-10-01) / หลังแก้ (working tree) + diff, router
  C_cypher_examples.md ตัวอย่าง Cypher จริง 3 สำเร็จ 3 ล้มเหลว
  s331_pipeline.md     pipeline ย่อ, ตัวอย่างเอกสาร vector, schema + จำนวน (Neo4j อ่านอย่างเดียว)
  s37_environment.md   เวอร์ชันซอฟต์แวร์และสเปกเครื่อง
Neo4j: ใช้ session แบบ READ เท่านั้น ไม่เขียน ไม่ ingest · ไม่พิมพ์/ไม่บันทึกค่าใน .env
"""

import ast
import difflib
import json
import os
import platform
import re
import subprocess
import sys
from datetime import date
from importlib import metadata
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent.parent
R2 = SRC / "Results/report2"
APX = R2 / "appendix"
TAG = "pre-planB-2026-10-01"
PAPER_COMMIT = "d7afd87"
PAPER_FB = R2 / "p3/paper_regraded/graph_fallback_eval_20260820_165314.xlsx"
SECRET_RE = re.compile(r"AIza[0-9A-Za-z_\-]{20,}|neo4j\+s?://[^\s'\"]+|sk-[A-Za-z0-9]{20,}")


def git(*a):
    return subprocess.run(["git", *a], cwd=SRC, capture_output=True, text=True, encoding="utf-8").stdout


def src_at(rev, path):
    return git("show", f"{rev}:{path}") if rev else (SRC / path).read_text(encoding="utf-8")


def segments(source, names):
    """ข้อความต้นฉบับของฟังก์ชัน/ตัวแปรระดับโมดูลตามชื่อ (ไม่ import โมดูล)"""
    tree, lines, out = ast.parse(source), source.splitlines(), {}
    for n in tree.body:
        nm = n.name if isinstance(n, (ast.FunctionDef, ast.ClassDef)) else (
            n.targets[0].id if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name) else None)
        if nm in names:
            out[nm] = "\n".join(lines[n.lineno - 1:n.end_lineno])
    return out


def write(path, text):
    hits = SECRET_RE.findall(text)
    if hits:
        raise SystemExit(f"พบข้อความคล้ายความลับใน {path.name} ({len(hits)} จุด) — ไม่เขียนไฟล์")
    path.write_text(text, encoding="utf-8")
    print("wrote", path.relative_to(SRC))


# ---------------------------------------------------------------- B
def question_set():
    gt = json.loads((SRC / "Data/Chamchuri/ground_truth.json").read_text(encoding="utf-8"))
    rows = [{"order": i, "query_id": c["query_id"], "category": c.get("category"), "sub_category": c.get("sub_category"),
             "question": c["question"], "expected_claims": ", ".join(map(str, c.get("expected_claims") or [])),
             "answer_type": c.get("answer_type"), "must_reject": c.get("must_reject", False)}
            for i, c in enumerate(gt, 1)]
    leg = pd.DataFrame(rows)
    m = pd.read_excel(R2 / "mapping_legacy_negative.xlsx", "mapping")
    ok = m.user_ok.astype(str).str.upper().str.strip()
    pick = lambda u, p: [uu if o == "N" and pd.notna(uu) else pp for o, uu, pp in zip(ok, m[u], m[p])]
    m["negative_type"], m["negative_reason"] = pick("user_type", "proposed_type"), pick("user_reason", "proposed_reason")
    m["no_answer_source"] = pick("user_no_answer_source", "proposed_no_answer_source")
    m["why_reject"] = m.evidence
    m["mapping_status"] = ok.map({"Y": "confirmed", "N": "edited by owner"}).fillna("proposed (not yet reviewed)")
    leg = leg.merge(m[["query_id", "negative_type", "negative_reason", "no_answer_source", "why_reject", "mapping_status"]],
                    on="query_id", how="left")
    pool = pd.read_csv(R2 / "questions_pool231.csv")
    readme = pd.DataFrame([
        ("legacy100", "Data/Chamchuri/ground_truth.json (sha256 in Results/report2/p3/*/manifest.json); order = file order"),
        ("legacy100.negative_*", "from Results/report2/mapping_legacy_negative.xlsx; mapping_status says whether the owner reviewed it"),
        ("legacy100.why_reject", "evidence column of the mapping (why the data cannot answer)"),
        ("pool231", "Results/report2/questions_pool231.csv (Phase 4 pool qset_pool231_s2026; subsets = sweep ratios)"),
        ("generated", f"experiments/phase8_appendix.py on {date.today().isoformat()}"),
    ], columns=["sheet/column", "source"])
    with pd.ExcelWriter(APX / "B_question_set.xlsx") as w:
        readme.to_excel(w, sheet_name="README", index=False)
        leg.to_excel(w, sheet_name="legacy100", index=False)
        pool.to_excel(w, sheet_name="pool231", index=False)
    print("wrote appendix/B_question_set.xlsx", leg.shape, pool.shape,
          "| negative reviewed:", int((leg.mapping_status.fillna("").str.startswith(("confirmed", "edited"))).sum()),
          "of", int(leg.must_reject.sum()))


# ---------------------------------------------------------------- C prompts
PROMPT_PARTS = [
    ("model/GraphAgent.py", ["_FEW_SHOT_EXAMPLES", "_build_cypher_prompt", "_build_cypher_fix_prompt", "_build_answer_prompt"]),
    ("model/HybridAgent.py", ["_FEW_SHOT_EXAMPLES", "_build_cypher_prompt", "_build_cypher_fix_prompt", "_build_synthesis_prompt"]),
    ("model/VectorAgent.py", ["_build_answer_prompt"]),
]
ROUTER_PARTS = [
    ("router/keyword_router.py", None),
    ("router/llm_router.py", ["_PROMPT_TEMPLATE"]),
    ("router/graph_fallback_router.py", ["_REFUSAL_PHRASES", "DEFAULT_TOP_K"]),
]


def prompts():
    L = ["# ภาคผนวก ค: Prompt ของระบบ", "",
         f"สร้างโดย `experiments/phase8_appendix.py` ({date.today().isoformat()}) จากซอร์สโดยตรง ไม่ได้พิมพ์ใหม่",
         "", "- **ก่อนแก้** = git tag `pre-planB-2026-10-01` (commit "
         + git("rev-parse", "--short", TAG + "^{commit}").strip() + ") ตามที่สเปกกำหนด",
         f"- **หลังแก้** = working tree ปัจจุบัน (HEAD {git('rev-parse', '--short', 'HEAD').strip()}) ซึ่งเป็นโค้ดที่รันเฟส 3–4",
         f"- **ข้อควรระวัง:** ผลของ paper รัน 30 ก.ค.–20 ส.ค. 2026 ส่วน tag เป็นสถานะ 1 ต.ค. ซึ่งมีกฎหัวข้อ VI (เพิ่ม 22–30 ก.ย.) แล้ว "
         f"commit ที่ใกล้การรันของ paper ที่สุดคือ `{PAPER_COMMIT}` (18 ส.ค.) ส่วนต่าง {PAPER_COMMIT} → tag อยู่ในหัวข้อสุดท้าย",
         "- `{...}` ในข้อความคือช่องที่โค้ดเติมตอนรัน: `{db_schema}` = schema จาก Neo4j, `{live_values}` = ค่าจริงของ property ที่ใช้บ่อย, "
         "`{query}` = คำถาม, `{graph_data}`/`{vector_data}`/`{context_text}` = ผลค้นหา",
         "- ไม่มีค่าความลับในไฟล์นี้ (สคริปต์ตรวจรูปแบบ API key / URI ก่อนเขียน)", ""]
    L += ["## สรุปส่วนที่เปลี่ยน (tag → ปัจจุบัน)", "", "```", git("diff", "--stat", TAG, "--",
          *[p for p, _ in PROMPT_PARTS], *[p for p, _ in ROUTER_PARTS]).strip() or "(ไม่มี)", "```",
          "", "router และ VectorAgent ไม่เปลี่ยนตั้งแต่ tag", ""]
    for path, names in PROMPT_PARTS:
        before, after = segments(src_at(TAG, path), names), segments(src_at(None, path), names)
        L += [f"## {path}", ""]
        for nm in names:
            b, a = before.get(nm, ""), after.get(nm, "")
            L += [f"### `{nm}`", ""]
            if b == a:
                L += ["ไม่เปลี่ยนระหว่างก่อน/หลังแก้", "", "```python", a, "```", ""]
                continue
            diff = "\n".join(difflib.unified_diff(b.splitlines(), a.splitlines(), "before (tag)", "after (current)", lineterm="", n=2))
            L += ["**ส่วนที่เปลี่ยน (diff)**", "", "```diff", diff, "```", "",
                  "<details><summary>ก่อนแก้ (เต็ม)</summary>", "", "```python", b, "```", "", "</details>", "",
                  "**หลังแก้ (เต็ม)**", "", "```python", a, "```", ""]
    L += ["## Router", ""]
    for path, names in ROUTER_PARTS:
        s = src_at(None, path)
        body = s if names is None else "\n\n".join(segments(s, names).values())
        same = src_at(TAG, path) == s
        L += [f"### {path}" + (" (ไม่เปลี่ยนตั้งแต่ tag)" if same else " (เปลี่ยนหลัง tag)"), "", "```python", body.strip(), "```", ""]
    L += [f"## ส่วนต่างระหว่าง commit ใกล้การรัน paper (`{PAPER_COMMIT}`) กับ tag", "",
          "ส่วนนี้คือกฎที่เพิ่มระหว่างการรัน paper กับ tag (เฉพาะ GraphAgent; HybridAgent มีกฎชุดเดียวกัน)", "",
          "```diff", git("diff", PAPER_COMMIT, TAG, "--", "model/GraphAgent.py").strip(), "```", ""]
    write(APX / "C_prompts.md", "\n".join(L))


# ---------------------------------------------------------------- C cypher examples
def cypher_examples():
    P = pd.read_excel(PAPER_FB, "Results")
    cur = sorted((R2 / "p3").glob("p3_cur_fb_run1/graph_fallback_eval_*.xlsx"))[0]
    C = pd.read_excel(cur, "Results")
    picks = [
        ("success", "paper", P, "graph", "F-013", 1, "Factual: ค้นจากรหัสรุ่นในหลายฟิลด์ (OR) แล้วคืน brand/floor"),
        ("success", "paper", P, "graph", "M-002", 1, "Multi-hop: หา ACU ก่อน แล้ว join FCU ด้วยค่า property `linked_unit` และรวม BTU"),
        ("success", "r2 (ปัจจุบัน)", C, "graph", "N-006", 1,
         "Negative: OPTIONAL MATCH นับ asset บนชั้นก่อน เพื่อแยก 'ชั้นไม่มี' ออกจาก 'มีชั้นแต่ไม่มีของ' · "
         "LLM grader ให้ถูก แต่ grader substring ของ paper ให้ FP เพราะ 'does not exist' ไม่อยู่ในรายการวลีปฏิเสธ (ดู notes เฟส 3 เรื่อง Hybrid RA)"),
        ("failure", "paper", P, "graph", "N-017", 1,
         "ลานจอดเฮลิคอปเตอร์: ข้อมูลไม่มีเรื่องนี้ แต่ระบบตอบ 'No' (ผลว่าง/0 ถูกอ่านเป็น 'ไม่มี' แทน 'ไม่ทราบ')"),
        ("failure", "paper", P, "hybrid", "N-024", 1,
         "ถามเลขครุภัณฑ์ (คอลัมน์ว่างทุกแถว) ระบบเอา tag ของเครื่องมาตอบแทน"),
        ("failure", "paper", P, "graph", "M-010", 1,
         "ผลว่าง: Cypher สมมติว่า ACU เก็บรายชื่อ FCU ใน `linked_unit` แต่ในข้อมูลความสัมพันธ์เก็บฝั่ง FCU จึงไม่ได้แถวใด → 'I don't know'"),
    ]
    L = ["# ภาคผนวก ค: ตัวอย่าง Cypher จาก trace จริง", "",
         f"สร้างโดย `experiments/phase8_appendix.py` · paper = `{PAPER_FB.relative_to(SRC)}` · r2 = `{cur.relative_to(SRC)}`",
         "· verdict: แถว paper = คอลัมน์ในไฟล์ (grader substring ของ paper) · แถว r2 = LLM grader และ substring · Cypher/แถว/คำตอบคัดลอกจากไฟล์ผลตรงๆ (แถวยาวตัดที่ 1,500 ตัวอักษร)", ""]
    for kind, lab, D, agent, q, run, why in picks:
        if q is None:
            continue
        r = D[(D.Agent == agent) & (D["Query ID"] == q) & (D.Run == run)].iloc[0]
        res = str(r["Graph Result"]) if pd.notna(r["Graph Result"]) else "(ว่าง — Cypher ไม่คืนแถว)"
        L += [f"## {'สำเร็จ' if kind == 'success' else 'ล้มเหลว'}: {q} ({agent}, {lab}, รอบ {run})", "",
              f"- **คำถาม:** {r.Query}", f"- **เฉลย:** " + ("ต้องปฏิเสธ (ข้อมูลไม่มีคำตอบ)" if r["Must Reject"] == True else str(r["Expected Claims"])),
              f"- **ประเด็น:** {why}", f"- **TP/TN/FP/FN:** {int(r.TP)}/{int(r.TN)}/{int(r.FP)}/{int(r.FN)}"
              + (f" (LLM grader) · substring {int(r['TP (substring)'])}/{int(r['TN (substring)'])}/{int(r['FP (substring)'])}/{int(r['FN (substring)'])}"
                 if "TP (substring)" in r else " (grader substring ของ paper)"), "",
              "```cypher", str(r["Cypher Query"]).strip(), "```", "", "**แถวที่ได้**", "", "```", res[:1500], "```", "",
              "**คำตอบ**", "", "> " + str(r["Agent Answer"]).strip().replace("\n", "\n> "), ""]
    L += ["อีกตัวอย่างล้มเหลวของระบบปัจจุบัน (คอลัมน์ระบุตัวทำให้รหัสที่ถามหายไปจาก Context) อยู่ใน `notes_for_claude.md` เฟส 3 (F-013, R-016, M-002) "
          "และกรณีล้มเหลวของ paper บนระบบปัจจุบันอยู่ใน `appendix/p3_failure_cases.md`", ""]
    write(APX / "C_cypher_examples.md", "\n".join(L))


# ---------------------------------------------------------------- s331
def neo4j_counts():
    from dotenv import load_dotenv
    from neo4j import GraphDatabase, READ_ACCESS
    load_dotenv(SRC / ".env")
    drv = GraphDatabase.driver(os.getenv("NEO4J_URI"), auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))
    out = {}
    with drv.session(default_access_mode=READ_ACCESS) as s:
        out["version"] = s.run("CALL dbms.components() YIELD name, versions, edition RETURN name, versions[0] AS v, edition").data()
        for ws in ["chamchuri_01_v1", "chamchuri_01"]:
            labels = s.run("MATCH (n) WHERE n.workspace_id = $w UNWIND labels(n) AS l RETURN l AS label, count(*) AS n "
                           "ORDER BY n DESC", w=ws).data()
            nodes = s.run("MATCH (n) WHERE n.workspace_id = $w RETURN count(n) AS n", w=ws).single()["n"]
            rels = s.run("MATCH (a)-[r]->(b) WHERE a.workspace_id = $w AND b.workspace_id = $w "
                         "RETURN head([l IN labels(a) WHERE l <> 'Asset'] + labels(a)) AS src, type(r) AS rel, "
                         "head([l IN labels(b) WHERE l <> 'Asset'] + labels(b)) AS dst, count(*) AS n ORDER BY n DESC", w=ws).data()
            props = s.run("MATCH (a:Asset) WHERE a.workspace_id = $w UNWIND keys(a) AS k RETURN k, count(*) AS n ORDER BY n DESC",
                          w=ws).data()
            out[ws] = {"nodes": nodes, "labels": labels, "rels": rels, "props": props}
    drv.close()
    return out


def vector_examples(path, n=2):
    from langchain_community.vectorstores import FAISS
    from langchain_core.embeddings import FakeEmbeddings
    vdb = FAISS.load_local(str(SRC / path), FakeEmbeddings(size=8), allow_dangerous_deserialization=True)
    docs = list(vdb.docstore._dict.values())
    want = [d for d in docs if "ExcelDataOnly" in d.page_content][:1] + [d for d in docs if "IfcLightFixture" in d.page_content or "IfcWall" in d.page_content][:1]
    return len(docs), (want or docs)[:n]


def pipeline(db):
    L = ["# 3.3.1 Pipeline ข้อมูล (ย่อ)", "",
         f"สร้างโดย `experiments/phase8_appendix.py` ({date.today().isoformat()}) · รายละเอียดเต็มใน `docs/data_and_graph.md` ของ repo", "",
         "```", "IFC (As-is BIM Model_CEN088_RVT24.ifc) + Excel (database_งานระบบจามจุรี 10.xlsx, 9 sheet)",
         "  │  ifc_to_json.py + bim_ontology.py", "  ▼", "debug_json/unified_data.json ──┬─ json_to_graph_consolidated.py ──> Neo4j (แยกอาคารด้วย workspace_id)",
         "                               └─ json_to_vector.py ─────────────> FAISS (1 element = 1 เอกสาร, gemini-embedding-2)", "```", "",
         "1. **ifc_to_json.py:** อ่าน Excel ทุก sheet แปลงหัวคอลัมน์ไทยเป็นชื่อมาตรฐาน (`bim_ontology.py` เช่น ชั้น → `floor`, ยี่ห้อ → `brand`, Link unit → `linked_unit`)"
         " · วน `IfcProduct` เก็บ name, tag, type, property set และความสัมพันธ์ · จับคู่แถว Excel กับ element (อาคาร 01 จับคู่ได้ 9 element)"
         " · แถวที่ไม่มี element สร้างเป็น `ExcelDataOnly` (`global_id = ExcelOnly_ + sha1(row id)[:12]`, 711 แถว) · แอร์ได้ `hvac_unit_role` (indoor/outdoor) จากรหัส",
         "2. **json_to_graph_consolidated.py:** ลบ node ของ workspace ก่อน แล้วสร้าง Project → Site → Building → BuildingStorey และ MERGE element ด้วย (global_id, workspace_id)"
         " · element ที่รู้ชั้นจาก IFC ต่อด้วย `CONTAINS_ELEMENT` ที่เหลือ (รวม ExcelDataOnly) ต่อกับ Building ด้วย `CONTAINS_UNASSIGNED_ELEMENT`"
         " · property ของชุดข้อมูลแบนเป็น `<pset>_<key>` เช่น `Fused_ExcelData_floor` ค่าเป็น string ทั้งหมด",
         "3. **json_to_vector.py:** เอกสารละ 1 element ข้อความรวม `Name | Tag | IFC Type | Brick Class | Located in | key: value ...` metadata ไม่มี workspace_id (แยกอาคารด้วยการแยก store)",
         "", "**Graph เป็น tree ล้วน** (edge = node − 1) ไม่มี edge ระหว่างอุปกรณ์ การต่อแอร์ indoor/outdoor และชั้นที่ลิฟต์จอดเป็น property คำถาม multi-hop จึงเป็นการ join ด้วยค่า property", ""]
    L += ["## ตัวอย่างเอกสารใน vector store", ""]
    for path, lab in [("Data/Chamchuri/vector_store", "store ของ paper (อ่านอย่างเดียว)"),
                      ("Data/Chamchuri/vector_store_postfix", "store ปัจจุบัน (ใช้ในเฟส 3)")]:
        try:
            n, docs = vector_examples(path)
            L += [f"### `{path}` — {lab}, {n:,} เอกสาร", ""]
            for d in docs:
                L += ["```", d.page_content.strip()[:1200], "```", f"metadata: `{json.dumps(d.metadata, ensure_ascii=False)}`", ""]
        except Exception as e:  # noqa: BLE001
            L += [f"### `{path}`", "", f"อ่านไม่ได้: {type(e).__name__}", ""]
    L += ["## Schema และจำนวนใน Neo4j (อ่านอย่างเดียว)", ""]
    if db is None:
        L += ["(ข้ามส่วนนี้ — รันด้วย --no-db)", ""]
    else:
        for ws, lab in [("chamchuri_01_v1", "snapshot ของ paper"), ("chamchuri_01", "ปัจจุบัน (ingest ใหม่ ต.ค. 2026)")]:
            d = db[ws]
            L += [f"### `{ws}` — {lab}: {d['nodes']:,} node, {sum(r['n'] for r in d['rels']):,} relationship", "",
                  "| Label | จำนวน node |", "|---|---|"] + [f"| {r['label']} | {r['n']:,} |" for r in d["labels"][:25]]
            if len(d["labels"]) > 25:
                L.append(f"| (อีก {len(d['labels']) - 25} label) | {sum(r['n'] for r in d['labels'][25:]):,} |")
            L += ["", "| ต้นทาง | relationship | ปลายทาง | จำนวน |", "|---|---|---|---|"] + \
                 [f"| {r['src']} | {r['rel']} | {r['dst']} | {r['n']:,} |" for r in d["rels"]]
            lab_n = lambda w, l: next((r["n"] for r in db[w]["labels"] if r["label"] == l), 0)
            if ws == "chamchuri_01":
                unas = lambda w: sum(r["n"] for r in db[w]["rels"] if r["rel"] == "CONTAINS_UNASSIGNED_ELEMENT")
                L += ["", f"ข้อสังเกต: element ที่ไม่ผูกชั้น (`CONTAINS_UNASSIGNED_ELEMENT`) ลดจาก {unas('chamchuri_01_v1'):,} "
                      f"(snapshot) เหลือ {unas('chamchuri_01'):,} เพราะ pipeline ที่แก้ (Plan B, ต.ค. 2026) "
                      "กำหนดชั้นให้ element ของ IFC ผ่านความสัมพันธ์ Decomposes/Nests/ConnectsPortToElement/VoidsElements/FillsVoids "
                      f"· ExcelDataOnly {lab_n('chamchuri_01_v1', 'ExcelDataOnly'):,} (snapshot) → {lab_n('chamchuri_01', 'ExcelDataOnly'):,} (ปัจจุบัน)"]
            fused = [p for p in d["props"] if p["k"].startswith("Fused_ExcelData_")]
            L += ["", f"property ของ `:Asset` ทั้งหมด {len(d['props'])} คีย์ ในนั้น `Fused_ExcelData_*` {len(fused)} คีย์ · คีย์ที่พบบ่อยสุด: "
                  + ", ".join(f"`{p['k']}` ({p['n']:,})" for p in d["props"][:12]), ""]
    write(APX / "s331_pipeline.md", "\n".join(L))


# ---------------------------------------------------------------- s37
def environment(db):
    pk = ["langchain", "langchain-core", "langchain-community", "langchain-google-genai", "langchain-neo4j", "langgraph",
          "faiss-cpu", "ifcopenshell", "google-genai", "google-generativeai", "pandas", "numpy", "neo4j", "openpyxl",
          "matplotlib", "python-dotenv"]
    vers = []
    for p in pk:
        try:
            vers.append((p, metadata.version(p)))
        except metadata.PackageNotFoundError:
            vers.append((p, "(ไม่ได้ติดตั้ง)"))
    ps = lambda c: subprocess.run(["powershell", "-NoProfile", "-Command", c], capture_output=True, text=True).stdout.strip()
    cpu = ps("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name")
    cores = ps("$p=Get-CimInstance Win32_Processor; \"$(($p|Measure-Object NumberOfCores -Sum).Sum) cores / $(($p|Measure-Object NumberOfLogicalProcessors -Sum).Sum) threads\"")
    ram = ps("[math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory/1GB,1)")
    osn = ps("$o=Get-CimInstance Win32_OperatingSystem; \"$($o.Caption) $($o.Version)\"")
    L = ["# 3.7 สภาพแวดล้อมการทดลอง", "", f"สร้างโดย `experiments/phase8_appendix.py` ({date.today().isoformat()}) อ่านจากเครื่องที่รันเฟส 3–4", "",
         "## เครื่อง", "", "| รายการ | ค่า |", "|---|---|", f"| CPU | {cpu} ({cores}) |", f"| RAM | {ram} GB |", f"| OS | {osn} |", "",
         "## ซอฟต์แวร์", "", "| รายการ | เวอร์ชัน |", "|---|---|", f"| Python | {platform.python_version()} ({platform.python_implementation()}) |"]
    if db:
        for c in db["version"]:
            L.append(f"| {c['name']} | {c['v']}" + (f" ({c['edition']})" if c['edition'] else "") + " |")
    L += [f"| {p} | {v} |" for p, v in vers]
    L += ["", "## โมเดล", "", "| ใช้ทำ | โมเดล | ค่า |", "|---|---|---|",
          "| สร้าง Cypher / ตอบ / LLM router | gemini-2.5-flash | temperature 0 · Graph/Hybrid ใช้ explicit context cache TTL 1,800 วินาที |",
          "| ตรวจคำตอบ (LLM grader) | gemini-2.5-flash (`eval_common.GRADER_MODEL`) | temperature 0 |",
          "| ฝังเอกสาร / คำถาม | gemini-embedding-2 | – |", "",
          "หมายเหตุ: หน้าราคาของ Google (ดู 16 พ.ย. 2026) ระบุว่าตั้งแต่ 1 ธ.ค. 2026 request ไป gemini-2.5-flash จะถูกส่งไป Gemini 3.5 Flash-Lite", "",
          "ผลของ paper (ก.ค.–ส.ค. 2026) รันบนเครื่องเดียวกันแต่ไม่ได้บันทึกเวอร์ชันแพ็กเกจไว้ เวอร์ชันข้างบนคือ ณ วันที่สร้างไฟล์", ""]
    write(APX / "s37_environment.md", "\n".join(L))


def main():
    APX.mkdir(parents=True, exist_ok=True)
    question_set()
    prompts()
    cypher_examples()
    db = None
    if "--no-db" not in sys.argv:
        db = neo4j_counts()
    pipeline(db)
    environment(db)


if __name__ == "__main__":
    main()
