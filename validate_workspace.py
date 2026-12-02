"""
ตรวจอาคารหลัง ingest (graph + vector store รวม) — อ่านอย่างเดียว ไม่เรียก LLM ไม่แก้ Neo4j ไม่แก้ vector store

  python validate_workspace.py --workspace chamchuri_02                       อาคารที่ลงทะเบียนใน qgen.common.BUILDINGS แล้ว
  python validate_workspace.py --workspace civil_01 --json <unified_data.json> --excel <xlsx> --building-name "<ชื่อ>"
  python validate_workspace.py --all                                          ทุก workspace ใน Neo4j (ข้าม snapshot ที่ไม่มีไฟล์ต้นทาง)
  ตัวเลือก: --campus Data/Campus/vector_store · --baseline <json ของ --save-baseline รอบก่อน> · --save-baseline <path>

ผล: Results/report2/p6/validate_<workspace>_<YYYYMMDD-HHMM>.json + ตารางในหน้าจอ · exit 1 ถ้ามีข้อใดไม่ผ่าน
ข้อตรวจ (ตรงกับ p6_db_audit.md):
  ทั้ง DB   D1 node ไม่มี workspace_id = 0 · D2 relationship ข้าม workspace = 0 · D3 NODE KEY (:Asset)(global_id, workspace_id) มีอยู่
            D4 workspace อื่นมี node เท่า --baseline (ถ้าให้มา)
  graph     G1 มี node · G2 (global_id, workspace_id) ไม่ซ้ำ · G3 node = element ใน JSON + 1 (IfcProject) และชนิด IFC ตรง JSON
            G4 เป็นต้นไม้: relationship = node − 1, มีแค่ 5 ชนิด, Project/Site/Building อย่างละ 1, ทุก node ยกเว้น Project มีพ่อ 1 ตัว
            G5 ชื่อ Building ตรง (ถ้าทราบ) · G6 AC ต่อชั้น (รหัสไม่ซ้ำ) ตรง Excel (ถ้ามีชีต AC_Split/AC_VRV) · G7 node ปลายทางตัวเปล่า = 0
  vector    V1 อยู่ใน campus_manifest · V2 จำนวน chunk = element ที่มี name หรือ properties ใน JSON
            V3 ทุก chunk ในช่วงของอาคารมี workspace_id = อาคารนั้น · V4 ชุด (global_id, tag) ตรง JSON
            V5 ช่วง id ของ manifest ต่อกันไม่ซ้อน และรวม = ntotal
"""

import argparse
import json
import os
import pickle
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "src"))

TREE_RELS = {"HAS_SITE", "HAS_BUILDING", "HAS_STOREY", "CONTAINS_ELEMENT", "CONTAINS_UNASSIGNED_ELEMENT"}
NODE_KEY = ("Asset", ["global_id", "workspace_id"])


def _driver():
    from dotenv import load_dotenv
    from neo4j import GraphDatabase
    load_dotenv(SRC / ".env")
    return GraphDatabase.driver(os.getenv("NEO4J_URI"), auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))


def _q(s, cy, **kw):
    return [r.data() for r in s.run(cy, **kw)]


def db_checks(s, baseline):
    out = []
    n = _q(s, "MATCH (n) WHERE n.workspace_id IS NULL RETURN count(n) AS c")[0]["c"]
    out.append(("D1", "node ไม่มี workspace_id = 0", n == 0, n))
    n = _q(s, "MATCH (a)-[r]->(b) WHERE a.workspace_id IS NULL OR b.workspace_id IS NULL OR a.workspace_id <> b.workspace_id "
              "RETURN count(r) AS c")[0]["c"]
    out.append(("D2", "relationship ข้าม workspace = 0", n == 0, n))
    cons = _q(s, "SHOW CONSTRAINTS YIELD name, type, labelsOrTypes, properties RETURN name, type, labelsOrTypes, properties")
    ok = any(c["type"] == "NODE_KEY" and c["labelsOrTypes"] == [NODE_KEY[0]] and c["properties"] == NODE_KEY[1] for c in cons)
    out.append(("D3", "NODE KEY (:Asset)(global_id, workspace_id) มีอยู่", ok, [c["name"] for c in cons]))
    counts = {r["ws"]: r["c"] for r in _q(s, "MATCH (n) RETURN n.workspace_id AS ws, count(n) AS c")}
    if baseline:
        diff = {w: (baseline.get(w), counts.get(w)) for w in set(baseline) | set(counts)
                if w not in baseline.get("_skip", []) and baseline.get(w) != counts.get(w) and not w.startswith("_")}
        out.append(("D4", "workspace อื่นมี node เท่า baseline", not diff, diff or "ตรงทุก workspace"))
    return out, counts


def graph_checks(s, ws, js, excel, name):
    out = []
    nodes = _q(s, "MATCH (n {workspace_id: $w}) RETURN count(n) AS c", w=ws)[0]["c"]
    out.append(("G1", "มี node", nodes > 0, nodes))
    dup = _q(s, "MATCH (n {workspace_id: $w}) WITH n.global_id AS g, count(*) AS c WHERE g IS NULL OR c > 1 RETURN count(*) AS c", w=ws)[0]["c"]
    out.append(("G2", "(global_id, workspace_id) ไม่ซ้ำ และไม่มี node ไม่มี global_id", dup == 0, dup))
    if js is not None:
        jt = Counter(e["metadata"].get("ifc_type", "Unknown") for e in js)
        gt = {r["t"]: r["c"] for r in _q(s, "MATCH (n:Asset {workspace_id: $w}) RETURN n.ifc_type AS t, count(*) AS c", w=ws)}
        diff = {t: (jt.get(t, 0), gt.get(t, 0)) for t in set(jt) | set(gt) if jt.get(t, 0) != gt.get(t, 0)}
        ok = nodes == len(js) + 1 and diff == {"IfcProject": (0, 1)}
        out.append(("G3", "node = element ใน JSON + 1 (IfcProject) และชนิด IFC ตรง", ok,
                    {"nodes": nodes, "json": len(js), "type_diff(json, graph)": diff}))
    rels = {r["t"]: r["c"] for r in _q(s, "MATCH (a {workspace_id: $w})-[r]->() RETURN type(r) AS t, count(*) AS c", w=ws)}
    roots = {r["l"]: r["c"] for r in _q(s, "MATCH (n {workspace_id: $w}) UNWIND [l IN labels(n) WHERE l IN ['Project','Site','Building']] AS l "
                                          "RETURN l, count(*) AS c", w=ws)}
    indeg = _q(s, "MATCH (n {workspace_id: $w}) WHERE NOT n:Project OPTIONAL MATCH (p)-[r]->(n) WITH n, count(r) AS d "
                  "WHERE d <> 1 RETURN count(n) AS c", w=ws)[0]["c"]
    ok = sum(rels.values()) == nodes - 1 and set(rels) <= TREE_RELS and roots == {"Project": 1, "Site": 1, "Building": 1} and indeg == 0
    out.append(("G4", "เป็นต้นไม้ (rel = node−1, 5 ชนิด, Project/Site/Building อย่างละ 1, ทุก node มีพ่อ 1 ตัว)", ok,
                {"rels": rels, "roots": roots, "nodes_without_exactly_one_parent": indeg}))
    bname = _q(s, "MATCH (b:Building {workspace_id: $w}) RETURN collect(b.name) AS n", w=ws)[0]["n"]
    out.append(("G5", "ชื่อ Building", (bname == [name]) if name else None, {"graph": bname, "expected": name or "(ไม่ทราบ — ไม่ตรวจ)"}))
    if excel:
        import pandas as pd
        xl = pd.read_excel(excel, sheet_name=None, dtype=str)
        if {"AC_Split", "AC_VRV"} <= set(xl):
            ac = pd.concat([xl["AC_Split"], xl["AC_VRV"]]).dropna(subset=["รหัสแอร์"])
            exp = {str(k): int(v) for k, v in ac.groupby(ac["ชั้น"].str.strip())["รหัสแอร์"].nunique().items()}
            got = {r["f"]: r["c"] for r in _q(s, "MATCH (a:Asset {workspace_id: $w}) WHERE a.Fused_ExcelData_ac_id IS NOT NULL "
                                                 "RETURN trim(a.Fused_ExcelData_floor) AS f, count(DISTINCT a.Fused_ExcelData_ac_id) AS c", w=ws)}
            diff = {f: (exp.get(f), got.get(f)) for f in set(exp) | set(got) if exp.get(f) != got.get(f)}
            out.append(("G6", "AC ต่อชั้นตรง Excel", not diff, diff or f"ตรง {sum(exp.values())} เครื่อง {len(exp)} ชั้น"))
        else:
            out.append(("G6", "AC ต่อชั้นตรง Excel", None, "Excel ไม่มีชีต AC_Split/AC_VRV — ไม่ตรวจ"))
    stub = _q(s, "MATCH (n:Asset {workspace_id: $w}) WHERE n.ifc_type IS NULL RETURN count(n) AS c", w=ws)[0]["c"]
    out.append(("G7", "node ปลายทางตัวเปล่า (ไม่มี ifc_type) = 0", stub == 0, stub))
    return out, nodes


def vector_checks(campus, ws, js):
    import vector_campus as vc
    out = []
    man = vc.load_manifest(campus)
    info = man["workspaces"].get(ws)
    out.append(("V1", "อยู่ใน campus_manifest", info is not None, info and {k: info[k] for k in ("start", "count", "source")}))
    if info is None:
        return out
    with open(Path(campus) / "index.pkl", "rb") as f:
        docstore, id_map = pickle.load(f)
    docs = [docstore.search(id_map[i]) for i in range(info["start"], info["start"] + info["count"])]
    if js is not None:
        exp = sum(bool(e.get("metadata", {}).get("name") or e.get("properties")) for e in js)
        out.append(("V2", "จำนวน chunk = element ที่มี name หรือ properties", info["count"] == exp, {"chunks": info["count"], "json": exp}))
    bad = sum(d.metadata.get("workspace_id") != ws for d in docs)
    out.append(("V3", "ทุก chunk ในช่วงมี workspace_id ตรง", bad == 0, f"ผิด {bad}"))
    if js is not None:
        jt = {(e["global_id"], e["metadata"].get("tag", "")) for e in js}
        vt = {(d.metadata.get("global_id"), d.metadata.get("tag", "")) for d in docs}
        out.append(("V4", "ชุด (global_id, tag) ตรง JSON", jt == vt, {"only_json": len(jt - vt), "only_vector": len(vt - jt)}))
    rng = sorted((i["start"], i["count"]) for i in man["workspaces"].values())
    ok = rng[0][0] == 0 and all(rng[j][0] + rng[j][1] == rng[j + 1][0] for j in range(len(rng) - 1)) and sum(c for _, c in rng) == man["ntotal"]
    out.append(("V5", "ช่วง id ของ manifest ต่อกันและรวม = ntotal", ok, {"ntotal": man["ntotal"], "ranges": rng}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json")
    ap.add_argument("--excel")
    ap.add_argument("--building-name")
    ap.add_argument("--campus", default="Data/Campus/vector_store")
    ap.add_argument("--baseline")
    ap.add_argument("--save-baseline")
    a = ap.parse_args()
    from neo4j import READ_ACCESS
    from bim_rag.question_gen.common import BUILDINGS
    d = _driver()
    with d.session(default_access_mode=READ_ACCESS) as s:
        baseline = json.loads(Path(a.baseline).read_text(encoding="utf-8")) if a.baseline else None
        dbc, counts = db_checks(s, baseline)
        wss = sorted(counts) if a.all else a.workspace
        assert wss, "ใส่ --workspace หรือ --all"
        report = {"at": datetime.now().isoformat(timespec="seconds"), "campus": a.campus, "db": dbc, "workspaces": {}}
        for ws in wss:
            reg = BUILDINGS.get(ws, {})
            jp = a.json if len(wss) == 1 and a.json else reg.get("json")
            xp = a.excel if len(wss) == 1 and a.excel else reg.get("excel")
            name = a.building_name if len(wss) == 1 and a.building_name else reg.get("name")
            js = json.loads(Path(jp).read_text(encoding="utf-8")) if jp else None
            gc, _ = graph_checks(s, ws, js, xp, name)
            if a.all and not reg:  # เช่น chamchuri_01_v1 (snapshot ของ paper) — ไม่ได้ลงทะเบียน ไม่อยู่ใน store รวมโดยตั้งใจ
                vc_ = [("V1", "อยู่ใน campus_manifest", None, "ไม่ได้ลงทะเบียนใน qgen.common.BUILDINGS (snapshot) — ไม่ตรวจ vector")]
            elif (SRC / a.campus / "index.faiss").exists():
                vc_ = vector_checks(SRC / a.campus, ws, js)
            else:
                vc_ = [("V1", "อยู่ใน campus_manifest", False, f"ไม่พบ store รวมที่ {a.campus}")]
            report["workspaces"][ws] = {"json": str(jp) if jp else None, "excel": str(xp) if xp else None, "checks": gc + vc_}
    d.close()
    if a.save_baseline:
        Path(a.save_baseline).write_text(json.dumps(counts, ensure_ascii=False, indent=1), encoding="utf-8")
    fail = 0
    for cid, label, ok, detail in report["db"]:
        fail += ok is False
        print(f"{'✓' if ok else ('–' if ok is None else '✗')} [DB] {cid} {label}: {detail}")
    for ws, r in report["workspaces"].items():
        for cid, label, ok, detail in r["checks"]:
            fail += ok is False
            print(f"{'✓' if ok else ('–' if ok is None else '✗')} [{ws}] {cid} {label}: {json.dumps(detail, ensure_ascii=False, default=str)[:220]}")
    report["failed"] = fail
    out = SRC / "Results/report2/p6" / f"validate_{'all' if a.all else '_'.join(wss)}_{datetime.now():%Y%m%d-%H%M}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(f"\nไม่ผ่าน {fail} · ผล {out.relative_to(SRC)}")
    sys.exit(1 if fail else 0)


if __name__ == "__main__":
    main()
