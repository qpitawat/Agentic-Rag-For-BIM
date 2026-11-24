"""
ตรวจฐานข้อมูลก่อนทดสอบหลายอาคาร — อ่านอย่างเดียว ไม่เรียก LLM ไม่แก้ Neo4j ไม่แก้ vector store

  python experiments/p6_db_audit.py
ผล: Results/report2/p6/db_audit.json (ตัวเลขดิบทั้งหมด) · ตัวเลขใน Results/report2/p6_db_audit.md มาจากไฟล์นี้

Neo4j: session แบบ READ_ACCESS เท่านั้น (เขียนไม่ได้แม้ query ผิด)
vector store: อ่าน index.pkl (docstore) ด้วย pickle และ index.faiss ด้วย faiss.read_index — ไม่ save กลับ
ไม่แสดงค่าใน .env (ใช้แค่ในการต่อ DB)
"""

import json
import os
import pickle
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
OUT = SRC / "Results/report2/p6"

JSON_OF = {  # workspace → JSON ที่ ingest จริง
    "chamchuri_01": "Data/Chamchuri/debug_json/unified_data.json",
    "chamchuri_01_v1": "Data/Chamchuri/archive/pre-planB_2026-10-01/debug_json/unified_data.json",
    "chamchuri_02": "Data/SyntheticCampus/chamchuri_02/debug_json/unified_data.json",
    "chamchuri_03": "Data/SyntheticCampus/chamchuri_03/debug_json/unified_data.json",
}
EXCEL_OF = {
    "chamchuri_01": "Data/Chamchuri/database_งานระบบจามจุรี 10.xlsx",
    "chamchuri_02": "Data/SyntheticCampus/chamchuri_02/database_chamchuri_02.xlsx",
    "chamchuri_03": "Data/SyntheticCampus/chamchuri_03/database_chamchuri_03.xlsx",
}
STORES = {  # path → workspace ที่ store นี้แทน (ตาม campus.BUILDINGS / inventory.md)
    "Data/Chamchuri/vector_store": "chamchuri_01 (paper, 19 ส.ค.)",
    "Data/Chamchuri/archive/pre-planB_2026-10-01/vector_store": "สำเนา paper store (archive)",
    "Data/Chamchuri/vector_store_postfix": "chamchuri_01 (model_multi)",
    "Data/SyntheticCampus/chamchuri_02/vector_store": "chamchuri_02",
    "Data/SyntheticCampus/chamchuri_03/vector_store": "chamchuri_03",
    "Data/Chulatest/vector_store": "Chulatest (ไม่อยู่ใน campus.BUILDINGS)",
    "Data/DuplexTest/vector_store": "DuplexTest (ไม่อยู่ใน campus.BUILDINGS)",
}


def q(s, cypher, **kw):
    return [r.data() for r in s.run(cypher, **kw)]


def neo4j_part():
    from dotenv import load_dotenv
    from neo4j import READ_ACCESS, GraphDatabase
    load_dotenv(SRC / ".env")
    d = GraphDatabase.driver(os.getenv("NEO4J_URI"), auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))
    R = {}
    with d.session(default_access_mode=READ_ACCESS) as s:
        R["server"] = q(s, "CALL dbms.components() YIELD name, versions, edition RETURN name, versions, edition")
        R["databases"] = q(s, "SHOW DATABASES YIELD name, currentStatus, default RETURN name, currentStatus, default")
        R["nodes_per_ws"] = q(s, "MATCH (n) RETURN n.workspace_id AS ws, count(*) AS n ORDER BY ws")
        R["labels_per_ws"] = q(s, "MATCH (n) UNWIND labels(n) AS l RETURN n.workspace_id AS ws, l AS label, count(*) AS n")
        R["rels"] = q(s, "MATCH (a)-[r]->(b) RETURN a.workspace_id AS ws_a, b.workspace_id AS ws_b, type(r) AS type, count(*) AS n")
        R["null_ws_nodes"] = q(s, "MATCH (n) WHERE n.workspace_id IS NULL RETURN labels(n) AS labels, count(*) AS n")
        R["cross_ws_rels"] = q(s, "MATCH (a)-[r]->(b) WHERE a.workspace_id IS NULL OR b.workspace_id IS NULL "
                                  "OR a.workspace_id <> b.workspace_id RETURN a.workspace_id AS ws_a, b.workspace_id AS ws_b, "
                                  "type(r) AS type, count(*) AS n")
        R["constraints"] = q(s, "SHOW CONSTRAINTS YIELD name, type, entityType, labelsOrTypes, properties "
                                "RETURN name, type, entityType, labelsOrTypes, properties")
        R["indexes"] = q(s, "SHOW INDEXES YIELD name, type, entityType, labelsOrTypes, properties, owningConstraint "
                            "RETURN name, type, entityType, labelsOrTypes, properties, owningConstraint")
        R["dup_gid_in_ws"] = q(s, "MATCH (n) WHERE n.global_id IS NOT NULL WITH n.workspace_id AS ws, n.global_id AS g, count(*) AS c "
                                  "WHERE c > 1 RETURN ws, count(*) AS dup_ids, sum(c) AS nodes")
        R["no_gid"] = q(s, "MATCH (n) WHERE n.global_id IS NULL RETURN n.workspace_id AS ws, count(*) AS n")
        R["gid_shared_across_ws"] = q(s, "MATCH (n) WHERE n.global_id IS NOT NULL WITH n.global_id AS g, collect(DISTINCT n.workspace_id) AS ws "
                                         "WHERE size(ws) > 1 RETURN ws, count(*) AS n_ids")
        R["acid_shared_across_ws"] = q(s, "MATCH (n:Asset) WHERE n.Fused_ExcelData_ac_id IS NOT NULL "
                                          "WITH n.Fused_ExcelData_ac_id AS id, collect(DISTINCT n.workspace_id) AS ws "
                                          "RETURN ws, count(*) AS n_ids")
        R["stub_nodes"] = q(s, "MATCH (n:Asset) WHERE n.ifc_type IS NULL RETURN n.workspace_id AS ws, count(*) AS n")
        R["ifc_type_per_ws"] = q(s, "MATCH (n:Asset) RETURN n.workspace_id AS ws, n.ifc_type AS t, count(*) AS n")
        R["buildings"] = q(s, "MATCH (b:Building) RETURN b.workspace_id AS ws, b.name AS name, count(*) AS n")
        R["storeys"] = q(s, "MATCH (:Building)-[:HAS_STOREY]->(f) RETURN f.workspace_id AS ws, count(f) AS n, collect(f.name) AS names")
        R["ac_per_floor"] = q(s, "MATCH (a:Asset) WHERE a.Fused_ExcelData_ac_id IS NOT NULL RETURN a.workspace_id AS ws, "
                                 "trim(a.Fused_ExcelData_floor) AS floor, count(DISTINCT a.Fused_ExcelData_ac_id) AS n")
        R["ac_nodes"] = q(s, "MATCH (a:Asset) WHERE a.Fused_ExcelData_ac_id IS NOT NULL RETURN a.workspace_id AS ws, count(a) AS nodes, "
                             "count(DISTINCT a.Fused_ExcelData_ac_id) AS ids")
    d.close()
    return R


def json_part():
    out = {}
    for ws, p in JSON_OF.items():
        f = SRC / p
        if not f.exists():
            out[ws] = None
            continue
        el = json.loads(f.read_text(encoding="utf-8"))
        out[ws] = {"path": p, "elements": len(el), "distinct_gid": len({e.get("global_id") for e in el}),
                   "ifc_type": dict(Counter(e["metadata"].get("ifc_type", "Unknown") for e in el)),
                   "docs_expected": sum(bool(e.get("metadata", {}).get("name") or e.get("properties")) for e in el),
                   "rel_targets": len({r["target_id"] for e in el for r in e.get("relationships", []) if r["edge_type"] != "CONTAINED_IN"}),
                   "rel_targets_missing": len({r["target_id"] for e in el for r in e.get("relationships", []) if r["edge_type"] != "CONTAINED_IN"}
                                              - {e.get("global_id") for e in el})}
    return out


def excel_part():
    out = {}
    for ws, p in EXCEL_OF.items():
        xl = pd.read_excel(SRC / p, sheet_name=["AC_Split", "AC_VRV"], dtype=str)
        ac = pd.concat(xl.values()).dropna(subset=["รหัสแอร์"])
        out[ws] = {"ac_units": int(ac["รหัสแอร์"].nunique()), "ac_rows": len(ac),
                   "per_floor": {str(k): int(v) for k, v in ac.groupby(ac["ชั้น"].str.strip())["รหัสแอร์"].nunique().items()}}
    return out


def vector_part():
    import faiss
    out, gids = {}, {}
    for p, label in STORES.items():
        d = SRC / p
        if not (d / "index.faiss").exists():
            out[p] = None
            continue
        idx = faiss.read_index(str(d / "index.faiss"))
        with open(d / "index.pkl", "rb") as f:
            docstore, id_map = pickle.load(f)
        docs = list(docstore._dict.values())
        keys = Counter(k for doc in docs for k in doc.metadata)
        ws_keys = [k for k in keys if any(s in k.lower() for s in ("workspace", "building", "ws"))]
        content_ws = sum(("[Building:" in doc.page_content) or ("workspace" in doc.page_content.lower()) for doc in docs)
        gids[p] = {doc.metadata.get("global_id") for doc in docs}
        out[p] = {"label": label, "ntotal": int(idx.ntotal), "dim": int(idx.d), "docstore": len(docs), "id_map": len(id_map),
                  "metadata_keys": dict(keys), "workspace_like_keys": ws_keys, "docs_with_building_in_text": content_ws,
                  "size_mb": round((d / "index.faiss").stat().st_size / 2**20, 1),
                  "ac_docs": sum(doc.metadata.get("tag", "").startswith(("FCU-", "ACU-", "AHU-")) for doc in docs)}
    a, b, c = "Data/Chamchuri/vector_store_postfix", "Data/SyntheticCampus/chamchuri_02/vector_store", "Data/SyntheticCampus/chamchuri_03/vector_store"
    out["_gid_overlap"] = {"01post_02": len(gids[a] & gids[b]), "01post_03": len(gids[a] & gids[c]), "02_03": len(gids[b] & gids[c]),
                           "01post": len(gids[a]), "02": len(gids[b]), "03": len(gids[c])}
    return out


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    R = {"neo4j": neo4j_part(), "json": json_part(), "excel": excel_part(), "vector": vector_part()}
    (OUT / "db_audit.json").write_text(json.dumps(R, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    n = R["neo4j"]
    print("nodes", n["nodes_per_ws"]); print("null ws", n["null_ws_nodes"]); print("cross", n["cross_ws_rels"])
    print("constraints", n["constraints"]); print("dup", n["dup_gid_in_ws"]); print("stubs", n["stub_nodes"])
    print("gid shared", n["gid_shared_across_ws"]); print("acid shared", n["acid_shared_across_ws"])
    print("buildings", n["buildings"]); print("ac_nodes", n["ac_nodes"])
    print({k: (v if k.startswith("_") else {kk: vv for kk, vv in v.items() if kk != "metadata_keys"} if v else None) for k, v in R["vector"].items()})


if __name__ == "__main__":
    main()
