"""
เพิ่ม NODE KEY (:Asset) (global_id, workspace_id) — อนุมัติโดยเจ้าของงาน 24 พ.ย. 2026 (ห้ามแก้ข้อมูลอื่นใน DB)

  python experiments/p6_node_key.py            สร้าง constraint (ถ้ายังไม่มี) + นับก่อน/หลัง
  python experiments/p6_node_key.py --check    อ่านอย่างเดียว: นับ + แสดง constraint/index

ผล: Results/report2/p6/node_key_log.json (นับ node/relationship ต่อ workspace ก่อน-หลัง, constraint/index ก่อน-หลัง,
คำสั่งที่รัน, คำสั่ง DROP สำหรับย้อนกลับ, ข้อผิดพลาดถ้ามี)
คำสั่ง CREATE CONSTRAINT เป็น schema operation ที่ทำทั้งหมดหรือไม่ทำเลย: ถ้าล้ม DB ไม่เปลี่ยน
"""

import json
import os
import sys
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from neo4j import READ_ACCESS, WRITE_ACCESS, GraphDatabase

SRC = Path(__file__).resolve().parent.parent
LOG = SRC / "Results/report2/p6/node_key_log.json"
NAME = "asset_gid_ws_key"
CREATE = f"CREATE CONSTRAINT {NAME} IF NOT EXISTS FOR (a:Asset) REQUIRE (a.global_id, a.workspace_id) IS NODE KEY"
DROP = f"DROP CONSTRAINT {NAME} IF EXISTS"


def snapshot(s):
    return {
        "nodes": {r["ws"]: r["n"] for r in s.run("MATCH (n) RETURN n.workspace_id AS ws, count(*) AS n")},
        "asset_nodes": {r["ws"]: r["n"] for r in s.run("MATCH (n:Asset) RETURN n.workspace_id AS ws, count(*) AS n")},
        "rels": {r["ws"]: r["n"] for r in s.run("MATCH (a)-[r]->() RETURN a.workspace_id AS ws, count(r) AS n")},
        "constraints": [r.data() for r in s.run("SHOW CONSTRAINTS YIELD name, type, labelsOrTypes, properties, ownedIndex "
                                                "RETURN name, type, labelsOrTypes, properties, ownedIndex")],
        "indexes": [r.data() for r in s.run("SHOW INDEXES YIELD name, type, labelsOrTypes, properties, owningConstraint, state "
                                            "RETURN name, type, labelsOrTypes, properties, owningConstraint, state")],
    }


def main():
    load_dotenv(SRC / ".env")
    d = GraphDatabase.driver(os.getenv("NEO4J_URI"), auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))
    rec = {"at": datetime.now().isoformat(timespec="seconds"), "create": CREATE, "drop_to_revert": DROP}
    with d.session(default_access_mode=READ_ACCESS) as s:
        rec["before"] = snapshot(s)
    if "--check" in sys.argv:
        print(json.dumps(rec["before"], ensure_ascii=False, indent=1))
        return
    try:
        with d.session(default_access_mode=WRITE_ACCESS) as s:
            s.run(CREATE).consume()
        rec["error"] = None
    except Exception as e:  # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
    with d.session(default_access_mode=READ_ACCESS) as s:
        rec["after"] = snapshot(s)
    d.close()
    b, a = rec["before"], rec["after"]
    rec["counts_unchanged"] = b["nodes"] == a["nodes"] and b["asset_nodes"] == a["asset_nodes"] and b["rels"] == a["rels"]
    rec["constraint_present"] = any(c["name"] == NAME for c in a["constraints"])
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("error", "counts_unchanged", "constraint_present")}, ensure_ascii=False))
    print("nodes before", b["nodes"]); print("nodes after ", a["nodes"])
    print("constraints after", a["constraints"]); print("indexes after", [(i["name"], i["type"], i["owningConstraint"]) for i in a["indexes"]])


if __name__ == "__main__":
    main()
