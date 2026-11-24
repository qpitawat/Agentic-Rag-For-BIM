"""
เพิ่ม NODE KEY (:Asset) (global_id, workspace_id) — อนุมัติโดยเจ้าของงาน 24 พ.ย. 2026 (ห้ามแก้ข้อมูลอื่นใน DB)

  python experiments/p6_node_key.py --drop-old-index   DROP INDEX asset_gid_ws แล้วสร้าง constraint + นับก่อน/หลัง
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
OLD_INDEX = "asset_gid_ws"
DROP_OLD_INDEX = f"DROP INDEX {OLD_INDEX}"
# ย้อนกลับทั้งหมด = DROP constraint แล้วสร้าง index เดิมคืน
REVERT = [DROP, f"CREATE INDEX {OLD_INDEX} IF NOT EXISTS FOR (a:Asset) ON (a.global_id, a.workspace_id)"]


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
    rec = {"at": datetime.now().isoformat(timespec="seconds"), "create": CREATE, "drop_to_revert": DROP, "revert_all": REVERT,
           "approval": "เจ้าของงานอนุมัติ 24 พ.ย. 2026: DROP INDEX asset_gid_ws แล้ว CREATE CONSTRAINT … IS NODE KEY"}
    with d.session(default_access_mode=READ_ACCESS) as s:
        rec["before"] = snapshot(s)
    if "--check" in sys.argv:
        print(json.dumps(rec["before"], ensure_ascii=False, indent=1))
        return
    # 24 พ.ย.: รอบแรกล้มเพราะ index asset_gid_ws อยู่บน property ชุดเดียวกัน (IndexAlreadyExists) — เจ้าของงานอนุมัติให้ DROP index ก่อน
    # constraint สร้าง index ของตัวเองบน (global_id, workspace_id) จึงแทน asset_gid_ws ได้
    rec["steps"] = []
    has_old = any(i["name"] == OLD_INDEX for i in rec["before"]["indexes"])
    steps = ([DROP_OLD_INDEX] if has_old and "--drop-old-index" in sys.argv else []) + [CREATE]
    rec["error"] = None
    with d.session(default_access_mode=WRITE_ACCESS) as s:
        for cmd in steps:
            try:
                s.run(cmd).consume()
                rec["steps"].append({"cmd": cmd, "ok": True})
            except Exception as e:  # noqa: BLE001
                rec["steps"].append({"cmd": cmd, "ok": False, "error": f"{type(e).__name__}: {e}"})
                rec["error"] = f"{type(e).__name__}: {e}"
                break
    with d.session(default_access_mode=READ_ACCESS) as s:
        rec["after"] = snapshot(s)
    d.close()
    b, a = rec["before"], rec["after"]
    rec["counts_unchanged"] = b["nodes"] == a["nodes"] and b["asset_nodes"] == a["asset_nodes"] and b["rels"] == a["rels"]
    rec["constraint_present"] = any(c["name"] == NAME for c in a["constraints"])
    rec["v1_still_48240"] = a["nodes"].get("chamchuri_01_v1") == 48240
    LOG.parent.mkdir(parents=True, exist_ok=True)
    if LOG.exists():  # เก็บผลรอบก่อน (รอบที่ล้ม) ไว้ในไฟล์เดียวกัน
        prev = json.loads(LOG.read_text(encoding="utf-8"))
        rec["previous_attempts"] = prev.pop("previous_attempts", []) + [prev]
    LOG.write_text(json.dumps(rec, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: rec[k] for k in ("error", "counts_unchanged", "constraint_present", "v1_still_48240", "steps")}, ensure_ascii=False))
    print("nodes before", b["nodes"]); print("nodes after ", a["nodes"])
    print("constraints after", a["constraints"]); print("indexes after", [(i["name"], i["type"], i["owningConstraint"]) for i in a["indexes"]])


if __name__ == "__main__":
    main()
