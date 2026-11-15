"""
สร้าง graph ของอาคารจริง (chamchuri_01) ใหม่ด้วย pipeline ที่แก้แล้ว — graph เท่านั้น ไม่แตะ vector store

ขั้นตอน: IFC + Excel → JSON (ifc_to_json) → Neo4j (json_to_graph_consolidated)
บันทึกผลที่ Data/Chamchuri/rebuild_report.json (จำนวน node ต่อ type, ความสัมพันธ์, workspace อื่นก่อน/หลัง)

  python rebuild_real_graph.py
"""

import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import ifc_to_json
import json_to_graph_consolidated

BASE = Path(__file__).resolve().parent
WS = "chamchuri_01"
IFC = BASE / "Data" / "Chamchuri" / "As-is BIM Model_CEN088_RVT24.ifc"
XLSX = BASE / "Data" / "Chamchuri" / "database_งานระบบจามจุรี 10.xlsx"
JSON_OUT = BASE / "Data" / "Chamchuri" / "debug_json" / "unified_data.json"
REPORT = BASE / "Data" / "Chamchuri" / "rebuild_report.json"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def counts(driver):
    with driver.session() as s:
        per_ws = {r["w"]: r["c"] for r in s.run(
            "MATCH (n) WHERE n.workspace_id IS NOT NULL RETURN n.workspace_id AS w, count(*) AS c")}
        types = {r["t"]: r["c"] for r in s.run("MATCH (n {workspace_id:$w}) RETURN n.ifc_type AS t, count(*) AS c", w=WS)}
        rels = {r["t"]: r["c"] for r in s.run("MATCH ({workspace_id:$w})-[r]->() RETURN type(r) AS t, count(*) AS c", w=WS)}
    return per_ws, types, rels


def main():
    t0 = time.monotonic()
    driver = json_to_graph_consolidated._get_neo4j_driver()
    before, _, _ = counts(driver)
    elements = ifc_to_json.run(str(IFC), [str(XLSX)], str(JSON_OUT))
    json_to_graph_consolidated.run(str(JSON_OUT), WS, str(IFC))
    after, types, rels = counts(driver)
    driver.close()
    report = {
        "workspace_id": WS, "created_at": datetime.now().isoformat(timespec="seconds"),
        "note": "graph only — vector store (Data/Chamchuri/vector_store) not rebuilt",
        "source_ifc_sha256": sha(IFC), "source_excel_sha256": sha(XLSX), "json_sha256": sha(JSON_OUT),
        "elements_in_json": len(elements),
        "excel_only_elements": sum(e["metadata"]["ifc_type"] == "ExcelDataOnly" for e in elements),
        "ifc_elements_fused_with_excel": sum(e["metadata"]["excel_fused"] and e["metadata"]["ifc_type"] != "ExcelDataOnly" for e in elements),
        "node_types": types, "relationships": rels,
        "other_workspaces_before": {k: v for k, v in before.items() if k != WS},
        "other_workspaces_after": {k: v for k, v in after.items() if k != WS},
        "elapsed_s": round(time.monotonic() - t0, 1),
    }
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "node_types"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
