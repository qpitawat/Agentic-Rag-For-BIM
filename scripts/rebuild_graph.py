import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bim_rag.config import ROOT as BASE  # noqa: E402
from bim_rag.ingest import ifc_to_json  # noqa: E402
from bim_rag.ingest import graph_consolidated  # noqa: E402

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
    driver = graph_consolidated._get_neo4j_driver()
    before, _, _ = counts(driver)
    elements = ifc_to_json.run(str(IFC), [str(XLSX)], str(JSON_OUT))
    graph_consolidated.run(str(JSON_OUT), WS, str(IFC))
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
