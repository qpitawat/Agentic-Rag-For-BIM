import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from bim_rag.config import ROOT

load_dotenv()

from bim_rag.ingest import ifc_to_json
from bim_rag.ingest import vector_store
from bim_rag.ingest import graph_consolidated
from bim_rag.ingest import graph_decomposed

# old names, kept for code that imports them from here
from bim_rag.ingest.ifc_to_json import load_excel_specs, parse_and_fuse_ifc
from bim_rag.ingest.vector_store import build_vector_store
from bim_rag.ingest.graph_consolidated import build_graph_consolidated
from bim_rag.ingest.graph_decomposed import build_graph_decomposed

# re-exports, not unused imports
__all__ = [
    "run_pipeline",
    "load_excel_specs",
    "parse_and_fuse_ifc",
    "build_vector_store",
    "build_graph_consolidated",
    "build_graph_decomposed",
]


# pipeline

def run_pipeline(
    files: list,
    workspace_id: str,
    workspace_dir: str,
    graph_method: str = "decomposed",
) -> dict:
    t0 = time.monotonic()

    # split input files by type
    ifc_files = [f for f in files if f.lower().endswith(".ifc")]
    excel_files = [f for f in files if f.lower().endswith((".xlsx", ".xls"))]

    print("=== Pipeline เริ่ม — workspace=%s ===" % (workspace_id,))

    if not ifc_files:
        print("ไม่พบไฟล์ IFC — หยุด pipeline")
        return {"elements": 0, "fused": 0, "vector_path": None}

    # output paths
    json_path = str(Path(workspace_dir) / "debug_json" / "unified_data.json")
    vector_path = str(Path(workspace_dir) / "vector_store")

    # IFC + Excel -> JSON
    all_elements = []
    for ifc_path in ifc_files:
        elements = ifc_to_json.run(ifc_path, excel_files, json_path)
        all_elements.extend(elements)

    # JSON -> vector store
    vector_store.run(json_path, vector_path)

    # JSON -> Neo4j graph
    if graph_method == "consolidated":
        graph_consolidated.run(json_path, workspace_id, ifc_files[0])
    else:
        graph_decomposed.run(json_path, workspace_id)

    fused_count = sum(1 for e in all_elements if e["metadata"]["excel_fused"])
    print("=== Pipeline เสร็จ — %.1fs ===" % (time.monotonic() - t0,))

    return {
        "elements": len(all_elements),
        "fused": fused_count,
        "vector_path": vector_path,
    }


if __name__ == "__main__":
    base_dir = str(ROOT)
    workspace_folder = os.path.join(base_dir, "Data", "Chamchuri")

    my_files = [
        os.path.join(workspace_folder, "As-is BIM Model_CEN088_RVT24.ifc"),
        os.path.join(workspace_folder, "database_งานระบบจามจุรี 10.xlsx"),
    ]

    print("กำลังเริ่ม Pipeline...")
    try:
        result = run_pipeline(
            files=my_files,
            workspace_id="chamchuri_01",
            workspace_dir=workspace_folder,
            graph_method="decomposed",  # set to "consolidated" to debug the other method
        )
        print("\nเสร็จเรียบร้อย! ผลลัพธ์:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as e:
        print("Pipeline error: %s" % (e,))
