"""
Pipeline หลัก: รวม 3 step เข้าด้วยกัน

  Step 1 → ifc_to_json.py               IFC + Excel  → JSON
  Step 2 → json_to_vector.py            JSON          → FAISS Vector Store
  Step 3 → json_to_graph_consolidated.py
           / json_to_graph_decomposed.py JSON          → Neo4j Graph

วิธีใช้งานตรงๆ ให้ดูที่ไฟล์ย่อยแต่ละไฟล์
ไฟล์นี้เป็นแค่ตัวเรียกทุก step ต่อกัน
"""

import json
import os
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import ifc_to_json
import json_to_vector
import json_to_graph_consolidated
import json_to_graph_decomposed

# re-export ฟังก์ชันที่ไฟล์อื่นอาจ import ไว้แล้ว (backward compatibility)
from ifc_to_json import load_excel_specs, parse_and_fuse_ifc
from json_to_vector import build_vector_store
from json_to_graph_consolidated import build_graph_consolidated
from json_to_graph_decomposed import build_graph_decomposed

# บอก linter ว่าตั้งใจ re-export — ไม่ใช่ import ที่ไม่ได้ใช้
__all__ = [
    "run_pipeline",
    "load_excel_specs",
    "parse_and_fuse_ifc",
    "build_vector_store",
    "build_graph_consolidated",
    "build_graph_decomposed",
]


# ---------------------------------------------------------------------------
# Pipeline หลัก
# ---------------------------------------------------------------------------

def run_pipeline(
    files: list,
    workspace_id: str,
    workspace_dir: str,
    graph_method: str = "decomposed",
) -> dict:
    """
    รัน pipeline ทั้งหมด

    Args:
        files: รายการไฟล์ (.ifc และ .xlsx/.xls)
        workspace_id: ID ของ workspace สำหรับ Neo4j
        workspace_dir: โฟลเดอร์สำหรับเก็บ output (JSON, vector store)
        graph_method: วิธีสร้าง graph — "consolidated" หรือ "decomposed"

    Returns:
        dict สรุปผล: จำนวน elements, จำนวนที่ fuse กับ Excel สำเร็จ, path ของ vector store
    """
    t0 = time.monotonic()

    # แยกไฟล์ตามประเภท
    ifc_files = [f for f in files if f.lower().endswith(".ifc")]
    excel_files = [f for f in files if f.lower().endswith((".xlsx", ".xls"))]

    print("=== Pipeline เริ่ม — workspace=%s ===" % (workspace_id,))

    if not ifc_files:
        print("ไม่พบไฟล์ IFC — หยุด pipeline")
        return {"elements": 0, "fused": 0, "vector_path": None}

    # กำหนด path ของ output
    json_path = str(Path(workspace_dir) / "debug_json" / "unified_data.json")
    vector_path = str(Path(workspace_dir) / "vector_store")

    # Step 1: IFC + Excel → JSON
    all_elements = []
    for ifc_path in ifc_files:
        elements = ifc_to_json.run(ifc_path, excel_files, json_path)
        all_elements.extend(elements)

    # Step 2: JSON → Vector Store
    json_to_vector.run(json_path, vector_path)

    # Step 3: JSON → Neo4j Graph
    if graph_method == "consolidated":
        json_to_graph_consolidated.run(json_path, workspace_id, ifc_files[0])
    else:
        json_to_graph_decomposed.run(json_path, workspace_id)

    fused_count = sum(1 for e in all_elements if e["metadata"]["excel_fused"])
    print("=== Pipeline เสร็จ — %.1fs ===" % (time.monotonic() - t0,))

    return {
        "elements": len(all_elements),
        "fused": fused_count,
        "vector_path": vector_path,
    }


if __name__ == "__main__":
    base_dir = os.path.dirname(os.path.abspath(__file__))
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
            graph_method="decomposed",  # เปลี่ยนเป็น "consolidated" เพื่อ debug อีกแบบ
        )
        print("\nเสร็จเรียบร้อย! ผลลัพธ์:")
        print(json.dumps(result, indent=2, ensure_ascii=False))
    except Exception as e:
        print("Pipeline error: %s" % (e,))
