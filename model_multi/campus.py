"""
ทะเบียนอาคารในวิทยาเขต — ใช้ร่วมกันโดย Graph / Hybrid / Vector ใน model_multi (ไฟล์นี้ไม่ใช่ agent)
เพิ่มอาคารใหม่ = เพิ่มแถวใน BUILDINGS ที่เดียว
"""

import re
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent

BUILDINGS = {
    "chamchuri_01": {"name": "อาคารเฉลิมราชกุมารี 60 พรรษา"},
    "chamchuri_02": {"name": "Synthetic Chamchuri 02"},
    "chamchuri_03": {"name": "Synthetic Chamchuri 03"},
}
# vector store รวมทุกอาคาร (ทุก chunk มี metadata workspace_id) — สร้างด้วย vector_campus.py build (24 พ.ย. 2026)
# store แยกต่ออาคารเดิม (Data/Chamchuri/vector_store_postfix, Data/SyntheticCampus/chamchuri_0{2,3}/vector_store) ยังอยู่ ไม่ถูกแก้
CAMPUS_VECTOR_PATH = SRC / "Data/Campus/vector_store"


def workspace_ids_of(state: dict) -> list[str]:
    """อาคารที่ต้องค้น: state["workspace_ids"] > state["workspace_id"] > ทุกอาคาร"""
    ids = state.get("workspace_ids") or ([state["workspace_id"]] if state.get("workspace_id") else list(BUILDINGS))
    return sorted(set(ids))


def building_name(ws: str) -> str:
    return BUILDINGS.get(ws, {}).get("name", ws)


def has_vector(ws: str) -> bool:
    """อาคารนี้อยู่ใน vector store รวมหรือไม่ (อ่าน campus_manifest.json)"""
    import vector_campus
    return (CAMPUS_VECTOR_PATH / "index.faiss").exists() and ws in vector_campus.load_manifest(CAMPUS_VECTOR_PATH)["workspaces"]


def buildings_named_in(query: str, workspace_ids: list[str]) -> list[str]:
    """คำถามที่ระบุชื่ออาคาร ค้นเฉพาะอาคารนั้น — ไม่ระบุ = ทุกอาคาร"""
    q = query.lower()
    named = [ws for ws in workspace_ids if building_name(ws).lower() in q or re.search(rf"\b{re.escape(ws)}\b", q)]
    return named or workspace_ids


def floors_of(graph_db, ws: str) -> list[str]:
    """ชื่อชั้นจริงของอาคารจาก BuildingStorey ใน graph"""
    rows = graph_db.query("MATCH (s:BuildingStorey) WHERE s.workspace_id = $w RETURN DISTINCT s.name AS n", params={"w": ws})
    return sorted(str(r["n"]) for r in rows if r.get("n"))


def catalog_text(workspace_ids: list[str], graph_db=None) -> str:
    """รายชื่ออาคาร (และชั้นของแต่ละอาคาร ถ้ามี graph) สำหรับใส่ใน prompt"""
    lines = []
    for ws in workspace_ids:
        line = f"- workspace_id '{ws}' = building \"{building_name(ws)}\""
        if graph_db is not None:
            floors = floors_of(graph_db, ws)
            if floors:
                line += " | storeys: " + ", ".join(floors)
        lines.append(line)
    return "\n".join(lines)
