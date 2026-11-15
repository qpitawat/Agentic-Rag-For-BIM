import json
import re
import time
import hashlib
from pathlib import Path

import pandas as pd
import ifcopenshell
from collections import Counter

import bim_ontology


# หัวคอลัมน์ key ในไฟล์ Excel
KEY_COLUMN_HINTS = (
    "typemark", "type mark", "mark", "tag", "รหัส", "id", "code", "asset",
    "รหัสแอร์", "ชื่ออุปกรณ์", "เลขครุภัณฑ์", "ชื่อกล้อง", "เลขอุปกรณ์", "ชนิด"
)

# field ภายในที่ติดไปกับ row_data (ไม่ถูกเขียนลง Fused_ExcelData)
ROW_ID_FIELD = "_row_id"
ROW_TAG_FIELD = "_row_tag"
ROW_ONLY_PREFIX = "__row__:"   # key ที่ใช้เก็บแถวที่ไม่มี key ไม่ซ้ำเลย — ไม่ใช้จับคู่กับ IFC


def _excel_fields(row_data: dict) -> dict:
    return {k: v for k, v in row_data.items() if not k.startswith("_")}


# โหลด Excel
def load_excel_specs(excel_path: str) -> dict:
    print("กำลังโหลด Excel: %s" % (excel_path,))
    t0 = time.monotonic()

    all_sheets = pd.read_excel(excel_path, sheet_name=None, dtype=str)
    specs = {}
    rows = []                 # (row_id, row_data, candidate keys)
    key_rows = Counter()      # key -> จำนวนแถวที่มีค่านี้
    total_rows = 0

    for sheet_name, df in all_sheets.items():
        df = df.fillna("")
        if df.empty:
            continue

        # หาคอลัมน์ที่น่าจะเป็น key
        key_cols = [
            col for col in df.columns
            if any(hint in col.lower() for hint in KEY_COLUMN_HINTS)
        ]

        if not key_cols:
            print(f"[WARNING] ชีต '{sheet_name}' ไม่พบคอลัมน์ Key — ใช้คอลัมน์แรกแทน: {df.columns[0]}")
        else:
            print(f"ชีต '{sheet_name}' พบ Key columns: {key_cols}")

        for i, (_, row) in enumerate(df.iterrows(), start=1):
            row_data = {k: v for k, v in row.to_dict().items() if v}
            row_data["SheetName"] = sheet_name
            keys = [str(row[col]).strip() for col in key_cols]
            keys = [k for k in keys if k and len(k) > 2]
            rows.append((f"{sheet_name}#{i}", row_data, keys))
            for key in set(keys):
                key_rows[key] += 1

        total_rows += len(df)

    # ใช้เป็น key ได้เฉพาะค่าที่ระบุแถวได้แถวเดียว — ค่าหมวดหมู่ที่ซ้ำหลายแถว (เช่น "Camera" 46 แถว,
    # "R410A" 376 แถว) เคยทำให้แถวสุดท้ายทับแถวอื่นทั้งหมด แล้ว regex ไปผูกกับ IFC element ทุกตัวที่ชื่อคล้าย
    # (กล้อง IFC 38 ตัวได้ข้อมูลกล้องตัวเดียว) และสร้าง node ซ้ำให้แถวเดียวกันหลายตัว
    shared = {k for k, n in key_rows.items() if n > 1}
    for row_id, row_data, keys in rows:
        unique = [k for k in keys if k not in shared]
        code_like = [k for k in unique if len(k) >= 4 and re.search(r"\d", k)]
        row_data[ROW_ID_FIELD] = row_id
        row_data[ROW_TAG_FIELD] = (code_like or unique or keys or [row_id])[0]
        for key in unique:
            specs[key] = row_data
        if not unique:  # แถวที่ไม่มี key ไม่ซ้ำเลย (เช่น โคมไฟ) — ยังต้องเป็น standalone 1 แถว 1 element
            specs[ROW_ONLY_PREFIX + row_id] = row_data

    print(
        "โหลด Excel สำเร็จ — %d unique keys จาก %d rows ใน %d ชีต (ข้าม key ที่ซ้ำหลายแถว %d ค่า) (%.2fs)"
        % (len(specs), total_rows, len(all_sheets), len(shared), time.monotonic() - t0)
    )
    return specs


def _get_ifc_properties(product) -> dict:
    """ดึง properties โดยจัดกลุ่มเป็น Nested Dict ตามชื่อ PropertySet"""
    properties = {}

    for definition in getattr(product, "IsDefinedBy", []):
        if not definition.is_a("IfcRelDefinesByProperties"):
            continue

        pset = definition.RelatingPropertyDefinition
        if not pset.is_a("IfcPropertySet"):
            continue

        pset_name = pset.Name
        if pset_name not in properties:
            properties[pset_name] = {}

        for prop in getattr(pset, "HasProperties", []):
            if prop.is_a("IfcPropertySingleValue") and prop.NominalValue:
                # จัดเก็บเป็น Key-Value ตรงๆ จะดีต่อ Vector Search มากกว่า
                properties[pset_name][prop.Name] = str(prop.NominalValue.wrappedValue)

    return properties


def _find_excel_match(name: str, tag: str, properties: dict, excel_specs: dict, precompiled: dict) -> str | None:
    excel_specs_lower = {k.strip().lower(): k for k in excel_specs}

    # วิธีที่ 1: Exact match (Name/Tag)
    for candidate in (name, tag, name.strip(), tag.strip()):
        if candidate and candidate in excel_specs:
            return candidate

    # วิธีที่ 2: Regex match (Name/Tag)
    name_lower = name.lower()
    tag_lower = tag.lower()
    for ex_key, pattern in precompiled.items():
        if pattern.search(name_lower) or pattern.search(tag_lower):
            return ex_key

    # วิธีที่ 3 & 4: ค้นหาจาก Value ภายใน Nested Properties
    for pset_name, props in properties.items():
        for prop_name, val in props.items():
            val_str = str(val).strip()
            
            # Exact match
            if val_str in excel_specs:
                return val_str
            
            # Lowercase match
            val_lower = val_str.lower()
            if val_lower in excel_specs_lower:
                return excel_specs_lower[val_lower]

    return None


def parse_and_fuse_ifc(ifc_path: str, excel_specs: dict) -> list:
    print("กำลัง parse IFC: %s" % (ifc_path,))
    t0 = time.monotonic()

    model = ifcopenshell.open(ifc_path)
    all_products = model.by_type("IfcProduct")
    
    precompiled = {}
    for key in excel_specs:
        if key.startswith(ROW_ONLY_PREFIX):
            continue
        key_lower = key.strip().lower()
        if not key_lower.isdigit() and len(key_lower) > 2:
            precompiled[key] = re.compile(r"\b" + re.escape(key_lower) + r"\b")

    elements = []
    used_excel_rows = set()

    for product in all_products:
        if not hasattr(product, "GlobalId"):
            continue

        name = getattr(product, "Name", None) or ""
        tag = getattr(product, "Tag", None) or ""
        ifc_type = product.is_a()

        element = {
            "global_id": product.GlobalId,
            "metadata": {
                "name": name,
                "tag": tag,
                "ifc_type": ifc_type,
                "brick_class": "",
                "excel_fused": False
            },
            "properties": _get_ifc_properties(product),
            "relationships": [] # รวม Edges ไว้ที่เดียวสำหรับ Graph DB
        }

        # --- ส่วนเชื่อมโยงข้อมูล Excel ---
        match_key = _find_excel_match(name, tag, element["properties"], excel_specs, precompiled)
        if match_key:
            # สร้าง Pset ใหม่แยกออกมาสำหรับ Excel เพื่อไม่ให้ปนกับข้อมูล IFC ดั้งเดิม
            element["properties"]["Fused_ExcelData"] = {}
            for k, v in _excel_fields(excel_specs[match_key]).items():
                canonical_key = bim_ontology.normalize_property_key(k)
                element["properties"]["Fused_ExcelData"][canonical_key] = str(v)

            if "ac_id" in element["properties"]["Fused_ExcelData"]:
                element["properties"]["Fused_ExcelData"]["hvac_unit_role"] = bim_ontology.resolve_hvac_unit_role(
                    element["properties"]["Fused_ExcelData"]["ac_id"]
                )

            element["metadata"]["excel_fused"] = True
            used_excel_rows.add(excel_specs[match_key][ROW_ID_FIELD])

        element["metadata"]["brick_class"] = bim_ontology.resolve_brick_class(ifc_type, element["properties"])

        # --- ส่วนจัดการความสัมพันธ์ (Edges) สำหรับ Graph ---
        # 1. Spatial Containment (ตั้งค่าเป็น Edge: CONTAINED_IN)
        for rel in getattr(product, "ContainedInStructure", []):
            container = rel.RelatingStructure
            element["relationships"].append({
                "target_id": container.GlobalId,
                "target_name": getattr(container, "Name", ""),
                "target_type": container.is_a(),
                "edge_type": "CONTAINED_IN",
                "ifc_relation_class": rel.is_a()
            })

        # 2. MEP Connectivity (ตั้งค่าเป็น Edge: CONNECTED_TO)
        for rel in getattr(product, "ConnectedTo", []):
            if hasattr(rel, "RelatedElement"):
                conn = rel.RelatedElement
                element["relationships"].append({
                    "target_id": conn.GlobalId,
                    "target_name": getattr(conn, "Name", ""),
                    "target_type": conn.is_a(),
                    "edge_type": "CONNECTED_TO",
                    "ifc_relation_class": rel.is_a()
                })

        elements.append(element)

    # แก้ไขจุดที่เกิด Error: ดึงค่าผ่านคีย์ metadata ชั้นใน
    fused_count = sum(1 for e in elements if e["metadata"]["excel_fused"])
    print(
        "Parse IFC เสร็จ — %d elements, %d เชื่อม Excel สำเร็จ (%.2fs)"
        % (len(elements), fused_count, time.monotonic() - t0)
    )

    # เพิ่ม Excel rows ที่ไม่ match กับ IFC element ไหนเลย (Zero Data Loss)
    # 1 แถว Excel ที่ไม่ match = 1 standalone element (เดิมสร้างต่อ key ทำให้แถวที่มีหลาย key เกิด node ซ้ำ)
    leftover_rows = {}
    for row_data in excel_specs.values():
        if row_data[ROW_ID_FIELD] not in used_excel_rows:
            leftover_rows[row_data[ROW_ID_FIELD]] = row_data
    leftover_keys = leftover_rows  # จำนวนสำหรับ log ด้านล่าง
    if leftover_rows:
        print("พบ %d Excel rows ที่ไม่ match — สร้างเป็น Standalone element" % (len(leftover_rows),))
        for row_data in leftover_rows.values():
            key = row_data[ROW_TAG_FIELD]

            # จัดกลุ่มให้เป็น Nested PropertySet เหมือนกับข้อมูลตัวปกติ
            props = {"Fused_ExcelData": {}}
            for k, v in _excel_fields(row_data).items():
                canonical_key = bim_ontology.normalize_property_key(k)
                props["Fused_ExcelData"][canonical_key] = str(v)

            if "ac_id" in props["Fused_ExcelData"]:
                props["Fused_ExcelData"]["hvac_unit_role"] = bim_ontology.resolve_hvac_unit_role(
                    props["Fused_ExcelData"]["ac_id"]
                )

            # ปรับโครงสร้างหลักให้มี metadata, properties, relationships เหมือนส่วนอื่น
            standalone = {
                # deterministic: แถวเดิม → global_id เดิมทุกครั้งที่รัน (เดิมใช้ uuid4 สุ่ม)
                "global_id": "ExcelOnly_" + hashlib.sha1(row_data[ROW_ID_FIELD].encode("utf-8")).hexdigest()[:12],
                "metadata": {
                    "name": f"Standalone Data: {key}",
                    "tag": key,
                    "ifc_type": "ExcelDataOnly",
                    "brick_class": bim_ontology.resolve_brick_class("ExcelDataOnly", props),
                    "excel_fused": True,
                },
                "properties": props,
                "relationships": [] # ไม่มีเส้นความสัมพันธ์เชิงพื้นที่
            }
            elements.append(standalone)

    print("จำนวน element ทั้งหมด: %d (รวม %d standalone Excel)" % (len(elements), len(leftover_keys)))
    return elements

def save_json(elements: list, output_path: str) -> None:
    """บันทึก elements เป็น JSON file"""
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(elements, f, indent=2, ensure_ascii=False)
    print("บันทึก JSON สำเร็จ → %s (%d elements)" % (output_path, len(elements)))

def run(ifc_path: str, excel_paths: list, output_json_path: str) -> list:
    """รัน Step 1: IFC + Excel → JSON"""
    # โหลด Excel ทุกไฟล์รวมกัน
    all_specs = {}
    for excel_path in excel_paths:
        all_specs.update(load_excel_specs(excel_path))

    # Parse IFC แล้วเชื่อม Excel
    elements = parse_and_fuse_ifc(ifc_path, all_specs)

    # บันทึก JSON
    save_json(elements, output_json_path)

    return elements


if __name__ == "__main__":
    import os
    base_dir = os.path.dirname(os.path.abspath(__file__))
    workspace = os.path.join(base_dir, "Data", "Chamchuri")

    elements = run(
        ifc_path=os.path.join(workspace, "As-is BIM Model_CEN088_RVT24.ifc"),
        excel_paths=[os.path.join(workspace, "database_งานระบบจามจุรี 10.xlsx")],
        output_json_path=os.path.join(workspace, "debug_json", "unified_data.json"),
    )
    print(f"สร้าง {len(elements)} elements เสร็จแล้ว")