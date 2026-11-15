"""
นำอาคารจำลองที่สร้างจาก make_synthetic_building.py เข้า Neo4j (graph เท่านั้น — ยังไม่สร้าง vector)

ขั้นตอน:
  1. ifc_to_json: IFC ต้นฉบับ (ไม่แก้ไข) + Excel ของอาคารจำลอง → JSON
  2. (ถ้า generation_log มี max_floor) กรอง IFC element ที่อยู่ใน storey ที่ถูกตัดออก
     ('ระดับพื้นชั้น 13'..'ระดับพื้นชั้น 20') พร้อม storey เหล่านั้นเอง
  3. json_to_graph_consolidated → workspace ใหม่ โดยตั้งชื่อ Building ของอาคารจำลอง
  4. ตรวจผลใน Neo4j เทียบกับ Excel + ยืนยันว่า workspace อื่น (chamchuri_01) ไม่ถูกแตะ

Output (ใน Data/SyntheticCampus/<workspace>/):
  debug_json/unified_data.json   JSON ที่ ingest จริง
  ingest_report.json             จำนวน element ที่กรอง, ผลตรวจใน Neo4j, node count ของ workspace อื่นก่อน/หลัง

ตัวอย่าง:
  python synthetic/build_synthetic_graph.py --workspace chamchuri_02 --building-name "Synthetic Chamchuri 02"
"""

import argparse
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from collections import Counter

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))

import ifc_to_json  # noqa: E402
import json_to_graph_consolidated  # noqa: E402

DEFAULT_OUT_ROOT = SRC_DIR / "Data" / "SyntheticCampus"
THAI_FLOOR_RE = re.compile(r"^ระดับพื้นชั้น\s*(\d+)$")
AC_ID_RE = re.compile(r"^(ACU|FCU|AHU)-")
# ไม่ใช่ชิ้นส่วนทางกายภาพที่ต้องหา storey (Excel-only หรือโครงสร้าง spatial เอง)
NON_PHYSICAL = {"ExcelDataOnly", "IfcProject", "IfcSite", "IfcBuilding", "IfcBuildingStorey"}


def node_counts(driver, workspace_ids: list) -> dict:
    with driver.session() as s:
        return {w: s.run("MATCH (n {workspace_id: $w}) RETURN count(n) AS c", w=w).single()["c"] for w in workspace_ids}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--building-name", required=True)
    ap.add_argument("--other-workspaces", default="chamchuri_01", help="workspace ที่ต้องไม่ถูกแตะ (คั่นด้วย ,)")
    ap.add_argument("--verify-only", action="store_true", help="ข้ามขั้น 1–3 (ใช้ graph ที่ ingest ไว้แล้ว) ตรวจใหม่อย่างเดียว")
    ap.add_argument("--dry-run", action="store_true",
                    help="ทำขั้น 1–2 (IFC+Excel→JSON, กรองชั้น) แล้วรายงานผลอย่างเดียว — ไม่แตะ Neo4j และไม่ทับ JSON ที่ ingest อยู่")
    args = ap.parse_args()

    out_dir = DEFAULT_OUT_ROOT / args.workspace
    log = json.load(open(out_dir / "generation_log.json", encoding="utf-8"))
    ifc_path = str(SRC_DIR / log["source_ifc"]["path"])
    excel_path = str(out_dir / f"database_{args.workspace}.xlsx")
    json_path = out_dir / "debug_json" / "unified_data.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    max_floor = log["max_floor"]
    report = {"workspace_id": args.workspace, "building_name": args.building_name,
              "started_at": datetime.now().isoformat(timespec="seconds"), "max_floor": max_floor}
    t0 = time.monotonic()
    others = [w.strip() for w in args.other_workspaces.split(",") if w.strip()]
    driver = json_to_graph_consolidated._get_neo4j_driver()

    if args.dry_run:
        preview = out_dir / "debug_json" / "unified_data.preview.json"
        elements = ifc_to_json.run(ifc_path, [excel_path], str(preview))
        kept, exclude, stats = cut_floors(elements, ifc_path, max_floor)
        with open(preview, "w", encoding="utf-8") as f:
            json.dump(kept, f, ensure_ascii=False, indent=2)
        stats.update({"workspace_id": args.workspace, "created_at": report["started_at"],
                      "elements_from_ifc_to_json": len(elements), "elements_after_cut": len(kept), "preview_json": str(preview)})
        with open(out_dir / "dryrun_report.json", "w", encoding="utf-8") as f:
            json.dump(stats, f, ensure_ascii=False, indent=2, default=str)
        print(json.dumps(stats, ensure_ascii=False, indent=2, default=str))
        driver.close()
        return

    if args.verify_only:
        report = json.load(open(out_dir / "ingest_report.json", encoding="utf-8"))
        report["reverified_at"] = datetime.now().isoformat(timespec="seconds")
        exclude = frozenset(report.get("excluded_storeys", []))
        report["other_workspaces_node_count_now"] = node_counts(driver, others)
    else:
        exclude = ingest(args, out_dir, log, ifc_path, excel_path, json_path, max_floor, report, driver, others)

    verify(args, excel_path, exclude, report, driver, ifc_path, max_floor)
    driver.close()
    if not args.verify_only:
        report["elapsed_s"] = round(time.monotonic() - t0, 1)
    with open(out_dir / "ingest_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2, default=str)

    for c in report["checks"]:
        print(f"[{'PASS' if c['ok'] else 'FAIL'}] {c['check']}")
    print(json.dumps({k: v for k, v in report.items() if k != "checks"}, ensure_ascii=False, indent=2, default=str))
    sys.exit(0 if report["all_checks_pass"] else 1)


def z_of(entity):
    import ifcopenshell.util.placement as up
    return up.get_local_placement(entity.ObjectPlacement)[2][3] if getattr(entity, "ObjectPlacement", None) else None


def storey_of(e):
    """ชื่อ storey ของ IFC element — ตรงๆ หรือผ่าน "ตัวแม่" ใน IFC (ใช้ฟังก์ชันเดียวกับตอนสร้าง graph)"""
    st = json_to_graph_consolidated.ifc_parent_storey(e)
    return st.Name if st is not None else None


def cut_band(model, max_floor):
    """ชื่อ storey ที่ถูกตัด + ช่วงความสูง [lo, hi) ของชั้นเหล่านั้น (ใช้ตรวจไขว้เท่านั้น)"""
    elev = {s.Name: s.Elevation for s in model.by_type("IfcBuildingStorey")}
    cut = {n for n in elev if THAI_FLOOR_RE.match(n or "") and int(THAI_FLOOR_RE.match(n).group(1)) > max_floor}
    top = max(elev[n] for n in cut)
    return cut, min(elev[n] for n in cut), min(v for v in elev.values() if v > top)


def cut_floors(elements, ifc_path, max_floor):
    """ตัดชั้น > max_floor ออกจาก JSON:
      (a) element ที่ CONTAINED_IN storey ที่ถูกตัด (+ storey เอง)
      (b) IFC element ที่ไม่ผูก storey ตรงๆ แต่ "ตัวแม่" ใน IFC อยู่ใน storey ที่ถูกตัด (storey_of)
    ตำแหน่ง Z ใช้ตรวจไขว้ในรายงานเท่านั้น ไม่ได้ใช้ตัดสิน (บางชนิด เช่น IfcCurtainWall/IfcColumn มี Z = 0 จาก Revit)
    คืน (kept, exclude_storey_names, stats)"""
    if not max_floor:
        return elements, frozenset(), {}
    import ifcopenshell
    model = ifcopenshell.open(ifc_path)
    exclude, lo, hi = cut_band(model, max_floor)
    storeys = {e["global_id"]: e["metadata"]["name"] for e in elements if e["metadata"]["ifc_type"] == "IfcBuildingStorey"}
    cut_gids = {g for g, n in storeys.items() if n in exclude}
    by_storey, by_parent, unresolved, agree = 0, Counter(), Counter(), Counter()
    kept = []
    for e in elements:
        rels = [r for r in e["relationships"] if r["edge_type"] == "CONTAINED_IN"]
        if e["global_id"] in cut_gids or any(r["target_id"] in cut_gids for r in rels):
            by_storey += 1
            continue
        if not rels and e["metadata"]["ifc_type"] not in NON_PHYSICAL:
            ent = model.by_guid(e["global_id"])
            st = storey_of(ent)
            z = z_of(ent)
            agree[(st in exclude, z is not None and lo <= z < hi)] += 1
            if st is None:
                unresolved[e["metadata"]["ifc_type"]] += 1
            elif st in exclude:
                by_parent[e["metadata"]["ifc_type"]] += 1
                continue
        kept.append(e)
    n = sum(agree.values())
    stats = {"excluded_storeys": sorted(exclude, key=lambda x: int(THAI_FLOOR_RE.match(x).group(1))),
             "removed_by_storey": by_storey,
             "removed_by_parent_storey": sum(by_parent.values()), "removed_by_parent_storey_types": dict(by_parent),
             "unassigned_without_parent_storey": dict(unresolved),
             "z_cross_check": {"band": [round(lo, 3), round(hi, 3)], "unassigned_checked": n,
                               "agree": agree[(True, True)] + agree[(False, False)],
                               "parent_cut_but_z_outside": agree[(True, False)], "parent_kept_but_z_inside": agree[(False, True)]}}
    return kept, frozenset(exclude), stats


def ingest(args, out_dir, log, ifc_path, excel_path, json_path, max_floor, report, driver, others) -> frozenset:

    # 1) IFC + Excel -> JSON
    elements = ifc_to_json.run(ifc_path, [excel_path], str(json_path))
    report["elements_from_ifc_to_json"] = len(elements)

    # 2) กรองชั้นที่ถูกตัด (ตาม storey + ตามตำแหน่ง Z สำหรับ element ที่ไม่ผูก storey)
    exclude = frozenset()
    if max_floor:
        kept, exclude, stats = cut_floors(elements, ifc_path, max_floor)
        report.update(stats)
        report["elements_removed_by_floor_cut"] = len(elements) - len(kept)
        elements = kept
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(elements, f, ensure_ascii=False, indent=2)
    report["elements_ingested"] = len(elements)

    # 3) ingest (+ นับ node ของ workspace อื่นก่อน/หลัง)
    report["other_workspaces_node_count_before"] = node_counts(driver, others)
    json_to_graph_consolidated.run(str(json_path), args.workspace, ifc_path, args.building_name, exclude)
    report["other_workspaces_node_count_after"] = node_counts(driver, others)
    return exclude


def verify(args, excel_path, exclude, report, driver, ifc_path=None, max_floor=None) -> None:
    """4) ตรวจใน Neo4j เทียบกับ Excel"""
    xl = pd.read_excel(excel_path, sheet_name=None, dtype=str)
    ac = pd.concat([xl["AC_Split"], xl["AC_VRV"]]).dropna(subset=["รหัสแอร์"])
    expected_by_floor = ac.groupby(ac["ชั้น"].str.strip())["รหัสแอร์"].nunique().to_dict()
    checks = []
    with driver.session() as s:
        w = args.workspace
        got = {r["floor"]: r["n"] for r in s.run(
            "MATCH (a:Asset {workspace_id: $w}) WHERE a.Fused_ExcelData_ac_id IS NOT NULL "
            "RETURN trim(a.Fused_ExcelData_floor) AS floor, count(DISTINCT a.Fused_ExcelData_ac_id) AS n", w=w)}
        checks.append({"check": "จำนวน AC ต่อชั้นใน graph ตรงกับ Excel", "ok": got == expected_by_floor,
                       "expected": expected_by_floor, "graph": got})
        bname = s.run("MATCH (b:Building {workspace_id: $w}) RETURN collect(b.name) AS n", w=w).single()["n"]
        checks.append({"check": "ชื่ออาคารใน graph", "ok": bname == [args.building_name], "graph": bname})
        st = s.run("MATCH (:Building {workspace_id: $w})-[:HAS_STOREY]->(f) RETURN collect(f.name) AS n", w=w).single()["n"]
        leaked = [n for n in st if n in exclude]
        checks.append({"check": "ไม่มี storey ที่ถูกตัดหลงเหลือใน graph", "ok": not leaked, "storey_count": len(st), "leaked": leaked})
        # นับรหัสที่ไม่ซ้ำ — ifc_to_json index แถว Excel ด้วยหลายคอลัมน์ key จึงมีบางแถวกลายเป็น node ซ้ำ
        # 2–3 ตัว (เป็นพฤติกรรมเดิมของ pipeline, chamchuri_01 ก็เป็นเหมือนกัน)
        roles = {r["role"]: r["n"] for r in s.run(
            "MATCH (a:Asset {workspace_id: $w}) WHERE a.Fused_ExcelData_ac_id IS NOT NULL "
            "RETURN a.Fused_ExcelData_hvac_unit_role AS role, count(DISTINCT a.Fused_ExcelData_ac_id) AS n", w=w)}
        exp_roles = {"outdoor": int(ac["รหัสแอร์"].str.startswith("ACU").sum()),
                     "indoor": int((~ac["รหัสแอร์"].str.startswith("ACU")).sum())}
        checks.append({"check": "hvac_unit_role (indoor/outdoor) ครบตาม Excel", "ok": roles == exp_roles,
                       "expected": exp_roles, "graph": roles})
        dup = s.run("MATCH (a:Asset {workspace_id: $w}) WHERE a.Fused_ExcelData_ac_id IS NOT NULL "
                    "RETURN count(*) AS nodes, count(DISTINCT a.Fused_ExcelData_ac_id) AS ids", w=w).single()
        report["ac_nodes_vs_distinct_ids"] = {"nodes": dup["nodes"], "distinct_ids": dup["ids"],
                                              "note": "node ซ้ำมาจาก ifc_to_json (พฤติกรรมเดิม เหมือน chamchuri_01)"}
    if max_floor:
        import ifcopenshell
        model = ifcopenshell.open(ifc_path)
        cut, _, _ = cut_band(model, max_floor)
        with driver.session() as s:
            un = [r["g"] for r in s.run("MATCH (:Building {workspace_id: $w})-[:CONTAINS_UNASSIGNED_ELEMENT]->(a) "
                                        "WHERE a.ifc_type <> 'ExcelDataOnly' RETURN a.global_id AS g", w=args.workspace)]
        left = Counter(model.by_guid(g).is_a() for g in un if storey_of(model.by_guid(g)) in cut)
        checks.append({"check": "ไม่มี IFC element ที่ไม่ผูก storey แต่ตัวแม่อยู่ในชั้นที่ถูกตัด หลงเหลือใน graph",
                       "ok": not left, "left": dict(left)})
    checks.append({"check": "workspace อื่นไม่ถูกแตะ (node count ก่อน = หลัง)",
                   "ok": report["other_workspaces_node_count_before"] == report["other_workspaces_node_count_after"]
                   == report.get("other_workspaces_node_count_now", report["other_workspaces_node_count_after"])})
    report["checks"] = checks
    report["all_checks_pass"] = all(c["ok"] for c in checks)


if __name__ == "__main__":
    main()
