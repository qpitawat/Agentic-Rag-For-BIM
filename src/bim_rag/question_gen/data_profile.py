"""
โปรไฟล์ข้อมูลและโครงสร้าง graph ต่ออาคาร (Action item ประชุม 6 ต.ค. ข้อ 2) — อ่านอย่างเดียว ไม่แก้ Neo4j

  python -m qgen.data_profile                      # ทุกอาคาร -> Results/data_profile_<date>.xlsx/.json
  python -m qgen.data_profile --no-neo4j           # เฉพาะส่วนที่คำนวณจาก JSON

1) โครงสร้าง graph (Neo4j): จำนวน node/edge ตามชนิด, degree, ความเป็น tree (edge = node − 1 และทุก node มี parent ≤ 1)
2) อุปกรณ์ที่มีข้อมูล (แถว Excel ที่ผูกเข้า graph) ต่อหมวด + ความครบของแต่ละ field
3) สัดส่วน "ไม่มีคำตอบตามธรรมชาติ" (วิธีย้อนกลับของ Prof. Fortes): สุ่ม (อุปกรณ์ × attribute ที่ถามได้) แบบสม่ำเสมอ
   แล้วนับว่ากี่ % ไม่มีค่าในข้อมูล — แยกจากคำตอบ "ไม่มี/0" (ชั้น × ชนิดอุปกรณ์ที่ว่าง) ซึ่งเป็นคำตอบจริง ไม่ใช่ข้อมูลหาย (Prof. Ichikawa)
"""

import argparse
import json
import os
import random
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import pandas as pd

from bim_rag.config import ENV_FILE, RESULTS_DIR

from .common import BUILDINGS
from .verify import jfloor

# attribute ที่คำถามถามได้ต่อหมวด (key ใน Fused_ExcelData)
ASKABLE = {
    "AC_Split": ["brand", "cooling_capacity_btu", "refrigerant_type", "specification", "installation_year", "floor", "acu_id"],
    "AC_VRV": ["brand", "cooling_capacity_btu", "refrigerant_type", "specification", "installation_year", "floor", "linked_unit"],
    "CCTV": ["brand", "floor", "equipment_name"],
    "Lift": ["brand", "model", "installation_year", "floor"],
    "ระบบปั๊ม": ["brand", "model", "floor"],
    "บำบัด": ["brand", "floor"],
    "โคมไฟฟ้า": ["floor", "quantity"],
}
SKIP = {"system_category", "sequence", "source_sheet", "row_id"}


def data_rows(ws):
    els = json.loads(Path(BUILDINGS[ws]["json"]).read_text(encoding="utf-8"))
    rows = defaultdict(list)
    storeys = set()
    for e in els:
        m = e["metadata"]
        if m.get("ifc_type") == "IfcBuildingStorey" and jfloor(m.get("name")):
            storeys.add(jfloor(m.get("name")))
        fx = e.get("properties", {}).get("Fused_ExcelData")
        if fx:
            rows[fx.get("system_category")].append({k: str(v).strip() for k, v in fx.items()})
    return rows, storeys


def blank(v):
    return v in ("", "nan", "None", "-")


def profile_data(ws, rng, samples=2000):
    rows, storeys = data_rows(ws)
    out = {"devices_with_data": {k: len(v) for k, v in sorted(rows.items())}}
    comp = []
    for cat, rs in sorted(rows.items()):
        keys = sorted({k for r in rs for k in r} - SKIP)
        for k in keys:
            filled = sum(not blank(r.get(k, "")) for r in rs)
            comp.append({"workspace": ws, "category": cat, "field": k, "rows": len(rs), "filled": filled,
                         "filled_%": round(100 * filled / len(rs), 1), "askable": k in ASKABLE.get(cat, [])})
    # วิธีย้อนกลับ: สุ่ม (อุปกรณ์, attribute ที่ถามได้) แบบสม่ำเสมอทั้งอาคาร
    pool = [(cat, r) for cat, rs in rows.items() if cat in ASKABLE for r in rs]
    miss, by_cat = 0, Counter()
    for _ in range(samples):
        cat, r = pool[rng.randrange(len(pool))]
        k = rng.choice(ASKABLE[cat])
        if blank(r.get(k, "")):
            miss += 1
            by_cat[cat] += 1
    out["natural_missing_rate"] = round(miss / samples, 3)
    out["natural_missing_by_category"] = dict(by_cat)
    # ชั้น × ชนิดอุปกรณ์ที่ไม่มีอุปกรณ์เลย -> คำตอบ "ไม่มี / 0" (เป็นคำตอบจริง ไม่ใช่ข้อมูลหาย)
    floors_by_cat = {cat: {jfloor(r.get("floor")) for r in rs} - {None} for cat, rs in rows.items()}
    groups = {"AC indoor": [r for c in ("AC_Split", "AC_VRV") for r in rows[c] if r.get("hvac_unit_role") == "indoor"],
              "Camera": [r for r in rows["CCTV"] if r.get("equipment_name") == "Camera"],
              "Pump": rows["ระบบปั๊ม"] + rows["บำบัด"], "Light fixture": rows["โคมไฟฟ้า"]}
    grid = []
    for g, rs in groups.items():
        have = {jfloor(r.get("floor")) for r in rs} - {None}
        grid.append({"workspace": ws, "equipment": g, "floors_in_building": len(storeys),
                     "floors_with_equipment": len(have & storeys), "empty_floors": len(storeys - have),
                     "empty_%": round(100 * len(storeys - have) / max(1, len(storeys)), 1)})
    out["empty_floor_type_share"] = round(sum(r["empty_floors"] for r in grid) / max(1, sum(r["floors_in_building"] for r in grid)), 3)
    out["storeys"] = len(storeys)
    del floors_by_cat
    return out, comp, grid


def profile_graph(ws, session):
    one = lambda q: session.run(q, ws=ws).single()  # noqa: E731
    n = one("MATCH (n {workspace_id:$ws}) RETURN count(n) AS c")["c"]
    rels = session.run("MATCH (a {workspace_id:$ws})-[r]->(b) RETURN type(r) AS t, count(*) AS c ORDER BY c DESC", ws=ws).data()
    e = sum(r["c"] for r in rels)
    multi_parent = one("MATCH (n {workspace_id:$ws}) WHERE COUNT { (n)<--() } > 1 RETURN count(n) AS c")["c"]
    no_parent = one("MATCH (n {workspace_id:$ws}) WHERE NOT (n)<--() RETURN count(n) AS c")["c"]
    deg = one("MATCH (n {workspace_id:$ws}) WITH COUNT { (n)--() } AS d RETURN avg(d) AS avg, max(d) AS mx, "
              "percentileCont(d, 0.5) AS med")
    leaves = one("MATCH (n {workspace_id:$ws}) WHERE NOT (n)-->() RETURN count(n) AS c")["c"]
    depth = one("MATCH p=(r {workspace_id:$ws})-[*]->(x) WHERE NOT ()-->(r) RETURN max(length(p)) AS d")["d"]
    labels = session.run("MATCH (n {workspace_id:$ws}) UNWIND labels(n) AS l WITH l WHERE l <> 'Asset' "
                         "RETURN l, count(*) AS c ORDER BY c DESC LIMIT 12", ws=ws).data()
    return {"nodes": n, "edges": e, "edge_types": {r["t"]: r["c"] for r in rels},
            "density": round(e / (n * (n - 1)), 8) if n > 1 else 0,
            "is_tree": e == n - 1 and multi_parent == 0 and no_parent == 1,
            "edges_minus_nodes_plus_1": e - n + 1, "nodes_with_>1_parent": multi_parent, "roots": no_parent,
            "leaves": leaves, "leaf_%": round(100 * leaves / n, 1), "max_depth": depth,
            "avg_degree": round(deg["avg"], 2), "median_degree": deg["med"], "max_degree": deg["mx"],
            "top_labels": {r["l"]: r["c"] for r in labels}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspaces", default=",".join(BUILDINGS))
    ap.add_argument("--no-neo4j", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    wss = args.workspaces.split(",")
    rng = random.Random(args.seed)
    prof, comp, grid = {}, [], []
    for ws in wss:
        p, c, g = profile_data(ws, rng)
        prof[ws] = {"data": p}
        comp += c
        grid += g
    if not args.no_neo4j:
        from dotenv import load_dotenv
        from neo4j import GraphDatabase
        load_dotenv(ENV_FILE)
        drv = GraphDatabase.driver(os.getenv("NEO4J_URI"), auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))
        with drv.session(default_access_mode="READ") as s:
            for ws in wss:
                prof[ws]["graph"] = profile_graph(ws, s)
        drv.close()
    out = RESULTS_DIR / f"data_profile_{date.today():%Y%m%d}"
    out.with_suffix(".json").write_text(json.dumps(prof, ensure_ascii=False, indent=1), encoding="utf-8")
    summary = []
    for ws, p in prof.items():
        r = {"workspace": ws, **{f"data.{k}": json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v for k, v in p["data"].items()}}
        for k, v in p.get("graph", {}).items():
            r[f"graph.{k}"] = json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v
        summary.append(r)
    with pd.ExcelWriter(out.with_suffix(".xlsx")) as w:
        pd.DataFrame(summary).T.to_excel(w, sheet_name="Summary", header=False)
        pd.DataFrame(comp).to_excel(w, sheet_name="Field completeness", index=False)
        pd.DataFrame(grid).to_excel(w, sheet_name="Empty floor x type", index=False)
    print(json.dumps(prof, ensure_ascii=False, indent=1))
    print("->", out.with_suffix(".xlsx"))


if __name__ == "__main__":
    main()
