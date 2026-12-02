"""
หลักฐานเฉลยของคำถามข้ามอาคาร: เฉลยแต่ละข้อมาจากแถวไหนใน Excel — ใช้ตรวจย้อนด้วยมือได้

  python -m qgen.evidence Data/QuestionSets/<ชุด>/questions.json
  -> evidence.xlsx ในโฟลเดอร์เดียวกัน
     Per building : ต่อข้อ ต่ออาคาร มีชั้นนี้ไหม / จำนวนเครื่อง / BTU รวม / แถวที่ BTU ว่าง
     Source rows  : แถวต้นทางทุกแถว (ไฟล์, sheet, เลขแถวใน Excel, รหัส, ชั้น, ยี่ห้อ, BTU)
     Check        : คำนวณเฉลยซ้ำจากแถวเหล่านี้ เทียบกับเฉลยในชุดคำถาม

อ่าน Excel เองเพื่อเก็บเลขแถว และใช้แค่ค่าตั้งต้นกับตัวแปลงชั้นจาก common.py
"""

import json
import sys
from pathlib import Path

import pandas as pd

from .common import BUILDINGS, canon_floor, num


def load_ac_rows(ws: str) -> pd.DataFrame:
    """แอร์ทุกแถวของอาคาร พร้อมเลขแถวจริงใน Excel (หัวตารางคือแถว 1)"""
    path = BUILDINGS[ws]["excel"]
    rows = []
    for sheet, link_col in (("AC_Split", "ACU"), ("AC_VRV", "Link unit")):
        df = pd.read_excel(path, sheet_name=sheet, dtype=str).fillna("")
        for i, r in df.iterrows():
            ac_id = str(r["รหัสแอร์"]).strip()
            if not ac_id:
                continue
            rows.append({"workspace": ws, "excel_file": str(Path(path).name), "sheet": sheet, "excel_row": i + 2,
                         "ac_id": ac_id, "floor_raw": str(r["ชั้น"]).strip(), "floor": canon_floor(r["ชั้น"]),
                         "brand": str(r["ยี่ห้อ"]).strip(), "btu": num(r["BTU"]), "link": str(r[link_col]).strip(),
                         "role": "outdoor" if ac_id.startswith("ACU") else "indoor"})
    return pd.DataFrame(rows)


def has_floor(ws: str, f: str, floors_cache: dict) -> bool:
    return f in floors_cache[ws]


def expected_from_rows(q: dict, per: dict) -> list | None:
    """คำนวณเฉลยจากตาราง per-building — None = ข้อนี้ไม่มีค่าให้เทียบ (ต้องปฏิเสธทั้งข้อ)"""
    t, p = q["provenance"]["template"], q["params"]
    if q["must_reject"]:  # ข้อปฏิเสธในคู่ใช้ template ของข้อที่ตอบได้ แต่ไม่มีเฉลยให้คำนวณ
        return None
    name = lambda w: BUILDINGS[w]["name"]  # noqa: E731
    have = {w: v for w, v in per.items() if v["floor_exists"]}
    if t == "x_most_floor":
        w = max(have, key=lambda k: have[k]["count"])
        return [name(w), have[w]["count"]]
    if t == "x_buildings_with_floor":
        return [name(w) for w in sorted(per) if per[w]["count"] > 0]
    if t == "x_total_brand":
        return [sum(v["btu_sum"] for v in per.values())]
    if t == "x_count_each":
        return [have[w]["count"] for w in sorted(have)]
    if t == "x_compare_two":
        a, b = p["buildings"]
        return [name(a if per[a]["count"] > per[b]["count"] else b), abs(per[a]["count"] - per[b]["count"])]
    if t == "x_highest_btu_floor":
        cand = {w: v for w, v in have.items() if v["count"] > 0}
        w = max(cand, key=lambda k: cand[k]["btu_sum"])
        return [name(w), cand[w]["btu_sum"]]
    return None


def same(a, b) -> bool:
    a, b = str(a).strip().lower().replace(",", ""), str(b).strip().lower().replace(",", "")
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


def main():
    path = Path(sys.argv[1])
    qs = json.loads(path.read_text(encoding="utf-8"))
    wss = sorted({w for q in qs for w in q["workspace_ids"]})
    ac = {w: load_ac_rows(w) for w in wss}
    # ชั้นของอาคาร: จาก load_excel เดิม เพื่อใช้นิยามเดียวกับตอนสร้างเฉลย
    from .common import load_excel
    floors = {w: load_excel(w)["floors"] for w in wss}
    per_rows, source_rows, checks = [], [], []
    for q in qs:
        p = q["params"]
        scope = p.get("buildings") or q["workspace_ids"]
        per = {}
        for w in scope:
            d = ac[w][ac[w]["role"] == "indoor"]
            if p.get("floor"):
                d = d[d["floor"] == p["floor"]]
            if p.get("brand"):
                d = d[d["brand"] == p["brand"]]
            exists = has_floor(w, p["floor"], floors) if p.get("floor") else True
            v = {"floor_exists": exists, "count": len(d), "btu_sum": int(d["btu"].sum()) if len(d) else 0,
                 "rows_missing_btu": int(d["btu"].isna().sum())}
            per[w] = v
            per_rows.append({"query_id": q["query_id"], "question": q["question"], "workspace": w,
                             "building": BUILDINGS[w]["name"], "floor_asked": p.get("floor", ""), "brand_asked": p.get("brand", ""), **v})
            for _, r in d.iterrows():
                source_rows.append({"query_id": q["query_id"], **{k: r[k] for k in
                                    ("workspace", "excel_file", "sheet", "excel_row", "ac_id", "floor_raw", "floor", "brand", "btu", "link", "role")}})
        vals = [i["value"] for i in q["items"] if i["kind"] == "answerable"]
        exp = expected_from_rows(q, per)
        if exp is None:
            ok = None
        elif q["list_answer"]:
            ok = sorted(map(str, vals)) == sorted(map(str, exp))
        else:
            ok = len(vals) == len(exp) and all(same(a, b) for a, b in zip(vals, exp))
        checks.append({"query_id": q["query_id"], "template": q["provenance"]["template"], "question": q["question"],
                       "must_reject": q["must_reject"], "answer_key": json.dumps(vals, ensure_ascii=False),
                       "recomputed_from_rows": json.dumps(exp, ensure_ascii=False, default=str),
                       "reject_reasons": "; ".join(i["reason"] for i in q["items"] if i["kind"] == "unanswerable"),
                       "match": ok})
    out = path.parent / "evidence.xlsx"
    with pd.ExcelWriter(out) as w:
        pd.DataFrame(checks).to_excel(w, sheet_name="Check", index=False)
        pd.DataFrame(per_rows).to_excel(w, sheet_name="Per building", index=False)
        pd.DataFrame(source_rows).to_excel(w, sheet_name="Source rows", index=False)
    bad = [c for c in checks if c["match"] is False]
    print(f"{len(qs)} ข้อ · ตรง {sum(c['match'] is True for c in checks)} · ไม่ตรง {len(bad)} · "
          f"ต้องปฏิเสธทั้งข้อ {sum(c['match'] is None for c in checks)} · แถวต้นทาง {len(source_rows)} -> {out}")
    for c in bad[:20]:
        print("  ไม่ตรง:", c["query_id"], c["template"], c["answer_key"], "|", c["recomputed_from_rows"])
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
