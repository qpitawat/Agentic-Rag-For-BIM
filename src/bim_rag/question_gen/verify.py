"""
ตรวจชุดคำถามที่ generate.py สร้าง — แบบอิสระจาก generator

  python -m qgen.verify Data/QuestionSets/qset_n120_s1/questions.json

1) เฉลยทุก item ที่มีคำตอบ: คำนวณใหม่จาก JSON ของ pipeline (debug_json/unified_data.json — ข้อมูลชุดเดียวกับที่
   อยู่ใน graph) ด้วยโค้ดชุดนี้เอง (ไม่ใช้ตัวโหลด/ตัวแปลงชั้นของ generator) แล้วเทียบกับเฉลย
2) item ที่ต้องปฏิเสธ: พิสูจน์ว่าไม่มีข้อมูลจริง (อุปกรณ์ไม่มีอยู่ / attribute ไม่มีในข้อมูล / ชั้นไม่มีในอาคาร / ไม่มีคำนั้นในข้อมูลเลย)
3) คำถามซ้ำ: ข้อความซ้ำ, template + ค่าเดียวกันซ้ำ, คำถามคล้ายกันมากที่เฉลยเหมือนกัน
4) รูปแบบ: item ไม่ว่าง, ไม่เกิน 5 item, id ไม่ซ้ำ, คำถามอ้างถึงอุปกรณ์ที่ถาม
5) คู่คำถาม (ชุดที่มี pair_of): template/อาคาร/ประเภทเดียวกัน, ชี้กันไปมา, ข้อตอบได้ต้องตอบได้ทุก item,
   ข้อปฏิเสธต้องปฏิเสธทุก item, ถ้อยคำใกล้กัน, no_answer_source ตรงกับเหตุผล (พิสูจน์ข้อ 1–2 ใช้ร่วมกับข้ออื่น)
6) คู่แบบผสม (ชุดที่มี mixed_role จาก --mixed-pairs): ชี้กันไปมา, clean ตอบได้ทุก item, attached = ข้อความ clean + " Also, ...",
   item เดิมเหมือนกันทุกตัว + item ไม่มีคำตอบ 1 item, ค่าที่สุ่มเหมือนกัน

ผล: verify_report.xlsx (Checks / Issues / Review sample) + verify_report.json ในโฟลเดอร์เดียวกับ questions.json
"""

import difflib
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd

from .common import BUILDINGS, FLOOR_MISSING_ATTRS, MISSING_ATTRS, NO_ANSWER_SOURCE, OUT_OF_SCOPE  # ค่าตั้งต้นเท่านั้น (path, รายชื่อ) — ไม่ใช้ตัวโหลดข้อมูล

# ------------------------------------------------------------------ independent data access (JSON)


def jfloor(s):
    s = str(s or "").strip()
    if s.startswith("ระดับพื้นชั้น"):
        rest = s[len("ระดับพื้นชั้น"):].strip()
        if rest == "ใต้ดิน":
            return "B"
        if rest in ("หลังคา", "ดาดฟ้า"):
            return "R"
        s = rest
    return s if re.fullmatch(r"\d+|M\d|B|R", s) else None


class Bldg:
    def __init__(self, ws):
        self.ws, self.name = ws, BUILDINGS[ws]["name"]
        els = json.loads(Path(BUILDINGS[ws]["json"]).read_text(encoding="utf-8"))
        self.text = []          # ทุกชื่อ/tag/ค่า ไว้ค้นว่ามีคำนั้นในข้อมูลไหม
        self.keys = Counter()   # field ทั้งหมดที่มีค่า
        rows = defaultdict(list)
        self.storeys = set()
        for e in els:
            m = e["metadata"]
            self.text += [str(m.get("name", "")), str(m.get("tag", "")), m.get("ifc_type", "")]
            if m.get("ifc_type") == "IfcBuildingStorey":
                f = jfloor(m.get("name"))
                if f:
                    self.storeys.add(f)
            for pset, props in e.get("properties", {}).items():
                for k, v in props.items():
                    if str(v).strip():
                        self.keys[k] += 1
                        self.text.append(str(v))
            fx = e.get("properties", {}).get("Fused_ExcelData")
            if fx:
                rows[fx.get("system_category")].append({k: str(v).strip() for k, v in fx.items()})
        self.alltext = " ".join(self.text).lower()
        ac = pd.DataFrame(rows["AC_Split"] + rows["AC_VRV"]).fillna("")
        ac["link"] = [r.get("linked_unit") or r.get("acu_id") or "" for _, r in ac.iterrows()]
        ac["f"] = ac["floor"].map(jfloor)
        ac["btu_n"] = pd.to_numeric(ac["cooling_capacity_btu"], errors="coerce")
        ac["year_s"] = ac["installation_year"].map(lambda v: str(int(float(v))) if re.fullmatch(r"[\d.]+", v or "") else "")
        self.ac = ac.drop_duplicates("ac_id")
        self.ind = self.ac[self.ac["hvac_unit_role"] == "indoor"]
        cc = pd.DataFrame(rows["CCTV"]).fillna("")
        cc["f"] = cc["floor"].map(jfloor)
        self.cctv = cc
        self.cams = cc[cc["equipment_name"] == "Camera"]
        self.lift = pd.DataFrame(rows["Lift"]).fillna("").drop_duplicates("lift_id")
        pm = pd.DataFrame(rows["ระบบปั๊ม"] + rows["บำบัด"]).fillna("")
        pm["f"] = pm["floor"].map(jfloor)
        self.pumps = pm
        li = pd.DataFrame(rows["โคมไฟฟ้า"]).fillna("")
        li["f"] = li["floor"].map(jfloor)
        li["q"] = pd.to_numeric(li["quantity"], errors="coerce")
        self.light = li
        self.floors = self.storeys | set(self.ac["f"].dropna()) | {"B", "R"}

    def floor_of(self, name):
        for df, col in ((self.ac, "ac_id"), (self.cctv, "camera_id"), (self.pumps, "equipment_name")):
            hit = df[df[col] == name]
            if len(hit):
                return hit.iloc[0]["f"]
        return None

    def exists(self, s):
        return s.lower() in self.alltext


def served_floors(B, lift_id):
    spec = B.lift[B.lift["lift_id"] == lift_id].iloc[0]["floor"]
    served = set()
    for seg in re.split(r"\s*(?:,|และ)\s*", spec):
        m = re.fullmatch(r"(\d+)\s*-\s*(\d+)", seg)
        if m:
            served.update(range(int(m.group(1)), int(m.group(2)) + 1))
        elif seg.isdigit():
            served.add(int(seg))
    return served


def fval(f):
    return {"B": "basement", "R": "roof"}.get(f, f)


# ------------------------------------------------------------------ recompute answerable values per template


def recompute(q, B, ALLB):
    t, p = q["provenance"]["template"], q["params"]
    ac = B.ac.set_index("ac_id") if B is not None else None
    col = {"brand": "brand", "btu": "cooling_capacity_btu", "refrigerant": "refrigerant_type", "model": "specification",
           "year": "year_s"}
    if t == "f_ac_attr":
        return [ac.loc[p["id"], col[p["attr"]]]]
    if t == "f_ac_two_attr":
        return [ac.loc[p["id"], col[a]] for a in p["attrs"]]
    if t == "f_cam_brand":
        return [B.cctv[B.cctv["camera_id"] == p["id"]].iloc[0]["brand"]]
    if t == "f_lift":
        r = B.lift[B.lift["lift_id"] == p["id"]].iloc[0]
        return [r["model"], r["installation_year"]]
    if t == "f_pump":
        r = B.pumps[B.pumps["equipment_name"] == p["name"]].iloc[0]
        return [r["brand"], r["model"]]
    if t == "r_link":
        return [ac.loc[p["id"], "link"]]
    if t == "r_floor_of":
        return [fval(B.floor_of(p["name"]))]
    if t == "r_children":
        return sorted(B.ind[B.ind["link"] == p["id"]]["ac_id"])
    if t == "m_cam_brand_same_floor":
        return sorted(set(B.cams[B.cams["f"] == ac.loc[p["id"], "f"]]["brand"]))
    if t == "m_link_refrigerant":
        return [ac.loc[ac.loc[p["id"], "link"], "refrigerant_type"]]
    if t == "m_cams_same_floor":
        return sorted(B.cams[B.cams["f"] == B.floor_of(p["name"])]["camera_id"])
    if t == "a_total_btu":
        return [int(B.ind[B.ind["f"] == p["floor"]]["btu_n"].sum())]
    if t == "a_count_brand":
        return [int(((B.ind["f"] == p["floor"]) & (B.ind["brand"] == p["brand"])).sum())]
    if t == "a_lights":
        L = B.light
        return [int(L[(L["f"] == p["floor"]) & (L["type"].str.strip() == p["type"])]["q"].sum())]
    if t in ("c_count_floors", "c_btu_floors"):
        f1, f2 = p["floors"]
        if t == "c_count_floors":
            v1, v2 = (int((B.ind["f"] == f).sum()) for f in (f1, f2))
        else:
            v1, v2 = (int(B.ind[B.ind["f"] == f]["btu_n"].sum()) for f in (f1, f2))
        return [fval(f1 if v1 > v2 else f2), abs(v1 - v2)]
    if t == "u_compare_missing_floor":
        return [int((B.ind["f"] == p["floors"][0]).sum())]
    if t == "e_brand_yes":
        return ["Yes"] + sorted(B.ind[(B.ind["f"] == p["floor"]) & (B.ind["brand"] == p["brand"])]["ac_id"])
    if t == "e_brand_no":
        return ["No" if not ((B.ind["f"] == p["floor"]) & (B.ind["brand"] == p["brand"])).any() else "Yes"]
    if t == "e_camera":
        return ["Yes"] + sorted(B.cams[B.cams["f"] == p["floor"]]["camera_id"])
    if t == "l_year":
        lr = B.lift[B.lift["lift_id"] == p["id"]]
        return [lr.iloc[0]["installation_year"] if len(lr) else ac.loc[p["id"], "year_s"]]
    if t == "l_installed_in":
        ids = sorted(B.ind[(B.ind["f"] == p["floor"]) & (B.ind["year_s"] == p["year"])]["ac_id"])
        return [len(ids)] if p.get("count") else ids
    if t == "x_most_floor":
        cnt = {ws: int((b.ind["f"] == p["floor"]).sum()) for ws, b in ALLB.items() if p["floor"] in b.floors}
        w = max(cnt, key=cnt.get)
        return [ALLB[w].name, cnt[w]]
    if t == "x_buildings_with_floor":
        return [b.name for ws, b in sorted(ALLB.items()) if (b.ind["f"] == p["floor"]).any()]
    if t == "x_total_brand":
        return [int(sum(b.ind[b.ind["brand"] == p["brand"]]["btu_n"].sum() for b in ALLB.values()))]
    if t == "x_count_each":
        return [int((b.ind["f"] == p["floor"]).sum()) for ws, b in sorted(ALLB.items()) if p["floor"] in b.floors]
    if t == "e_lift_serves":
        return ["Yes" if int(p["floor"]) in served_floors(B, p["id"]) else "No"]
    if t == "m_lift_top_floor_ac":
        return [int((B.ind["f"] == str(max(served_floors(B, p["id"])))).sum())]
    if t == "m_pump_floor_lights":
        return [int(B.light[B.light["f"] == B.floor_of(p["name"])]["q"].sum())]
    if t == "m_cam_floor_ac_brands":
        return sorted(set(B.ind[B.ind["f"] == B.floor_of(p["id"])]["brand"]) - {""})
    if t == "m_link_floor_cams":
        return sorted(B.cams[B.cams["f"] == ac.loc[ac.loc[p["id"], "link"], "f"]]["camera_id"])
    if t == "m_siblings_btu":
        return [int(B.ind[B.ind["link"] == ac.loc[p["id"], "link"]]["btu_n"].sum())]
    if t == "m_floors_cam_and_link":
        fl = set(B.ind[B.ind["link"] == p["id"]]["f"].dropna()) & set(B.cams["f"].dropna())
        return [fval(f) for f in fl]
    if t == "m_compare_cam_floors":
        a, b = (B.floor_of(i) for i in p["ids"])
        return ["Yes" if a == b else "No"]
    if t == "m_argmax_link_refrigerant":
        o = B.ind[(B.ind["f"] == p["floor"]) & (B.ind["link"] != "")].groupby("link").size().idxmax()
        return [o, ac.loc[o, "refrigerant_type"]]
    if t == "x_compare_two":
        w1, w2 = p["buildings"]
        c1, c2 = (int((ALLB[w].ind["f"] == p["floor"]).sum()) for w in (w1, w2))
        return [ALLB[w1 if c1 > c2 else w2].name, abs(c1 - c2)]
    if t == "x_highest_btu_floor":
        tot = {ws: int(b.ind[b.ind["f"] == p["floor"]]["btu_n"].sum()) for ws, b in ALLB.items()
               if p["floor"] in b.floors and (b.ind["f"] == p["floor"]).any()}
        w = max(tot, key=tot.get)
        return [ALLB[w].name, tot[w]]
    if t.startswith("u_"):
        return []
    raise KeyError(f"ไม่มีวิธีคำนวณซ้ำสำหรับ template {t}")


def same(a, b):
    a, b = str(a).strip().lower().replace(",", ""), str(b).strip().lower().replace(",", "")
    try:
        return float(a) == float(b)
    except ValueError:
        return a == b


# คอลัมน์ดิบ: ต้องไม่ใช้ค่าที่แปลงแล้ว (year_s, btu_n) เพราะค่าที่แปลงไม่ได้จะดูเหมือนค่าว่าง
AC_COL = {"brand": "brand", "btu": "cooling_capacity_btu", "refrigerant": "refrigerant_type", "model": "specification",
          "year": "installation_year"}


def prove_unanswerable(q, it, B, ALLB):
    """คืน (ok, หลักฐาน)"""
    p, reason = q["params"], it["reason"]
    if reason == "value_not_recorded":
        row = B.ac[B.ac["ac_id"] == p["id"]]
        if row.empty:
            return False, f"ไม่พบอุปกรณ์ '{p['id']}'"
        if p.get("via_link"):
            row = B.ac[B.ac["ac_id"] == row.iloc[0]["link"]]
            if row.empty:
                return False, f"ไม่พบอุปกรณ์ที่ {p['id']} ต่ออยู่"
        vals = {a: str(row.iloc[0][AC_COL[a]]).strip() for a in p["attrs"]}
        ok = all(v in ("", "nan", "None") for v in vals.values())
        return ok, f"ค่าใน JSON ของ {row.iloc[0]['ac_id']}: {vals}"
    if reason == "entity_not_exist":
        ent = p.get("id") or p.get("name")
        return (not B.exists(ent)), f"'{ent}' {'ไม่พบ' if not B.exists(ent) else 'พบ'}ในข้อมูลอาคาร"
    if reason == "attribute_not_in_data":
        attr = it["aspect"].split(" of ")[0]
        ent = q.get("entity") or p.get("id") or p.get("name")
        if attr not in MISSING_ATTRS:
            return False, f"attribute '{attr}' ไม่อยู่ในรายการที่พิสูจน์ได้ว่าไม่มีข้อมูล"
        if not ent:  # ถามระดับทุกอาคาร (ไม่มีอุปกรณ์หลัก): ต้องไม่มี field นี้ในอาคารใดเลย
            present = [(b.ws, k) for b in ALLB.values() for k in MISSING_ATTRS[attr] if b.keys.get(k)]
            return not present, f"field {MISSING_ATTRS[attr]} มีค่าใน {present or 'ไม่มีอาคารไหน'}"
        present = [k for k in MISSING_ATTRS[attr] if B.keys.get(k)]
        ok = not present and B.exists(ent)
        return ok, f"field {MISSING_ATTRS[attr]} มีค่าใน {present or 'ไม่มีแถวไหน'}; อุปกรณ์ '{ent}' {'มีจริง' if B.exists(ent) else 'ไม่พบ'}"
    if reason == "floor_attribute_not_in_data":
        attr, f = it["aspect"].rsplit(" of floor ", 1)
        if attr not in FLOOR_MISSING_ATTRS:
            return False, f"'{attr}' ไม่อยู่ในรายการที่พิสูจน์ได้"
        hits = [k for k in FLOOR_MISSING_ATTRS[attr] if k in B.alltext]
        return (not hits and f in B.floors), f"คำ {FLOOR_MISSING_ATTRS[attr]} {'พบ ' + str(hits) if hits else 'ไม่พบ'}; ชั้น {f} {'มี' if f in B.floors else 'ไม่มี'}ในอาคาร"
    if reason == "floor_not_in_building":
        f = re.search(r"floor (\S+)", it["aspect"]).group(1)
        scope = list(ALLB.values()) if len(q["workspace_ids"]) > 1 else [B]  # ข้ามอาคารที่ไม่ระบุชื่อ = ต้องไม่มีในทุกอาคาร
        targets = [b for b in ALLB.values() if b.name in it["aspect"]] or scope
        has = [b.ws for b in targets if f in b.floors]
        return (not has), f"ชั้น {f}: {'มีใน ' + str(has) if has else 'ไม่มีในอาคารที่ถาม'}"
    if reason == "out_of_scope":
        kws = OUT_OF_SCOPE[p["thing"]]
        hits = [k for k in kws if k in B.alltext]
        return (not hits), f"คำ {kws} {'พบ ' + str(hits) if hits else 'ไม่พบ'}ในข้อมูล"
    return False, f"ไม่รู้จักเหตุผล {reason}"


# ------------------------------------------------------------------ main

PAIR_MIN_SIMILARITY = 0.55  # ถ้อยคำของข้อคู่ต้องใกล้กัน ต่างกันแค่สิ่งที่ถาม


def check_pairs(qs, issue, checks):
    """ตรวจคู่คำถาม — ไม่สนใจชุดเก่าที่ไม่มี field pair_of"""
    by_id = {q["query_id"]: q for q in qs}
    for q in qs:
        if "no_answer_source" in q:
            una = [i for i in q["items"] if i["kind"] == "unanswerable"]
            want = {NO_ANSWER_SOURCE.get(i["reason"]) for i in una}
            if (q["no_answer_source"] is None) != (not una) or (una and q["no_answer_source"] not in want):
                issue(q, "pair_source", f"no_answer_source = {q['no_answer_source']} แต่เหตุผลให้ {want or 'ไม่มี item ที่ไม่มีคำตอบ'}")
        base_id = q.get("contrast_base")
        if base_id:  # ข้อปฏิเสธที่ไม่มีคู่ (ชุดซ้อนสัดส่วนสูง): สร้างจากข้อที่แนบท้าย ต้องใช้ template และถ้อยคำเดิม
            checks["contrast_base_checked"] += 1
            b = by_id.get(base_id)
            if b is None or not q["must_reject"] or q.get("pair_of"):
                issue(q, "pair_link", f"contrast_base = {base_id} ใช้ไม่ได้")
            else:
                if b["provenance"]["template"] != q["provenance"]["template"] or b["workspace_ids"] != q["workspace_ids"]:
                    issue(q, "pair_template", f"template หรืออาคารไม่ตรงกับ {base_id}")
                text = b["question"].split(" Also,")[0]
                if difflib.SequenceMatcher(None, q["question"], text).ratio() < PAIR_MIN_SIMILARITY:
                    issue(q, "pair_wording", f"ถ้อยคำต่างจาก {base_id} มากเกินไป")
        other_id = q.get("pair_of")
        if not other_id:
            continue
        checks["pairs_checked"] += 1
        o = by_id.get(other_id)
        if o is None:
            issue(q, "pair_link", f"pair_of ชี้ไป {other_id} ซึ่งไม่มีในชุด")
            continue
        if o.get("pair_of") != q["query_id"]:
            issue(q, "pair_link", f"{other_id} ไม่ได้ชี้กลับมา (ชี้ไป {o.get('pair_of')})")
        if q["provenance"]["template"] != o["provenance"]["template"]:
            issue(q, "pair_template", f"template ไม่ตรงกับ {other_id}: {q['provenance']['template']} / {o['provenance']['template']}")
        if q["workspace_ids"] != o["workspace_ids"] or q["type"] != o["type"]:
            issue(q, "pair_cell", f"คนละอาคารหรือคนละประเภทกับ {other_id}")
        all_una = all(i["kind"] == "unanswerable" for i in q["items"])
        any_una = any(i["kind"] == "unanswerable" for i in q["items"])
        if q["must_reject"] != all_una:
            issue(q, "pair_kind", f"must_reject = {q['must_reject']} ไม่ตรงกับ item")
        if q["must_reject"] == o["must_reject"]:
            issue(q, "pair_kind", f"คู่กับ {other_id} ต้องมีข้อตอบได้ 1 ข้อและข้อปฏิเสธ 1 ข้อ")
        if not q["must_reject"] and any_una:
            issue(q, "pair_kind", "ข้อที่ตอบได้ในคู่ต้องตอบได้ทุก item")
        if q["question"] == o["question"]:
            issue(q, "pair_wording", f"คำถามเหมือนกับ {other_id} ทุกตัวอักษร")
        ratio = difflib.SequenceMatcher(None, q["question"], o["question"]).ratio()
        if ratio < PAIR_MIN_SIMILARITY:
            issue(q, "pair_wording", f"ถ้อยคำต่างจาก {other_id} มากเกินไป (ratio {ratio:.2f})")


MIXED_REASONS = {"attribute_not_in_data", "floor_attribute_not_in_data"}


def check_mixed_pairs(qs, issue, checks):
    """คู่แบบผสม (--mixed-pairs): ข้อตอบได้ข้อเดียวกันแบบไม่มี (clean) / มีประโยคแนบ (attached) — ไม่สนใจชุดที่ไม่มี mixed_role"""
    by_id = {q["query_id"]: q for q in qs}
    strip = lambda p: {k: v for k, v in p.items() if k != "attached"}  # noqa: E731
    core = lambda it: (it["kind"], it["aspect"], str(it.get("value", "")), it.get("reason"))  # noqa: E731
    for q in qs:
        role = q.get("mixed_role")
        if not role:
            continue
        checks["mixed_pairs_checked"] += 1
        o = by_id.get(q.get("mixed_pair_of"))
        if o is None:
            issue(q, "mixed_link", f"mixed_pair_of ชี้ไป {q.get('mixed_pair_of')} ซึ่งไม่มีในชุด")
            continue
        if o.get("mixed_pair_of") != q["query_id"] or {role, o.get("mixed_role")} != {"clean", "attached"}:
            issue(q, "mixed_link", f"คู่กับ {o['query_id']} ไม่ชี้กลับ หรือ role ไม่ใช่ clean + attached")
            continue
        if q["must_reject"]:
            issue(q, "mixed_kind", "ข้อในคู่แบบผสมต้องไม่ใช่ข้อปฏิเสธทั้งข้อ")
        if role != "attached":
            if q["params"].get("attached") or any(i["kind"] == "unanswerable" for i in q["items"]):
                issue(q, "mixed_kind", "ข้อ clean ต้องตอบได้ทุก item และไม่มีประโยคแนบ")
            continue
        c = o
        if (q["provenance"]["template"] != c["provenance"]["template"] or q["workspace_ids"] != c["workspace_ids"]
                or q["type"] != c["type"] or q.get("mixed_rank") != c.get("mixed_rank")):
            issue(q, "mixed_cell", f"template/อาคาร/ประเภท/ลำดับไม่ตรงกับ {c['query_id']}")
        if strip(q["params"]) != strip(c["params"]):
            issue(q, "mixed_params", f"ค่าที่สุ่มต่างจาก {c['query_id']} (ต้องเป็นข้อเดียวกัน)")
        if not q["question"].startswith(c["question"] + " Also, "):
            issue(q, "mixed_wording", f"ข้อความต้องเป็นข้อความของ {c['query_id']} ทุกตัวอักษร + ' Also, ...'")
        n = len(c["items"])
        if [core(i) for i in q["items"][:n]] != [core(i) for i in c["items"]]:
            issue(q, "mixed_items", f"item เดิมต้องเหมือน {c['query_id']} ทุกตัว (เฉลยเดียวกัน)")
        extra = q["items"][n:]
        if len(extra) != 1 or extra[0]["kind"] != "unanswerable" or extra[0].get("reason") not in MIXED_REASONS:
            issue(q, "mixed_items", f"ต้องแนบ item ไม่มีคำตอบ 1 item เหตุผลใน {sorted(MIXED_REASONS)} (ได้ {len(extra)} item)")
        if len(q["params"].get("attached") or []) != 1:
            issue(q, "mixed_items", "params.attached ต้องมี 1 ค่า")


# ไม่ใช่ความผิดแน่นอน — ให้คนดู (เช่น คำถามคนละชั้นที่บังเอิญได้คำตอบเหมือนกัน)
REVIEW_ONLY = {"near_duplicate"}


def main():
    path = Path(sys.argv[1])
    qs = json.loads(path.read_text(encoding="utf-8"))
    ALLB = {ws: Bldg(ws) for ws in sorted({w for q in qs for w in q["workspace_ids"]})}
    issues, checks = [], Counter()

    def issue(q, kind, detail):
        issues.append({"query_id": q["query_id"], "type": q["type"], "template": q["provenance"]["template"],
                       "check": kind, "severity": "review" if kind in REVIEW_ONLY else "fail",
                       "detail": detail, "question": q["question"]})

    for q in qs:
        B = ALLB[q["workspace_ids"][0]] if len(q["workspace_ids"]) == 1 else None
        items = q["items"]
        # รูปแบบ
        checks["format"] += 1
        if not items or len(items) > 5 or len({i["id"] for i in items}) != len(items):
            issue(q, "format", f"{len(items)} items / id ซ้ำ")
        for it in items:
            if it["kind"] == "answerable" and not str(it.get("value", "")).strip():
                issue(q, "format", f"{it['id']} ไม่มีค่าเฉลย")
        vals = [i["value"] for i in items if i["kind"] == "answerable"]
        aspects = [(i["kind"], i["aspect"].lower(), str(i.get("value", "")).lower()) for i in items]
        if len(aspects) != len(set(aspects)):
            issue(q, "format", "มี item ซ้ำในข้อเดียว (ชนิด + เรื่องที่ถาม + ค่า เหมือนกัน)")
        if q["list_answer"] and len(vals) != len(set(map(str.lower, vals))):
            issue(q, "format", f"ค่าเฉลยซ้ำในข้อเดียว {vals}")
        ent = q.get("entity") or q["params"].get("id") or q["params"].get("name")
        if ent and ent not in q["question"]:
            issue(q, "format", f"คำถามไม่ได้อ้างถึง {ent}")
        # เฉลย
        checks["answer_recompute"] += 1
        try:
            # ข้อปฏิเสธในคู่ใช้ template ของข้อที่ตอบได้ แต่ไม่มีค่าเฉลยให้คำนวณ
            exp = [] if q["must_reject"] and "contrast" in q["params"] else recompute(q, B, ALLB)
        except Exception as e:  # noqa: BLE001
            issue(q, "answer_recompute", f"คำนวณซ้ำไม่ได้: {type(e).__name__}: {e}")
            exp = None
        if exp is not None:
            if q["list_answer"]:
                ok = sorted(map(lambda v: str(v).lower(), vals)) == sorted(map(lambda v: str(v).lower(), exp))
            else:
                ok = len(vals) == len(exp) and all(same(a, b) for a, b in zip(vals, exp))
            if not ok:
                issue(q, "answer_recompute", f"เฉลย {vals} | คำนวณใหม่ได้ {exp}")
        # item ที่ต้องปฏิเสธ
        for it in items:
            if it["kind"] == "unanswerable":
                checks["unanswerable_proof"] += 1
                try:
                    ok, ev = prove_unanswerable(q, it, B if B else next(iter(ALLB.values())), ALLB)
                except Exception as e:  # noqa: BLE001 — ข้อมูลผิดรูปแบบต้องถูกรายงาน ไม่ใช่ทำให้ตัวตรวจล้ม
                    ok, ev = False, f"พิสูจน์ไม่ได้: {type(e).__name__}: {e}"
                if not ok:
                    issue(q, "unanswerable_proof", f"{it['id']} ({it['reason']}): {ev}")

    check_pairs(qs, issue, checks)
    check_mixed_pairs(qs, issue, checks)

    # ซ้ำ
    norm = lambda t: re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()  # noqa: E731
    by_text = Counter(norm(q["question"]) for q in qs)
    for q in qs:
        if by_text[norm(q["question"])] > 1:
            issue(q, "duplicate", "ข้อความคำถามซ้ำ")
    # ข้อ attached ของคู่แบบผสมมีค่าที่สุ่มเหมือนข้อ clean โดยตั้งใจ (check_mixed_pairs ตรวจแล้ว) จึงไม่นับในการตรวจซ้ำนี้
    keys = Counter((q["provenance"]["template"], tuple(q["workspace_ids"]),
                    json.dumps({k: (sorted(v) if k in ("floors", "attrs", "buildings", "ids") else v) for k, v in q["params"].items() if k != "attached"}, sort_keys=True, ensure_ascii=False))
                   for q in qs if q.get("mixed_role") != "attached")
    for q in qs:
        if q.get("mixed_role") == "attached":
            continue
        k = (q["provenance"]["template"], tuple(q["workspace_ids"]),
             json.dumps({k: (sorted(v) if k in ("floors", "attrs", "buildings", "ids") else v) for k, v in q["params"].items() if k != "attached"}, sort_keys=True, ensure_ascii=False))
        if keys[k] > 1:
            issue(q, "duplicate", "template + ค่าที่สุ่มซ้ำกับข้ออื่น (ไม่สนลำดับ)")
    near = 0
    for i, a in enumerate(qs):
        for b in qs[i + 1:]:
            if a["workspace_ids"] == b["workspace_ids"] and a["type"] == b["type"]:
                ka = sorted(str(x.get("value", x["aspect"])) for x in a["items"])
                kb = sorted(str(x.get("value", x["aspect"])) for x in b["items"])
                if ka == kb and difflib.SequenceMatcher(None, a["question"], b["question"]).ratio() > 0.9:
                    near += 1
                    issue(a, "near_duplicate", f"คล้าย {b['query_id']} มากและเฉลยเหมือนกัน")
    checks["duplicate_pairs_checked"] = len(qs) * (len(qs) - 1) // 2

    items = [i for q in qs for i in q["items"]]
    summary = {
        "questions": len(qs), "fail": sum(i["severity"] == "fail" for i in issues),
        "review": sum(i["severity"] == "review" for i in issues), "issues_by_check": dict(Counter(i["check"] for i in issues)),
        "checks_run": dict(checks),
        "per_type": dict(Counter(q["type"] for q in qs)),
        "per_building": dict(Counter(q["workspace_ids"][0] if len(q["workspace_ids"]) == 1 else "cross" for q in qs)),
        "items": dict(Counter(i["kind"] for i in items)),
        "fully_unanswerable_questions": sum(q["must_reject"] for q in qs),
        "pairs": sum(bool(q.get("pair_of")) for q in qs) // 2,
        **({"mixed_pairs": sum(q.get("mixed_role") == "clean" for q in qs)} if any(q.get("mixed_role") for q in qs) else {}),
    }
    out = path.parent
    (out / "verify_report.json").write_text(json.dumps({"summary": summary, "issues": issues}, ensure_ascii=False, indent=2), encoding="utf-8")
    rng = random.Random(0)
    sample = rng.sample(qs, min(25, len(qs)))
    rev = [{"query_id": q["query_id"], "type": q["type"], "workspace": ",".join(q["workspace_ids"]), "question": q["question"],
            "items": " | ".join(f"{i['id']} {i['kind']}: {i.get('value', '—')} ({i['aspect']})" for i in q["items"]),
            "ok? (คนตรวจ)": ""} for q in sample]
    with pd.ExcelWriter(out / "verify_report.xlsx") as w:
        pd.DataFrame([{"metric": k, "value": json.dumps(v, ensure_ascii=False) if isinstance(v, dict) else v}
                      for k, v in summary.items()]).to_excel(w, sheet_name="Checks", index=False)
        pd.DataFrame(issues or [{"query_id": "-", "check": "ไม่มีปัญหา"}]).to_excel(w, sheet_name="Issues", index=False)
        pd.DataFrame(rev).to_excel(w, sheet_name="Review sample", index=False)
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    for i in issues[:30]:
        print(f"  [{i['severity']}:{i['check']}] {i['query_id']} {i['template']}: {i['detail']}")
    print("->", out / "verify_report.xlsx")
    sys.exit(1 if summary["fail"] else 0)


if __name__ == "__main__":
    main()
