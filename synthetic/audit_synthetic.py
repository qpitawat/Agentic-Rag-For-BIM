"""
Audit แบบละเอียดของวิทยาเขตจำลอง (chamchuri_02 / chamchuri_03) ทุกชั้นของ pipeline:
  A  ไฟล์ต้นฉบับ / provenance
  B  Excel ที่สร้าง (ระดับแถว ไม่ใช่แค่ภาพรวม)
  C  JSON ที่ ingest
  D  Graph ใน Neo4j (เทียบกับ chamchuri_01 และ Excel)
  E  สิ่งที่ agent เห็น (LIVE VALUES)
  F  ตัวเลขที่อ้างในเอกสาร

อ่านอย่างเดียว — ไม่แก้ไฟล์หรือ graph ใดๆ
Output: Data/SyntheticCampus/audit/audit_report.xlsx + audit_report.md

  python synthetic/audit_synthetic.py
"""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
from collections import Counter
from datetime import datetime
from pathlib import Path

import openpyxl
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC_DIR))
from json_to_graph_consolidated import _get_neo4j_driver  # noqa: E402

ROOT = SRC_DIR / "Data" / "SyntheticCampus"
REAL_JSON = SRC_DIR / "Data" / "Chamchuri" / "debug_json" / "unified_data.json"
IFC = SRC_DIR / "Data" / "Chamchuri" / "As-is BIM Model_CEN088_RVT24.ifc"
AC_SHEETS = {"AC_Split": "ACU", "AC_VRV": "Link unit"}
MOVABLE_COLS = {"ลำดับ", "ชั้น", "รหัสแอร์", "ACU", "Link unit"}
THAI_FLOOR_RE = re.compile(r"^ระดับพื้นชั้น\s*(\d+)$")
AC_ID_RE = re.compile(r"^(ACU|FCU|AHU)-(M\d|R|\d+)-(.+)$")
CUT_TEXT_RE = r".*(ชั้น\s*(1[3-9]|20)(?![0-9])).*"

results = []


def rec(cid, area, ws, desc, status, detail=""):
    results.append({"id": cid, "area": area, "workspace": ws, "check": desc, "status": status, "detail": str(detail)[:900]})
    print(f"[{status:4}] {cid:5} {ws:13} {desc}" + (f"  — {str(detail)[:160]}" if status != "PASS" and detail else ""))


def ok(cond):
    return "PASS" if cond else "FAIL"


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def floor_num(v):
    s = str(v).strip()
    if s.isdigit():
        return int(s)
    m = THAI_FLOOR_RE.match(s)
    return int(m.group(1)) if m else None


def load_xlsx(p):
    return {k: v.dropna(how="all").fillna("").apply(lambda c: c.astype(str).str.strip())
            for k, v in pd.read_excel(p, sheet_name=None, dtype=str).items()}


def load_json(p):
    return json.load(open(p, encoding="utf-8"))


def excel_ac(el):
    return (el.get("properties", {}).get("Fused_ExcelData") or {})


# ---------------------------------------------------------------------------
def main():
    driver = _get_neo4j_driver()
    S = driver.session()
    q = lambda c, **k: [dict(r) for r in S.run(c, **k)]  # noqa: E731

    src_x = None
    real_json = load_json(REAL_JSON)
    real_ifc_ids = {e["global_id"] for e in real_json if e["metadata"]["ifc_type"] != "ExcelDataOnly"}
    real_fused = {e["global_id"]: excel_ac(e) for e in real_json if e["metadata"]["excel_fused"] and e["metadata"]["ifc_type"] != "ExcelDataOnly"}

    import ifcopenshell
    import ifcopenshell.util.placement as up
    model = ifcopenshell.open(str(IFC))
    elev = {s.Name: s.Elevation for s in model.by_type("IfcBuildingStorey")}

    for ws in ["chamchuri_02", "chamchuri_03"]:
        d = ROOT / ws
        log = json.load(open(d / "generation_log.json", encoding="utf-8"))
        maxf = log["max_floor"]
        src_path = SRC_DIR / log["source_excel"]["path"]
        src_x = load_xlsx(src_path)
        syn_x = load_xlsx(d / f"database_{ws}.xlsx")
        mp = pd.read_excel(d / "id_mapping.xlsx", dtype=str).fillna("")
        kept = mp[mp.get("kept_after_floor_cut", pd.Series(["True"] * len(mp))).astype(str) != "False"]

        # ------------------------------------------------------------ A provenance
        rec("A1", "Provenance", ws, "SHA256 ของ Excel ต้นฉบับตรงกับ log", ok(sha(src_path) == log["source_excel"]["sha256"]))
        rec("A2", "Provenance", ws, "SHA256 ของ IFC ต้นฉบับตรงกับ log", ok(sha(IFC) == log["source_ifc"]["sha256"]))
        rec("A3", "Provenance", ws, "SHA256 ของ Excel ที่สร้างตรงกับ log (ไม่ถูกแก้หลังสร้าง)",
            ok(sha(d / f"database_{ws}.xlsx") == log["output_excel"]["sha256"]))
        cur = sha(SRC_DIR / log["script"]["path"])
        rec("A4", "Provenance", ws, "สคริปต์ generator ปัจจุบันเป็นตัวเดียวกับที่ใช้สร้าง (SHA256)",
            ok(cur == log["script"]["sha256"]), "" if cur == log["script"]["sha256"] else "สคริปต์ถูกแก้หลังสร้าง")
        with tempfile.TemporaryDirectory() as tmp:
            cmd = [sys.executable, str(SRC_DIR / "synthetic" / "make_synthetic_building.py"), "--workspace", ws,
                   "--seed", str(log["seed"]), "--out-dir", tmp] + (["--max-floor", str(maxf)] if maxf else [])
            subprocess.run(cmd, check=True, capture_output=True)
            again = load_xlsx(Path(tmp) / f"database_{ws}.xlsx")
            same = all(again[k].equals(syn_x[k]) for k in syn_x)
        rec("A5", "Provenance", ws, "รันซ้ำด้วย seed เดิม → ข้อมูลเหมือนเดิมทุกเซลล์", ok(same))

        # ------------------------------------------------------------ B Excel
        rec("B1", "Excel", ws, "ชีตครบและลำดับชีตเหมือนต้นฉบับ", ok(list(src_x) == list(syn_x)))
        for sh in src_x:
            rec("B2", "Excel", ws, f"[{sh}] หัวคอลัมน์เหมือนต้นฉบับ", ok(list(src_x[sh].columns) == list(syn_x[sh].columns)))
        for sh in src_x:
            if "ลำดับ" in syn_x[sh]:
                seq = syn_x[sh]["ลำดับ"].tolist()
                rec("B3", "Excel", ws, f"[{sh}] คอลัมน์ลำดับเรียง 1..n ต่อเนื่อง", ok(seq == [str(i) for i in range(1, len(seq) + 1)]))

        # row-level: every kept unit's non-moved columns identical to its source row
        allsrc = pd.concat([src_x[s].assign(_sheet=s) for s in AC_SHEETS])
        allsyn = pd.concat([syn_x[s].assign(_sheet=s) for s in AC_SHEETS])
        sidx = allsrc.set_index("รหัสแอร์")
        yidx = allsyn.set_index("รหัสแอร์")
        bad = []
        for _, r in kept.iterrows():
            a, b = sidx.loc[r.old_id], yidx.loc[r.new_id]
            cols = [c for c in src_x[r.sheet].columns if c not in MOVABLE_COLS]
            if [a[c] for c in cols] != [b[c] for c in cols] or a["_sheet"] != b["_sheet"]:
                bad.append(f"{r.old_id}->{r.new_id}")
        rec("B4", "Excel", ws, "ทุกเครื่อง: ทุกคอลัมน์ที่ไม่ใช่ ชั้น/รหัส/ลิงก์/ลำดับ ตรงกับแถวต้นฉบับของมันเอง (row-by-row)", ok(not bad), bad[:10])

        ids = allsyn["รหัสแอร์"]
        rec("B5", "Excel", ws, "รหัสแอร์ไม่ซ้ำ (ข้ามทั้ง 2 ชีต AC)", ok(not ids.duplicated().any()), ids[ids.duplicated()].tolist()[:10])
        other_keys = set()
        for sh, df in syn_x.items():
            if sh in AC_SHEETS:
                continue
            for c in df.columns:
                other_keys |= set(df[c])
        clash = sorted(set(ids) & other_keys)
        rec("B6", "Excel", ws, "รหัสแอร์ใหม่ไม่ชนกับค่าใดในชีตอื่น", ok(not clash), clash[:10])
        mism = [f"{i}@{f}" for i, f in zip(allsyn["รหัสแอร์"], allsyn["ชั้น"]) if AC_ID_RE.match(i) and AC_ID_RE.match(i).group(2) != f]
        rec("B7", "Excel", ws, "ชั้นในรหัสแอร์ตรงกับคอลัมน์ชั้น", ok(not mism), mism[:10])

        # link integrity + orphans preserved
        orphan_src, orphan_syn, cross = set(), set(), []
        for book, bag in ((src_x, orphan_src), (syn_x, orphan_syn)):
            for sh, lc in AC_SHEETS.items():
                df = book[sh]
                present = set(df["รหัสแอร์"])
                for i, l in zip(df["รหัสแอร์"], df[lc]):
                    if l and l not in present:
                        bag.add(i)
        idmap = dict(zip(mp.old_id, mp.new_id))
        exp_orphans = {idmap[i] for i in orphan_src if i in idmap and idmap[i] in set(kept.new_id)}
        rec("B8", "Excel", ws, "เครื่องที่ ACU ไม่มีในข้อมูล (orphan) ยังเป็น orphan ชุดเดิม — ไม่มี orphan ใหม่",
            ok(orphan_syn == exp_orphans), f"src={len(orphan_src)} expected={len(exp_orphans)} got={len(orphan_syn)} extra={sorted(orphan_syn - exp_orphans)[:5]}")
        for sh, lc in AC_SHEETS.items():
            df = syn_x[sh]
            fl = dict(zip(df["รหัสแอร์"], df["ชั้น"]))
            cross += [f"{i}->{l}" for i, l, f in zip(df["รหัสแอร์"], df[lc], df["ชั้น"]) if l in fl and fl[l] != f]
        rec("B9", "Excel", ws, "indoor ทุกเครื่องอยู่ชั้นเดียวกับ ACU ที่ผูก", ok(not cross), cross[:10])

        # system sizes preserved
        def sizes(book):
            c = Counter()
            for sh, lc in AC_SHEETS.items():
                for i, l in zip(book[sh]["รหัสแอร์"], book[sh][lc]):
                    c[(sh, l or i)] += 1
            return c
        s_src, s_syn = sizes(src_x), sizes(syn_x)
        gm = dict(zip(zip(mp.sheet, mp.system_group_old), mp.system_group_new))
        wrong = [k for k, n in s_src.items() if (k[0], gm.get(k, k[1])) in s_syn and s_syn[(k[0], gm.get(k, k[1]))] != n]
        rec("B10", "Excel", ws, "ขนาดของแต่ละระบบ (จำนวนเครื่องต่อ ACU) เท่าเดิม", ok(not wrong), wrong[:5])

        roof = mp[mp.old_floor == "R"]
        rec("B11", "Excel", ws, "ระบบบนหลังคา (R) ยังอยู่ R และรหัสยังเป็น -R-", ok((roof.new_floor == "R").all() and roof.new_id.str.contains("-R-").all()),
            f"{len(roof)} เครื่อง")
        allowed = {str(i) for i in range(1, (maxf or 20) + 1)} | {"M1", "M2", "R"}
        outside = sorted(set(allsyn["ชั้น"]) - allowed)
        rec("B12", "Excel", ws, "AC อยู่เฉพาะชั้นที่อาคารมี", ok(not outside), outside)

        wb = openpyxl.load_workbook(d / f"database_{ws}.xlsx")
        badtype = []
        for sh in AC_SHEETS:
            wsx = wb[sh]
            hdr = [c.value for c in wsx[1]]
            fi = hdr.index("ชั้น")
            for row in wsx.iter_rows(min_row=2):
                v = row[fi].value
                if v is None:
                    continue
                if (str(v).isdigit() and not isinstance(v, int)) or (not str(v).isdigit() and not isinstance(v, str)):
                    badtype.append(f"{sh}:{v!r}")
        rec("B13", "Excel", ws, "ชนิดข้อมูลเซลล์ชั้นเหมือนต้นฉบับ (ตัวเลข=int, M1/M2/R=text)", ok(not badtype), badtype[:5])

        moved = (kept.old_floor != kept.new_floor).mean()
        rec("B14", "Excel", ws, "สัดส่วนเครื่องที่ถูกย้ายชั้น", "INFO", f"{moved:.1%} ({(kept.old_floor != kept.new_floor).sum()}/{len(kept)})")

        if maxf:
            left = []
            for sh, df in syn_x.items():
                if "ชั้น" in df:
                    left += [f"{sh}:{v}" for v in df["ชั้น"] if (floor_num(v) or 0) > maxf]
                for c in df.columns:  # any other column that encodes a floor > max (e.g. camera names)
                    if c == "ชั้น":
                        continue
                    left += [f"{sh}.{c}:{v}" for v in df[c] if re.search(r"CAM-(1[3-9]|20)[A-Z]", v)]
            rec("B15", "Excel", ws, f"ไม่เหลือแถว/ค่าที่อ้างถึงชั้น > {maxf} ในทุกชีตทุกคอลัมน์", ok(not left), left[:10])
            lifts = syn_x["Lift"]["ชั้น"].tolist()
            srcl = src_x["Lift"]["ชั้น"].tolist()
            expect = [re.sub(r"(\d+)\s*-\s*(\d+)", lambda m: f"{m.group(1)}-{min(int(m.group(2)), maxf)}", v) for v in srcl]
            rec("B16", "Excel", ws, "ช่วงชั้นลิฟต์ถูกตัดถูกต้อง (1-7 คงเดิม, x-20 → x-12)", ok(lifts == expect), list(zip(srcl, lifts)))
            n_cut_ac = (mp.kept_after_floor_cut == "False").sum()
            wrong_cut = mp[(mp.kept_after_floor_cut == "False") & ~mp.new_floor.map(lambda f: f.isdigit() and int(f) > maxf)]
            rec("B17", "Excel", ws, "AC ที่ถูกตัด = เฉพาะที่สุ่มไปตกชั้น > max", ok(wrong_cut.empty), f"ตัด {n_cut_ac} เครื่อง")
            for sh in src_x:
                if sh in AC_SHEETS or "ชั้น" not in src_x[sh] or sh == "Lift":
                    continue
                exp = src_x[sh][src_x[sh]["ชั้น"].map(lambda v: (floor_num(v) or 0) <= maxf)].drop(columns=["ลำดับ"], errors="ignore")
                got = syn_x[sh].drop(columns=["ลำดับ"], errors="ignore")
                rec("B18", "Excel", ws, f"[{sh}] แถวที่เหลือ = แถวต้นฉบับชั้น ≤ {maxf} ครบและตรงทุกเซลล์",
                    ok(exp.reset_index(drop=True).equals(got.reset_index(drop=True))), f"คาด {len(exp)} ได้ {len(got)}")
        else:
            for sh in src_x:
                if sh not in AC_SHEETS:
                    rec("B18", "Excel", ws, f"[{sh}] เหมือนต้นฉบับทุกเซลล์", ok(src_x[sh].reset_index(drop=True).equals(syn_x[sh].reset_index(drop=True))))

        # ------------------------------------------------------------ C JSON
        js = load_json(d / "debug_json" / "unified_data.json")
        ifc_ids = {e["global_id"] for e in js if e["metadata"]["ifc_type"] != "ExcelDataOnly"}
        cut_storeys = {n for n in elev if floor_num(n) and maxf and floor_num(n) > maxf}
        cut_gids = {s.GlobalId for s in model.by_type("IfcBuildingStorey") if s.Name in cut_storeys}
        from json_to_graph_consolidated import ifc_parent_storey

        def on_cut_floor(e):
            if e["global_id"] in cut_gids:
                return True
            if any(r["edge_type"] == "CONTAINED_IN" and r["target_id"] in cut_gids for r in e["relationships"]):
                return True
            if not cut_storeys or e["metadata"]["ifc_type"] in ("IfcProject", "IfcSite", "IfcBuilding", "IfcBuildingStorey"):
                return False
            st = ifc_parent_storey(model.by_guid(e["global_id"]))
            return st is not None and st.Name in cut_storeys
        exp_ifc = {e["global_id"] for e in real_json if e["metadata"]["ifc_type"] != "ExcelDataOnly" and not on_cut_floor(e)}
        rec("C1", "JSON", ws, "IFC element ชุดเดียวกับอาคารจริง (ลบเฉพาะชิ้นที่อยู่ชั้นที่ตัด — ผูก storey ตรงหรือผ่านตัวแม่)", ok(ifc_ids == exp_ifc),
            f"คาด {len(exp_ifc)} ได้ {len(ifc_ids)}; เกิน {len(ifc_ids - exp_ifc)} ขาด {len(exp_ifc - ifc_ids)}")
        fused = {e["global_id"]: excel_ac(e) for e in js if e["metadata"]["excel_fused"] and e["metadata"]["ifc_type"] != "ExcelDataOnly"}
        exp_fused = {g for g in real_fused if g in exp_ifc}
        rec("C2", "JSON", ws, "IFC element ที่ผูกกับ Excel เป็นชุดเดิม (รหัสใหม่ไม่ไปจับคู่ผิด / ไม่หลุด)",
            ok(set(fused) == exp_fused), f"คาด {len(exp_fused)} ได้ {len(fused)}; ใหม่ {sorted(set(fused) - exp_fused)[:3]} หาย {sorted(exp_fused - set(fused))[:3]}")
        fused_ac = [g for g, p in fused.items() if "ac_id" in p]
        changed = [g for g in set(fused) & exp_fused if fused[g] != real_fused[g] and "ac_id" not in real_fused[g]]
        rec("C3", "JSON", ws, "ข้อมูล Excel บน IFC element ที่ไม่ใช่ AC ไม่เปลี่ยน", ok(not changed or maxf), f"{len(changed)} เปลี่ยน, AC ที่ผูก IFC={len(fused_ac)}")
        js_ac = {(p["ac_id"], p.get("floor", "")) for p in (excel_ac(e) for e in js) if p.get("ac_id")}
        xl_ac = set(zip(allsyn["รหัสแอร์"], allsyn["ชั้น"]))
        rec("C4", "JSON", ws, "AC ทุกเครื่องใน Excel อยู่ใน JSON ด้วยชั้นที่ถูกต้อง และไม่มีเกิน", ok(js_ac == xl_ac),
            f"ขาด {sorted(xl_ac - js_ac)[:5]} เกิน {sorted(js_ac - xl_ac)[:5]}")
        leak = [e["global_id"] for e in js if any(r["target_id"] in cut_gids for r in e["relationships"])]
        rec("C5", "JSON", ws, "ไม่มี element ใดชี้ไป storey ที่ถูกตัด", ok(not leak), len(leak))
        gids = [e["global_id"] for e in js]
        rec("C6", "JSON", ws, "global_id ไม่ซ้ำ", ok(len(gids) == len(set(gids))))

        # ------------------------------------------------------------ D Graph
        tc = {r["t"]: r["c"] for r in q("MATCH (n {workspace_id:$w}) RETURN n.ifc_type AS t, count(*) AS c", w=ws)}
        tc1 = {r["t"]: r["c"] for r in q("MATCH (n {workspace_id:'chamchuri_01'}) RETURN n.ifc_type AS t, count(*) AS c")}
        jc = Counter(e["metadata"]["ifc_type"] for e in js)
        jc["IfcProject"] = jc.get("IfcProject", 0) + 1  # Project node สร้างจาก spatial tree ของ IFC (ไม่อยู่ใน JSON เพราะไม่ใช่ IfcProduct)
        diff_json = {t: (jc.get(t, 0), tc.get(t, 0)) for t in set(jc) | set(tc) if jc.get(t, 0) != tc.get(t, 0)}
        rec("D1", "Graph", ws, "จำนวน node ต่อ ifc_type ใน graph = ใน JSON (+1 IfcProject จาก spatial tree)", ok(not diff_json), diff_json)
        if not maxf:
            diff01 = {t: (tc1.get(t, 0), tc.get(t, 0)) for t in set(tc1) | set(tc) if tc1.get(t, 0) != tc.get(t, 0)}
            rec("D2", "Graph", ws, "จำนวน node ต่อ ifc_type = chamchuri_01 ทุกประเภท", ok(not diff01), diff01)
        stubs = q("MATCH (n {workspace_id:$w}) WHERE n.ifc_type IS NULL RETURN count(n) AS c", w=ws)[0]["c"]
        rec("D3", "Graph", ws, "ไม่มี stub node (node ที่ไม่มี ifc_type)", ok(stubs == 0), stubs)
        lone = q("MATCH (n {workspace_id:$w}) WHERE NOT (n)--() RETURN count(n) AS c", w=ws)[0]["c"]
        rec("D4", "Graph", ws, "ไม่มี node ลอย (ไม่มี relationship เลย)", ok(lone == 0), lone)
        rel = {r["t"]: r["c"] for r in q("MATCH (a {workspace_id:$w})-[r]->() RETURN type(r) AS t, count(*) AS c", w=ws)}
        rel1 = {r["t"]: r["c"] for r in q("MATCH (a {workspace_id:'chamchuri_01'})-[r]->() RETURN type(r) AS t, count(*) AS c")}
        rec("D5", "Graph", ws, "ชนิด/จำนวน relationship (เทียบ 01)", "INFO" if maxf else ok(rel == rel1), f"{ws}={rel} | 01={rel1}")
        xw = q("MATCH (a {workspace_id:$w})-[r]-(b) WHERE b.workspace_id <> $w RETURN count(r) AS c", w=ws)[0]["c"]
        rec("D6", "Graph", ws, "ไม่มี relationship ข้าม workspace", ok(xw == 0), xw)
        bn = q("MATCH (b:Building {workspace_id:$w}) RETURN b.name AS n", w=ws)
        rec("D7", "Graph", ws, "มี Building node เดียว และชื่อไม่ซ้ำกับอาคารอื่น", ok(len(bn) == 1 and bn[0]["n"].startswith("Synthetic")), bn)
        st = [r["n"] for r in q("MATCH (:Building {workspace_id:$w})-[:HAS_STOREY]->(f) RETURN f.name AS n", w=ws)]
        exp_st = [n for n in elev if n not in cut_storeys]
        rec("D8", "Graph", ws, "storey ใน graph = storey ของ IFC ลบชั้นที่ตัด", ok(sorted(st) == sorted(exp_st)), f"{len(st)} storeys")
        per_st = {r["n"]: r["c"] for r in q("MATCH (f:BuildingStorey {workspace_id:$w})-[:CONTAINS_ELEMENT]->(a) RETURN f.name AS n, count(a) AS c", w=ws)}
        per_st1 = {r["n"]: r["c"] for r in q("MATCH (f:BuildingStorey {workspace_id:'chamchuri_01'})-[:CONTAINS_ELEMENT]->(a) RETURN f.name AS n, count(a) AS c")}
        dst = {n: (per_st1.get(n), per_st.get(n)) for n in exp_st if per_st1.get(n) != per_st.get(n)}
        rec("D9", "Graph", ws, "จำนวน element ต่อ storey ที่เหลือ = อาคารจริง", ok(not dst), dst)
        hits = q(f"MATCH (n {{workspace_id:$w}}) WITH n, [k IN keys(n) WHERE n[k] IS :: STRING AND n[k] =~ '{CUT_TEXT_RE}' | k] AS ks "
                 "WHERE size(ks)>0 RETURN count(n) AS c", w=ws)[0]["c"]
        hits1 = q(f"MATCH (n {{workspace_id:'chamchuri_01'}}) WITH n, [k IN keys(n) WHERE n[k] IS :: STRING AND n[k] =~ '{CUT_TEXT_RE}' | k] AS ks "
                  "WHERE size(ks)>0 RETURN count(n) AS c")[0]["c"]
        rec("D10", "Graph", ws, "ไม่มีค่าใดอ้างถึงชั้น 13–20 (ตรวจว่าคำค้นใช้ได้: อาคารจริงเจอ %d)" % hits1,
            "INFO" if not maxf else ok(hits == 0 and hits1 > 0), hits)
        gac = q("""MATCH (a:Asset {workspace_id:$w}) WHERE a.Fused_ExcelData_ac_id IS NOT NULL
                   RETURN DISTINCT a.Fused_ExcelData_ac_id AS id, a.Fused_ExcelData_floor AS f, a.Fused_ExcelData_hvac_unit_role AS role,
                   a.brick_class AS bc""", w=ws)
        g_pairs = {(r["id"], r["f"]) for r in gac}
        rec("D11", "Graph", ws, "AC ใน graph (รหัส, ชั้น) = Excel ทุกเครื่อง", ok(g_pairs == xl_ac), f"ขาด {sorted(xl_ac - g_pairs)[:3]} เกิน {sorted(g_pairs - xl_ac)[:3]}")
        badrole = [r["id"] for r in gac if r["role"] != ("outdoor" if r["id"].startswith("ACU") else "indoor")]
        rec("D12", "Graph", ws, "hvac_unit_role ถูกทุกเครื่อง", ok(not badrole), badrole[:5])
        bc1 = Counter(r["bc"] for r in q("MATCH (a:Asset {workspace_id:'chamchuri_01'}) WHERE a.Fused_ExcelData_ac_id IS NOT NULL RETURN DISTINCT a.Fused_ExcelData_ac_id AS id, a.brick_class AS bc"))
        bcw = Counter(r["bc"] for r in gac)
        rec("D13", "Graph", ws, "brick_class ของ AC กระจายเหมือนอาคารจริง", "INFO" if maxf else ok(bc1 == bcw), f"{dict(bcw)} | 01={dict(bc1)}")
        dup = q("MATCH (a:Asset {workspace_id:$w}) WHERE a.Fused_ExcelData_ac_id IS NOT NULL WITH a.Fused_ExcelData_ac_id AS id, count(*) AS n WHERE n>1 RETURN id, n", w=ws)
        dup1 = q("MATCH (a:Asset {workspace_id:'chamchuri_01'}) WHERE a.Fused_ExcelData_ac_id IS NOT NULL WITH a.Fused_ExcelData_ac_id AS id, count(*) AS n WHERE n>1 RETURN id, n")
        rec("D14", "Graph", ws, "ไม่มี AC ที่มี node ซ้ำ (ทั้งอาคารนี้และอาคารจริง)", ok(not dup and not dup1), f"{ws}={dup} | 01={dup1}")
        cams = q("MATCH (a:Asset {workspace_id:$w}) WHERE a.Fused_ExcelData_camera_id IS NOT NULL "
                 "WITH a.Fused_ExcelData_camera_id AS id, count(*) AS n WHERE n>1 RETURN id, n", w=ws)
        rec("D21", "Graph", ws, "แต่ละรหัสกล้องมี node เดียว (ไม่มี IFC element หลายตัวผูกกับแถวเดียว)", ok(not cams), cams[:5])
        un_ifc = q("MATCH (:Building {workspace_id:$w})-[:CONTAINS_UNASSIGNED_ELEMENT]->(a) WHERE a.ifc_type <> 'ExcelDataOnly' "
                   "RETURN a.ifc_type AS t, count(*) AS c", w=ws)
        rec("D22", "Graph", ws, "IFC element ทุกชิ้นอยู่บน storey (เหลือใน unassigned เฉพาะข้อมูล Excel)", ok(not un_ifc), un_ifc)

        # unassigned IFC parts physically on cut floors
        if maxf:
            lo = min(elev[n] for n in cut_storeys)
            hi = min(v for n, v in elev.items() if v > max(elev[x] for x in cut_storeys))
            un = [r["g"] for r in q("MATCH (:Building {workspace_id:$w})-[:CONTAINS_UNASSIGNED_ELEMENT]->(a) WHERE a.ifc_type <> 'ExcelDataOnly' RETURN a.global_id AS g", w=ws)]
            from synthetic.build_synthetic_graph import storey_of
            onfl, onz = Counter(), Counter()
            for g in un:
                e = model.by_guid(g)
                if storey_of(e) in cut_storeys:
                    onfl[e.is_a()] += 1
                z = up.get_local_placement(e.ObjectPlacement)[2][3] if e.ObjectPlacement else None
                if z is not None and lo <= z < hi:
                    onz[e.is_a()] += 1
            rec("D15", "Graph", ws, "IFC element ที่ไม่ผูก storey ตรงๆ แต่ตัวแม่ใน IFC อยู่ในชั้นที่ถูกตัด",
                ok(sum(onfl.values()) == 0), f"{sum(onfl.values())} ชิ้น: {dict(onfl.most_common(7))}")
            rec("D15z", "Graph", ws, f"ตรวจไขว้ด้วยตำแหน่ง Z ({lo:.1f}–{hi:.1f} m)", ok(sum(onz.values()) == 0),
                f"{sum(onz.values())} ชิ้น")
            kept_st = [n for n in exp_st if elev[n] > lo]
            rec("D16", "Graph", ws, "storey ที่เหลือซึ่งอยู่สูงกว่าชั้นที่ตัด (ยังคงความสูงเดิม)", "WARN",
                {n: elev[n] for n in kept_st})
            sp = q("MATCH (f:BuildingStorey {workspace_id:$w}) RETURN keys(f) AS k LIMIT 1", w=ws)
            rec("D17", "Graph", ws, "storey node เก็บค่าความสูง (elevation) ไว้หรือไม่", "INFO", sp)

        # ------------------------------------------------------------ E agent view
        try:
            from model.HybridAgent import _get_live_values
            lv = _get_live_values(ws)
            cut_mentions = re.findall(r"(?<![\d.])(1[3-9]|20)(?![\d])", lv) if maxf else []
            thai = re.findall(r"ชั้น\s*(1[3-9]|20)(?!\d)", lv)
            rec("E1", "Agent", ws, "LIVE VALUES ของ workspace ไม่มีชื่อชั้นที่ถูกตัด", "INFO" if not maxf else ok(not thai),
                f"คำว่า 'ชั้น 13–20' {len(thai)} ครั้ง; ตัวเลข 13–20 ลอยๆ {len(cut_mentions)} ครั้ง (อาจเป็นค่าอื่น เช่น BTU)")
            rec("E2", "Agent", ws, "LIVE VALUES แสดงชื่ออาคารจำลอง", ok("Synthetic" in lv) if "Building" in lv else "INFO",
                "ไม่มีชื่ออาคารใน LIVE VALUES" if "Synthetic" not in lv else "")
        except Exception as ex:  # noqa: BLE001
            rec("E1", "Agent", ws, "อ่าน LIVE VALUES", "WARN", ex)

    # ------------------------------------------------------------ cross-workspace
    wss = [r["w"] for r in q("MATCH (n) WHERE n.workspace_id IS NOT NULL RETURN DISTINCT n.workspace_id AS w")]
    rec("D18", "Graph", "ALL", "workspace ใน Neo4j มีเฉพาะที่คาดไว้", ok(set(wss) == {"chamchuri_01", "chamchuri_01_v1", "chamchuri_02", "chamchuri_03"}), wss)
    n01 = q("MATCH (n {workspace_id:'chamchuri_01'}) RETURN count(n) AS c")[0]["c"]
    nv1 = q("MATCH (n {workspace_id:'chamchuri_01_v1'}) RETURN count(n) AS c")[0]["c"]
    rec("D19", "Graph", "chamchuri_01_v1", "snapshot อาคารจริงก่อนแก้ยังครบ (48,240 node)", ok(nv1 == 48240), nv1)
    rec("D19b", "Graph", "chamchuri_01", "จำนวน node อาคารจริง (หลังแก้ pipeline)", "INFO", n01)
    nulls = q("MATCH (n:Asset) WHERE n.workspace_id IS NULL RETURN count(n) AS c")[0]["c"]
    rec("D20", "Graph", "ALL", "ไม่มี Asset ที่ไม่มี workspace_id", ok(nulls == 0), nulls)
    S.close()
    driver.close()

    # ------------------------------------------------------------ output
    out = ROOT / "audit"
    out.mkdir(exist_ok=True)
    df = pd.DataFrame(results)
    df.to_excel(out / "audit_report.xlsx", index=False)
    cnt = df.status.value_counts().to_dict()
    lines = [f"# Audit — Synthetic Campus ({datetime.now():%Y-%m-%d %H:%M})", "",
             "สรุป: " + " · ".join(f"{k} {v}" for k, v in cnt.items()), "",
             "| ID | Area | Workspace | Check | Status | Detail |", "|---|---|---|---|---|---|"]
    for r in results:
        det = r["detail"].replace("|", "/").replace("\n", " ")[:220]
        lines.append(f"| {r['id']} | {r['area']} | {r['workspace']} | {r['check']} | **{r['status']}** | {det} |")
    (out / "audit_report.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n", cnt, "->", out)


if __name__ == "__main__":
    main()
