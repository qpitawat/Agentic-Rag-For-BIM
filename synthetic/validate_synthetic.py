"""
ตรวจความถูกต้องของอาคารจำลองที่สร้างจาก make_synthetic_building.py
โดยอ่าน Excel ต้นฉบับ + Excel ที่สร้าง + id_mapping ใหม่ทั้งหมด (ไม่เชื่อผลจากตัว generator)

Output: <out-dir>/validation_report.xlsx
  - Checks                 ผลตรวจแต่ละข้อ (PASS/FAIL + รายละเอียด)
  - AC per floor           จำนวน AC (indoor/outdoor) และ BTU รวมต่อชั้น — ต้นฉบับ vs จำลอง
  - Floor coverage         ทุกชีต: จำนวนแถวต่อชั้น — ต้นฉบับ vs จำลอง

ตัวอย่าง:
  python synthetic/validate_synthetic.py --workspace chamchuri_02
  python synthetic/validate_synthetic.py --workspace chamchuri_03
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent
DEFAULT_OUT_ROOT = SRC_DIR / "Data" / "SyntheticCampus"
AC_SHEETS = {"AC_Split": "ACU", "AC_VRV": "Link unit"}
SPEC_COLS = ["ชนิด", "BTU", "ปีที่ติดตั้ง", "ยี่ห้อ", "Specification (Model/รุ่น)", "ชนิดสารทำความเย็น", "เลขครุภัณฑ์"]
AC_ID_RE = re.compile(r"^(ACU|FCU|AHU)-(M\d|R|\d+)-(.+)$")
THAI_FLOOR_RE = re.compile(r"^ระดับพื้นชั้น\s*(\d+)$")


def load(path: Path) -> dict:
    sheets = pd.read_excel(path, sheet_name=None, dtype=str)
    return {k: v.dropna(how="all").fillna("").apply(lambda c: c.str.strip()) for k, v in sheets.items()}


def floor_number(s: str):
    if s.isdigit():
        return int(s)
    m = THAI_FLOOR_RE.match(s)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_ROOT / args.workspace
    log = json.load(open(out_dir / "generation_log.json", encoding="utf-8"))
    src = load(SRC_DIR / log["source_excel"]["path"])
    syn = load(out_dir / f"database_{args.workspace}.xlsx")
    mapping = pd.read_excel(out_dir / "id_mapping.xlsx", dtype=str).fillna("")
    max_floor = log["max_floor"]
    allowed = set(log["floor_pool"]) | set(log["fixed_floors"])
    if max_floor:
        allowed = {f for f in allowed if not (f.isdigit() and int(f) > max_floor)}

    checks = []

    def check(name, ok, detail=""):
        checks.append({"check": name, "result": "PASS" if ok else "FAIL", "detail": detail})

    # --- ไฟล์ต้นฉบับไม่ถูกแก้ ---
    import hashlib
    h = hashlib.sha256(open(SRC_DIR / log["source_excel"]["path"], "rb").read()).hexdigest()
    check("Excel ต้นฉบับไม่ถูกแก้ไข (SHA256 ตรงกับ log)", h == log["source_excel"]["sha256"], h)

    for sheet, link_col in AC_SHEETS.items():
        s, y = src[sheet], syn[sheet]
        ids = y["รหัสแอร์"]
        check(f"[{sheet}] รหัสแอร์ไม่ซ้ำ", not ids.duplicated().any(),
              ", ".join(ids[ids.duplicated()].tolist()[:10]))

        bad_fmt = [i for i in ids if not AC_ID_RE.match(i)]
        check(f"[{sheet}] รหัสแอร์อยู่ในรูปแบบ <ACU|FCU|AHU>-<ชั้น>-<เลข>", not bad_fmt, ", ".join(bad_fmt[:10]))

        mismatch = [f"{i} (ชั้น {f})" for i, f in zip(ids, y["ชั้น"]) if AC_ID_RE.match(i) and AC_ID_RE.match(i).group(2) != f]
        check(f"[{sheet}] ชั้นในรหัสแอร์ตรงกับคอลัมน์ชั้น", not mismatch, ", ".join(mismatch[:10]))

        floor_of = dict(zip(ids, y["ชั้น"]))
        link_bad = [f"{i}→{l}" for i, l, f in zip(ids, y[link_col], y["ชั้น"]) if l in floor_of and floor_of[l] != f]
        check(f"[{sheet}] ทุกเครื่องอยู่ชั้นเดียวกับ ACU ที่ผูกอยู่", not link_bad, ", ".join(link_bad[:10]))

        # ความสัมพันธ์ indoor↔outdoor เดิมถูกคงไว้: คู่ (unit, link) ต้นฉบับ แปลงผ่าน mapping แล้วต้องเจอในไฟล์ใหม่
        m = mapping[mapping["sheet"] == sheet]
        id_map = dict(zip(m["old_id"], m["new_id"]))
        grp_map = dict(zip(m["system_group_old"], m["system_group_new"]))
        syn_pairs = set(zip(y["รหัสแอร์"], y[link_col]))
        lost = []
        for i, l in zip(s["รหัสแอร์"], s[link_col]):
            if i not in id_map:
                continue
            kept = m.loc[m["old_id"] == i, "kept_after_floor_cut"].tolist() if "kept_after_floor_cut" in m else ["True"]
            if kept and kept[0] == "False":
                continue
            if (id_map[i], grp_map.get(l, l) if l else "") not in syn_pairs:
                lost.append(f"{i}→{l}")
        check(f"[{sheet}] ความสัมพันธ์ indoor↔outdoor เดิมครบทุกคู่ (ผ่าน id_mapping)", not lost, ", ".join(lost[:10]))

        # สเปกไม่เปลี่ยน: multiset ของสเปกเท่ากับต้นฉบับ (ลบส่วนที่ถูกตัดชั้น)
        spec_cols = [c for c in SPEC_COLS if c in s.columns]
        src_specs = Counter(map(tuple, s[spec_cols].values.tolist()))
        if max_floor:
            removed_ids = set(m.loc[m["kept_after_floor_cut"] == "False", "old_id"])
            src_specs = Counter(map(tuple, s.loc[~s["รหัสแอร์"].isin(removed_ids), spec_cols].values.tolist()))
        syn_specs = Counter(map(tuple, y[spec_cols].values.tolist()))
        check(f"[{sheet}] สเปก (ยี่ห้อ/BTU/รุ่น/สารทำความเย็น/ปี) ไม่ถูกเปลี่ยน", src_specs == syn_specs,
              f"ต้นฉบับ {sum(src_specs.values())} แถว vs จำลอง {sum(syn_specs.values())} แถว")

        outside = sorted(set(y["ชั้น"]) - allowed)
        check(f"[{sheet}] ทุกเครื่องอยู่ในชั้นที่อาคารมีจริง", not outside, ", ".join(outside))

        roof_src = set(s.loc[s["ชั้น"] == "R", "รหัสแอร์"])
        roof_moved = [i for i in roof_src if id_map.get(i) and floor_of.get(id_map[i], "R") != "R"]
        check(f"[{sheet}] ระบบบนหลังคา (R) ไม่ถูกย้าย", not roof_moved, ", ".join(roof_moved))

        moved = (m["old_floor"] != m["new_floor"]).sum()
        check(f"[{sheet}] มีการสุ่มย้ายจริง", moved > 0, f"ย้ายชั้น {moved}/{len(m)} เครื่อง")

    # --- ชีตอื่นที่ไม่ใช่ AC ---
    for sheet in src:
        if sheet in AC_SHEETS:
            continue
        s, y = src[sheet], syn[sheet]
        if not max_floor:
            check(f"[{sheet}] เหมือนต้นฉบับทุกเซลล์", s.reset_index(drop=True).equals(y.reset_index(drop=True)))
            continue
        if sheet == "Lift":
            over = [v for v in y["ชั้น"] if any(int(n) > max_floor for n in re.findall(r"\d+", v))]
            check(f"[{sheet}] ช่วงชั้นลิฟต์ไม่เกินชั้น {max_floor}", not over, ", ".join(over))
            continue
        if "ชั้น" not in s.columns:
            continue
        over = [v for v in y["ชั้น"] if (floor_number(v) or 0) > max_floor]
        check(f"[{sheet}] ไม่มีแถวเหลือในชั้นที่ถูกตัด (> {max_floor})", not over, ", ".join(sorted(set(over))))
        expect = s[s["ชั้น"].map(lambda v: (floor_number(v) or 0) <= max_floor)]
        check(f"[{sheet}] แถวที่ไม่ถูกตัดยังเหมือนต้นฉบับ", len(expect) == len(y) and
              expect.drop(columns=["ลำดับ"], errors="ignore").reset_index(drop=True).equals(
                  y.drop(columns=["ลำดับ"], errors="ignore").reset_index(drop=True)),
              f"คาด {len(expect)} แถว ได้ {len(y)} แถว")

    # --- ตาราง AC ต่อชั้น ต้นฉบับ vs จำลอง ---
    def ac_table(book):
        rows = []
        for sheet in AC_SHEETS:
            df = book[sheet]
            for _, r in df.iterrows():
                m = AC_ID_RE.match(r["รหัสแอร์"])
                rows.append({"floor": r["ชั้น"], "role": "outdoor" if m and m.group(1) == "ACU" else "indoor",
                             "btu": pd.to_numeric(r["BTU"], errors="coerce")})
        d = pd.DataFrame(rows)
        # นับด้วย size (ไม่ใช่ count ของ btu) — บางเครื่องไม่มีค่า BTU แต่ยังเป็นเครื่องจริง
        t = d.pivot_table(index="floor", columns="role", values="btu", aggfunc="size", fill_value=0)
        t["indoor_btu"] = d[d.role == "indoor"].groupby("floor")["btu"].sum()
        return t.fillna(0)

    order = ["B", "1", "M1", "M2"] + [str(i) for i in range(2, 21)] + ["R"]
    a, b = ac_table(src), ac_table(syn)
    per_floor = pd.concat({"source": a, "synthetic": b}, axis=1).reindex(order).fillna(0).astype(int)
    per_floor.columns = [f"{x}_{y}" for x, y in per_floor.columns]
    per_floor.index.name = "floor"

    cov = []
    for sheet in src:
        if "ชั้น" not in src[sheet].columns:
            continue
        cs, cy = Counter(src[sheet]["ชั้น"]), Counter(syn[sheet]["ชั้น"])
        for f in sorted(set(cs) | set(cy), key=str):
            cov.append({"sheet": sheet, "floor": f, "source_rows": cs.get(f, 0), "synthetic_rows": cy.get(f, 0)})

    report = out_dir / "validation_report.xlsx"
    with pd.ExcelWriter(report) as w:
        pd.DataFrame(checks).to_excel(w, sheet_name="Checks", index=False)
        per_floor.to_excel(w, sheet_name="AC per floor")
        pd.DataFrame(cov).to_excel(w, sheet_name="Floor coverage", index=False)

    n_fail = sum(c["result"] == "FAIL" for c in checks)
    for c in checks:
        print(f"[{c['result']}] {c['check']}" + (f" — {c['detail']}" if c["detail"] and c["result"] == "FAIL" else ""))
    print(f"\n{len(checks) - n_fail}/{len(checks)} PASS -> {report}")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
