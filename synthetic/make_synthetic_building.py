"""
สร้างข้อมูลอาคารจำลอง (synthetic building) จากข้อมูลจริงของอาคารจามจุรี
เพื่อใช้ทดสอบระบบแบบหลายอาคาร (Meeting 24 ก.ย. 2026 — Action Item #2)

หลักการ (ทุกขั้นตอน reproducible ด้วย --seed เดิม):
  1. Copy Excel ต้นฉบับ แล้วแก้เฉพาะเซลล์ที่จำเป็นด้วย openpyxl
     (คอลัมน์/format อื่นทั้งหมดเหมือนต้นฉบับทุกตัวอักษร)
  2. ชีต AC_Split / AC_VRV: จัดกลุ่มเป็น "ระบบ" = ACU (outdoor) 1 ตัว + ทุกแถวที่ผูกกับมัน
     (คอลัมน์ ACU / Link unit) แล้วสุ่มชั้นใหม่ให้ทั้งระบบพร้อมกัน — indoor กับ outdoor
     ของระบบเดียวกันจึงอยู่ชั้นเดียวกันเสมอ ส่วนสเปก (ยี่ห้อ, BTU, สารทำความเย็น, รุ่น)
     ไม่ถูกแตะ
  3. เปลี่ยนรหัสแอร์ให้ตรงกับชั้นใหม่ (FCU-3-21/1 → FCU-7-05/1) ไม่ให้ชนกัน
  4. ระบบที่อยู่ชั้นหลังคา (R) คงไว้ที่ R — เป็นห้องเครื่องบนหลังคาโดยเฉพาะ
  5. (ถ้าใส่ --max-floor N) ตัดชั้น N+1..20 ออก: ลบทุกแถวทุกชีตที่อยู่ชั้นเหล่านั้น
     (รวม AC ที่ถูกสุ่มไปตกชั้นเหล่านั้น) และแก้ช่วงชั้นของลิฟต์ให้จบที่ N
     — เท่ากับ "อาคารจำลองแบบเต็มแล้วตัดชั้นบนทิ้ง"

Output (ใน --out-dir):
  database_<workspace>.xlsx   Excel ใหม่ (format เดียวกับต้นฉบับ)
  id_mapping.xlsx             รหัส/ชั้นเดิม → ใหม่ ของ AC ทุกเครื่อง
  removed_rows.xlsx           แถวที่ถูกตัดออก (เฉพาะเมื่อใช้ --max-floor)
  generation_log.json         seed, เวลา, SHA256 ของไฟล์ต้นฉบับและสคริปต์, จำนวนก่อน/หลัง

ตัวอย่าง:
  python synthetic/make_synthetic_building.py --workspace chamchuri_02 --seed 2
  python synthetic/make_synthetic_building.py --workspace chamchuri_03 --seed 3 --max-floor 12
"""

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import openpyxl
import pandas as pd

SRC_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SOURCE_EXCEL = SRC_DIR / "Data" / "Chamchuri" / "database_งานระบบจามจุรี 10.xlsx"
DEFAULT_SOURCE_IFC = SRC_DIR / "Data" / "Chamchuri" / "As-is BIM Model_CEN088_RVT24.ifc"
DEFAULT_OUT_ROOT = SRC_DIR / "Data" / "SyntheticCampus"

# ชั้นทั้งหมดของอาคารจามจุรี (ตามชื่อ storey ใน IFC) ที่ AC สุ่มไปลงได้
BUILDING_FLOORS = [str(i) for i in range(1, 21)] + ["M1", "M2"]
FIXED_FLOORS = {"R"}  # ระบบบนหลังคาไม่ถูกย้าย

# ชีต AC: ชื่อชีต -> คอลัมน์ที่บอกว่าแถวนี้ผูกกับ ACU ตัวไหน
AC_SHEETS = {"AC_Split": "ACU", "AC_VRV": "Link unit"}
COL_FLOOR = "ชั้น"
COL_ID = "รหัสแอร์"
COL_SEQ = "ลำดับ"

AC_ID_RE = re.compile(r"^(ACU|FCU|AHU)-(M\d|R|\d+)-(.+)$")
GROUP_TOKEN_RE = re.compile(r"^(VO|online)?(\d+)$")
THAI_FLOOR_RE = re.compile(r"^ระดับพื้นชั้น\s*(\d+)$")
LIFT_RANGE_RE = re.compile(r"(\d+)\s*-\s*(\d+)")


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def rel(path: Path) -> str:
    """path แบบ relative กับโฟลเดอร์ src ถ้าอยู่ข้างใน (ให้ log อ่านง่าย) ไม่งั้นใช้ absolute"""
    path = Path(path).resolve()
    try:
        return str(path.relative_to(SRC_DIR))
    except ValueError:
        return str(path)


def cell_str(v) -> str:
    return "" if v is None else str(v).strip()


def floor_number(v) -> int | None:
    """เลขชั้นจากค่าชั้นทุกรูปแบบในไฟล์ ('13', 13, 'ระดับพื้นชั้น 13'); None ถ้าไม่ใช่ชั้นตัวเลข
    (เช่น 'B', 'M1', 'R', 'Lift', 'ระดับพื้นชั้นใต้ดิน')"""
    s = cell_str(v)
    if s.isdigit():
        return int(s)
    m = THAI_FLOOR_RE.match(s)
    return int(m.group(1)) if m else None


def floor_cell_value(floor: str):
    """เขียนค่าชั้นกลับให้ type เหมือนต้นฉบับ: ชั้นตัวเลขเป็น int, M1/M2/R เป็น str"""
    return int(floor) if floor.isdigit() else floor


def header_index(ws) -> dict:
    return {cell_str(c.value): i for i, c in enumerate(ws[1])}


def sheet_rows(ws):
    """(row_number, [cells]) ของทุกแถวข้อมูล (ข้ามแถวว่าง)"""
    for r in range(2, ws.max_row + 1):
        cells = list(ws[r])
        if any(c.value is not None for c in cells):
            yield r, cells


# ---------------------------------------------------------------------------
# 1) สุ่มตำแหน่ง AC ทั้งระบบ + เปลี่ยนรหัส
# ---------------------------------------------------------------------------

def collect_groups(wb) -> dict:
    """group_key (sheet, link_id) -> list of unit dicts"""
    groups = defaultdict(list)
    for sheet, link_col in AC_SHEETS.items():
        ws = wb[sheet]
        h = header_index(ws)
        for r, cells in sheet_rows(ws):
            unit_id = cell_str(cells[h[COL_ID]].value)
            link_id = cell_str(cells[h[link_col]].value) or unit_id
            groups[(sheet, link_id)].append({
                "sheet": sheet, "row": r, "id": unit_id, "link": link_id,
                "floor": cell_str(cells[h[COL_FLOOR]].value),
            })
    return groups


def group_floor(units: list) -> str:
    floors = {u["floor"] for u in units}
    if len(floors) != 1:
        raise ValueError(f"ระบบเดียวกันอยู่หลายชั้นในต้นฉบับ: {units}")
    return floors.pop()


def assign_floors(groups: dict, rng: random.Random) -> dict:
    """group_key -> new floor. เรียง key ก่อนสุ่มเพื่อให้ผลเหมือนเดิมทุกครั้งที่ใช้ seed เดิม"""
    out = {}
    for key in sorted(groups):
        old = group_floor(groups[key])
        out[key] = old if old in FIXED_FLOORS else rng.choice(BUILDING_FLOORS)
    return out


def split_token(rest: str) -> tuple[str, str]:
    """'21/1' -> ('21', '/1'); 'VO1' -> ('VO1', ''); 'online2' -> ('online2', '')"""
    head, sep, tail = rest.partition("/")
    return head, (sep + tail)


def same_group_token(a: str, b: str) -> bool:
    ma, mb = GROUP_TOKEN_RE.match(a), GROUP_TOKEN_RE.match(b)
    if not (ma and mb):
        return a == b
    return (ma.group(1) or "") == (mb.group(1) or "") and int(ma.group(2)) == int(mb.group(2))


def format_token(template: str, n: int) -> str:
    """ใช้รูปแบบเดิมของ token: 'VO1' -> 'VO<n>', 'online1' -> 'online<n>', '01' -> '<nn>'"""
    m = GROUP_TOKEN_RE.match(template)
    prefix = (m.group(1) or "") if m else ""
    width = 1 if prefix else 2  # เลขกลุ่มธรรมดาใช้ 2 หลักเสมอ (ACU-20-1 → ACU-7-03)
    return f"{prefix}{n:0{width}d}"


def rename_units(groups: dict, new_floor: dict) -> dict:
    """(sheet, row) -> new_id, และ link_id เดิม -> link_id ใหม่

    ต่อชั้นปลายทาง: แต่ละระบบได้ group number ใหม่ที่ไม่ชนกับใครบนชั้นนั้น; หน่วยที่รหัสมี
    group number เดียวกับ ACU (FCU-1-01/1 ↔ ACU-1-01) ใช้เลขใหม่ของระบบ, หน่วยที่มีเลข
    ของตัวเอง (VRV: FCU-4-01..26 ใต้ ACU-4-VO1) ได้เลขวิ่งต่อบนชั้นใหม่"""
    used: set[str] = set()
    new_id_of: dict = {}
    new_link_of: dict = {}
    next_group_no = Counter()   # (floor, token_kind) -> last used
    next_unit_no = Counter()    # (floor, prefix) -> last used

    def alloc(counter, key, build):
        while True:
            counter[key] += 1
            candidate = build(counter[key])
            if candidate not in used:
                return candidate, counter[key]

    # เรียงตามชั้นเดิม + รหัสเดิม เพื่อให้เลขใหม่ deterministic
    for key in sorted(groups, key=lambda k: (k[0], k[1])):
        units = groups[key]
        F = new_floor[key]
        link_id = key[1]
        lm = AC_ID_RE.match(link_id)
        if not lm:
            raise ValueError(f"รูปแบบรหัส ACU ไม่รู้จัก: {link_id}")
        link_prefix, _, link_rest = lm.groups()
        g_tok_old, _ = split_token(link_rest)
        kind = (GROUP_TOKEN_RE.match(g_tok_old).group(1) or "") if GROUP_TOKEN_RE.match(g_tok_old) else g_tok_old

        # หา group number ใหม่ที่ทำให้ทุกหน่วยที่ใช้เลขกลุ่มไม่ชนกับรหัสที่มีอยู่แล้ว
        while True:
            next_group_no[(F, kind)] += 1
            g_tok_new = format_token(g_tok_old, next_group_no[(F, kind)])
            trial = [f"{link_prefix}-{F}-{g_tok_new}"]
            for u in units:
                m = AC_ID_RE.match(u["id"])
                head, tail = split_token(m.group(3))
                if same_group_token(head, g_tok_old):
                    trial.append(f"{m.group(1)}-{F}-{g_tok_new}{tail}")
            if not (set(trial) & used):
                break

        new_link = f"{link_prefix}-{F}-{g_tok_new}"
        new_link_of[(key[0], link_id)] = new_link
        for u in units:
            m = AC_ID_RE.match(u["id"])
            if not m:
                raise ValueError(f"รูปแบบรหัสแอร์ไม่รู้จัก: {u['id']}")
            prefix, _, rest = m.groups()
            head, tail = split_token(rest)
            if same_group_token(head, g_tok_old):
                nid = f"{prefix}-{F}-{g_tok_new}{tail}"
            else:
                width = len(head) if head.isdigit() else 2
                nid, _ = alloc(next_unit_no, (F, prefix), lambda n: f"{prefix}-{F}-{n:0{width}d}{tail}")
            if nid in used:
                raise ValueError(f"รหัสซ้ำ: {nid}")
            used.add(nid)
            new_id_of[(u["sheet"], u["row"])] = nid
        used.add(new_link)
    return new_id_of, new_link_of


def apply_ac_changes(wb, groups, new_floor, new_id_of, new_link_of) -> list:
    mapping = []
    for key, units in groups.items():
        F = new_floor[key]
        for u in units:
            ws = wb[u["sheet"]]
            h = header_index(ws)
            link_col = AC_SHEETS[u["sheet"]]
            cells = ws[u["row"]]
            new_id = new_id_of[(u["sheet"], u["row"])]
            new_link = new_link_of[(u["sheet"], key[1])]
            m = AC_ID_RE.match(u["id"])
            mapping.append({
                "sheet": u["sheet"], "excel_row": u["row"],
                "system_group_old": key[1], "system_group_new": new_link,
                "old_id": u["id"], "new_id": new_id,
                "old_floor": u["floor"], "new_floor": F,
                "role": "outdoor" if m.group(1) == "ACU" else "indoor",
                "brand": cell_str(cells[h["ยี่ห้อ"]].value),
                "btu": cell_str(cells[h["BTU"]].value),
            })
            cells[h[COL_FLOOR]].value = floor_cell_value(F)
            cells[h[COL_ID]].value = new_id
            if cells[h[link_col]].value is not None:
                cells[h[link_col]].value = new_link
    return mapping


# ---------------------------------------------------------------------------
# 2) ตัดชั้น (--max-floor)
# ---------------------------------------------------------------------------

def cut_floors(wb, max_floor: int) -> list:
    removed = []
    for ws in wb.worksheets:
        h = header_index(ws)
        if COL_FLOOR not in h:
            continue
        headers = [cell_str(c.value) for c in ws[1]]
        to_delete = []
        for r, cells in sheet_rows(ws):
            raw = cells[h[COL_FLOOR]].value
            if ws.title == "Lift":
                s = cell_str(raw)
                new = LIFT_RANGE_RE.sub(lambda m: f"{m.group(1)}-{min(int(m.group(2)), max_floor)}", s)
                if new != s:
                    removed.append({"sheet": ws.title, "excel_row": r, "action": f"แก้ช่วงชั้น '{s}' → '{new}'",
                                    **{k: cell_str(c.value) for k, c in zip(headers, cells)}})
                    cells[h[COL_FLOOR]].value = new
                continue
            n = floor_number(raw)
            if n is not None and n > max_floor:
                removed.append({"sheet": ws.title, "excel_row": r, "action": "ลบแถว",
                                **{k: cell_str(c.value) for k, c in zip(headers, cells)}})
                to_delete.append(r)
        for r in reversed(to_delete):
            ws.delete_rows(r)
    return removed


def renumber_sequence(wb) -> None:
    """ลำดับ (1, 2, 3, ...) ให้ต่อเนื่องหลังลบแถว"""
    for ws in wb.worksheets:
        h = header_index(ws)
        if COL_SEQ not in h:
            continue
        for i, (r, cells) in enumerate(sheet_rows(ws), start=1):
            cells[h[COL_SEQ]].value = i


# ---------------------------------------------------------------------------

def count_summary(xlsx: Path) -> dict:
    sheets = pd.read_excel(xlsx, sheet_name=None, dtype=str)
    out = {"rows_per_sheet": {k: int(len(v.dropna(how="all"))) for k, v in sheets.items()}}
    for s in AC_SHEETS:
        df = sheets[s]
        out[f"{s}_total_btu"] = float(pd.to_numeric(df["BTU"], errors="coerce").sum())
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", required=True, help="เช่น chamchuri_02")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-floor", type=int, default=None, help="ตัดชั้นที่สูงกว่านี้ทิ้ง (เช่น 12)")
    ap.add_argument("--source-excel", default=str(DEFAULT_SOURCE_EXCEL))
    ap.add_argument("--source-ifc", default=str(DEFAULT_SOURCE_IFC))
    ap.add_argument("--out-dir", default=None)
    args = ap.parse_args()

    src = Path(args.source_excel)
    out_dir = Path(args.out_dir) if args.out_dir else DEFAULT_OUT_ROOT / args.workspace
    out_dir.mkdir(parents=True, exist_ok=True)
    out_xlsx = out_dir / f"database_{args.workspace}.xlsx"

    shutil.copyfile(src, out_xlsx)
    wb = openpyxl.load_workbook(out_xlsx)
    rng = random.Random(args.seed)

    groups = collect_groups(wb)
    new_floor = assign_floors(groups, rng)
    new_id_of, new_link_of = rename_units(groups, new_floor)
    mapping = apply_ac_changes(wb, groups, new_floor, new_id_of, new_link_of)

    removed = cut_floors(wb, args.max_floor) if args.max_floor else []
    renumber_sequence(wb)
    wb.save(out_xlsx)

    map_df = pd.DataFrame(mapping).sort_values(["sheet", "excel_row"])
    if args.max_floor:
        kept = map_df["new_floor"].map(lambda f: not (f.isdigit() and int(f) > args.max_floor))
        map_df["kept_after_floor_cut"] = kept
    map_df.to_excel(out_dir / "id_mapping.xlsx", index=False)
    if removed:
        pd.DataFrame(removed).to_excel(out_dir / "removed_rows.xlsx", index=False)

    log = {
        "workspace_id": args.workspace,
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "command": " ".join([Path(sys.executable).name] + sys.argv),
        "seed": args.seed,
        "max_floor": args.max_floor,
        "floor_pool": BUILDING_FLOORS,
        "fixed_floors": sorted(FIXED_FLOORS),
        "source_excel": {"path": rel(src), "sha256": sha256_of(src)},
        "source_ifc": {"path": rel(args.source_ifc), "sha256": sha256_of(Path(args.source_ifc)),
                       "note": "IFC ใช้ไฟล์เดิมโดยไม่แก้ไข; การตัดชั้นทำตอน ingest (กรอง storey)"},
        "script": {"path": rel(__file__), "sha256": sha256_of(Path(__file__).resolve())},
        "output_excel": {"path": rel(out_xlsx), "sha256": sha256_of(out_xlsx)},
        "ac_systems": len(groups),
        "ac_units": len(mapping),
        "ac_units_removed_by_floor_cut": int((~map_df["kept_after_floor_cut"]).sum()) if args.max_floor else 0,
        "rows_removed_or_edited": len(removed),
        "before": count_summary(src),
        "after": count_summary(out_xlsx),
    }
    with open(out_dir / "generation_log.json", "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False, indent=2)

    print(json.dumps({k: log[k] for k in ("workspace_id", "seed", "max_floor", "ac_systems", "ac_units",
                                          "ac_units_removed_by_floor_cut", "rows_removed_or_edited")},
                     ensure_ascii=False, indent=2))
    print("output ->", out_dir)


if __name__ == "__main__":
    main()
