"""
ค่าตั้งต้นที่ใช้ร่วมกัน + ตัวโหลดข้อมูลฝั่ง generator (อ่านจาก Excel ต้นทาง)

ฝั่งตรวจ (verify.py) โหลดข้อมูลเองจาก JSON ของ pipeline ด้วยโค้ดแยก — ห้าม import ตัวโหลดจากไฟล์นี้
เพื่อให้การคำนวณเฉลยซ้ำเป็นอิสระจาก generator จริง
"""

import re
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent.parent

BUILDINGS = {
    "chamchuri_01": {"name": "อาคารเฉลิมราชกุมารี 60 พรรษา",
                     "excel": SRC / "Data/Chamchuri/database_งานระบบจามจุรี 10.xlsx",
                     "json": SRC / "Data/Chamchuri/debug_json/unified_data.json"},
    "chamchuri_02": {"name": "Synthetic Chamchuri 02",
                     "excel": SRC / "Data/SyntheticCampus/chamchuri_02/database_chamchuri_02.xlsx",
                     "json": SRC / "Data/SyntheticCampus/chamchuri_02/debug_json/unified_data.json"},
    "chamchuri_03": {"name": "Synthetic Chamchuri 03",
                     "excel": SRC / "Data/SyntheticCampus/chamchuri_03/database_chamchuri_03.xlsx",
                     "json": SRC / "Data/SyntheticCampus/chamchuri_03/debug_json/unified_data.json"},
}

TYPES = ["Factual", "Relational", "Multi-hop", "Aggregation", "Comparison", "Existence", "Lifecycle", "Cross-building"]

# attribute ที่ไม่มีในข้อมูลของอาคารใดเลย (ใช้สร้าง item ที่ต้องปฏิเสธ) -> key ใน JSON ที่จะมีถ้าข้อมูลมีจริง
MISSING_ATTRS = {
    "asset inventory number": ["เลขครุภัณฑ์", "asset_number", "inventory_number"],
    "serial number": ["serial_number", "serial"],
    "last maintenance date": ["last_maintenance", "maintenance_date"],
    "warranty expiry date": ["warranty", "warranty_expiry"],
    "purchase price": ["price", "purchase_price"],
}
# ข้อมูลระดับชั้นที่ไม่มีในข้อมูล (ตรวจแล้วว่าไม่มีคำเหล่านี้ใน IFC/Excel) — แนบกับคำถามที่ไม่มีอุปกรณ์หลัก
FLOOR_MISSING_ATTRS = {
    "monthly electricity consumption": ["electricity consumption", "energy consumption"],
    "maximum occupancy": ["occupancy"],
    "last fire-safety inspection date": ["inspection"],
    "cleaning schedule": ["cleaning schedule"],
    "indoor air quality reading": ["air quality"],
}
# สิ่งที่ไม่มีในข้อมูลเลย (ตรวจแล้วว่าไม่มีคำเหล่านี้ใน IFC/Excel) — ใช้กับคำถามนอกขอบเขต
OUT_OF_SCOPE = {
    "Wi-Fi access point": ["wifi", "wi-fi", "access point"],
    "EV charger": ["ev charger"],
    "solar panel": ["solar"],
    "sprinkler head": ["sprinkler"],
    "smoke detector": ["smoke detector"],
    "water pipe valve": ["pipe", "valve"],
}

# ที่มาของสิ่งที่ไม่มีคำตอบ: natural = ช่องว่างจริงในข้อมูล, constructed = เราสร้างสิ่งที่ถามขึ้นเอง (รหัสหรือชั้นที่ไม่มีจริง)
NO_ANSWER_SOURCE = {
    "value_not_recorded": "natural",           # อุปกรณ์มีจริง attribute มีในข้อมูล แต่แถวนี้ค่าว่าง
    "attribute_not_in_data": "natural",        # ไม่มีคอลัมน์นี้ในข้อมูลของอาคารใดเลย
    "floor_attribute_not_in_data": "natural",
    "out_of_scope": "natural",                 # ข้อมูลไม่ครอบคลุมสิ่งนี้
    "entity_not_exist": "constructed",
    "floor_not_in_building": "constructed",
}

_THAI_NUM = re.compile(r"^ระดับพื้นชั้น\s*(\d+|M\d)$")


def canon_floor(v) -> str | None:
    """ชั้นในรูปแบบมาตรฐาน: '5', 'M1', 'B' (ใต้ดิน), 'R' (หลังคา/ดาดฟ้า) — None ถ้าไม่ใช่ชั้น (เช่น 'Lift', ช่วง '1-20')"""
    s = "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v).strip()
    if re.fullmatch(r"\d+|M\d|B|R", s):
        return s
    m = _THAI_NUM.match(s)
    if m:
        return m.group(1)
    if s == "ระดับพื้นชั้นใต้ดิน":
        return "B"
    if s in ("ระดับพื้นชั้นหลังคา", "ระดับพื้นชั้นดาดฟ้า"):
        return "R"
    return None


def floor_phrase(f: str) -> str:
    return {"B": "the basement", "R": "the roof"}.get(f, f"floor {f}")


def floor_value(f: str) -> tuple[str, list]:
    """ค่าคำตอบของชั้น + คำที่ยอมรับได้เทียบเท่า"""
    if f == "B":
        return "basement", ["B", "ระดับพื้นชั้นใต้ดิน", "underground floor"]
    if f == "R":
        return "roof", ["R", "rooftop", "ระดับพื้นชั้นหลังคา", "ระดับพื้นชั้นดาดฟ้า"]
    return f, [f"floor {f}", f"ระดับพื้นชั้น {f}"]


def floor_order(f: str) -> float:
    return {"B": -1, "M1": 1.3, "M2": 1.6, "R": 99}.get(f, float(f) if f.isdigit() else 50)


def num(v):
    try:
        x = float(str(v).replace(",", "").strip())
        return int(x) if x.is_integer() else x
    except (TypeError, ValueError):
        return None


def load_excel(ws: str) -> dict:
    """ข้อมูลฝั่ง generator: DataFrame ต่อระบบ ชื่อคอลัมน์มาตรฐาน + ชั้นมาตรฐาน"""
    x = {k: v.dropna(how="all").fillna("").apply(lambda c: c.astype(str).str.strip())
         for k, v in pd.read_excel(BUILDINGS[ws]["excel"], sheet_name=None, dtype=str).items()}
    ac = pd.concat([x["AC_Split"].rename(columns={"ACU": "link"}).assign(system="Split"),
                    x["AC_VRV"].rename(columns={"Link unit": "link"}).assign(system="VRV")], ignore_index=True)
    ac = pd.DataFrame({
        "id": ac["รหัสแอร์"], "floor": ac["ชั้น"].map(canon_floor), "brand": ac["ยี่ห้อ"],
        "btu": ac["BTU"].map(num), "refrigerant": ac["ชนิดสารทำความเย็น"], "model": ac["Specification (Model/รุ่น)"],
        "year": ac["ปีที่ติดตั้ง"].map(lambda v: str(num(v)) if num(v) else ""), "link": ac["link"],
        "role": ac["รหัสแอร์"].map(lambda i: "outdoor" if i.startswith("ACU") else "indoor"), "system": ac["system"]})
    cctv = x["CCTV"]
    cam = pd.DataFrame({"id": cctv["ชื่อกล้อง"], "floor": cctv["ชั้น"].map(canon_floor), "raw_floor": cctv["ชั้น"],
                        "device": cctv[[c for c in cctv.columns if c.strip() == "ชื่ออุปกรณ์"][0]], "brand": cctv["ยี่ห้อ"]})
    lift = pd.DataFrame({"id": x["Lift"]["รหัสลิฟต์"], "floors": x["Lift"]["ชั้น"], "brand": x["Lift"]["ยี่ห้อ"],
                         "model": x["Lift"]["Model"], "year": x["Lift"]["ปีที่ติดตั้ง"]}).drop_duplicates("id")
    pumps = pd.concat([pd.DataFrame({"name": x["ระบบปั๊ม"]["ชื่ออุปกรณ์"], "floor": x["ระบบปั๊ม"]["ชั้น"].map(canon_floor),
                                     "brand": x["ระบบปั๊ม"]["ยี่ห้อ"], "model": x["ระบบปั๊ม"]["รุ่น"]}),
                       pd.DataFrame({"name": x["บำบัด"]["ชื่ออุปกรณ์"], "floor": x["บำบัด"]["ชั้น"].map(canon_floor),
                                     "brand": x["บำบัด"]["ยี่ห้อ"], "model": ""})], ignore_index=True)
    light = pd.DataFrame({"floor": x["โคมไฟฟ้า"]["ชั้น"].map(canon_floor), "type": x["โคมไฟฟ้า"]["ชนิด"],
                          "qty": x["โคมไฟฟ้า"]["จำนวน"].map(num)})
    floors = set(ac["floor"].dropna()) | set(cam["floor"].dropna()) | set(pumps["floor"].dropna()) | set(light["floor"].dropna())
    max_floor = max(int(f) for f in floors if f.isdigit())
    building_floors = {str(i) for i in range(1, max_floor + 1)} | {"M1", "M2", "B", "R"}
    return {"ws": ws, "name": BUILDINGS[ws]["name"], "ac": ac, "cam": cam, "lift": lift, "pumps": pumps,
            "light": light, "floors": building_floors, "max_floor": max_floor}
