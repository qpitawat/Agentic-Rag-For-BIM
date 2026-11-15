# Query Plan v2

ปรับจาก v1 ตาม comment การประชุม `Meeting_Summary_01052026.pdf`:

1. **Precision** — คำถามทุกข้อใช้รูป `Wh- / Is / Does` ที่ชัดเจน ไม่กำกวม (ตาม Prof. Fortes & Prof. Prapaporn)
2. **Expected Answer column** — เพิ่มคอลัมน์ `Expected Answer` ในทุกตาราง (ตาม Prof. Prapaporn)
3. **Inverse queries** — ทุก category มีอย่างน้อย 1 ข้อ
4. **Multi-hop queries** — Graph และ Hybrid มีข้อ multi-hop เพิ่ม
5. **Ambiguous queries** — แยกออกเป็น Appendix ไว้ทดสอบ phase หลัง (ตามที่ทีมตกลง)
6. **Capability isolation** — แต่ละ pattern ทดสอบ 1 capability ก่อนค่อยรวม (ตาม Prof. Fortes)

Ground truth ตรวจสอบกับ `database_งานระบบจามจุรี_10.xlsx` ทุกข้อ

---

## หมายเหตุเรื่อง column ในตาราง

| Column | ความหมาย |
|---|---|
| Intent / Operation | สิ่งที่ planner ควรเลือกทำ (output ที่คาดหวังจาก planner — ใช้เทียบกับ planner output จริงตอน eval) |
| Tool: Vector | Operation ที่ส่งไปยัง vector DB / Excel |
| Tool: Graph | Operation ที่ส่งไปยัง graph DB |
| Rationale | หลักฐาน (intermediate evidence) ที่ดึงมาจาก DB เพื่อตอบ |
| **Expected Answer** | คำตอบสุดท้ายที่ระบบควรตอบกลับผู้ใช้ |

---

## 1. Vector Queries (spec / attribute lookup เท่านั้น)

### คำถาม

1. What is the brand of `ACU-1-01`?
2. What is the pump model of `Cold Water Transfer Pump 1`?
3. What is the refrigerant of `ACU-M2-VO1`?
4. What are the brand, refrigerant, and BTU of `AHU-8-15`?
5. **[Inverse]** Which VRV indoor unit IDs have a BTU of `24,900`?

### Plan & Ground Truth

| # | Query | Intent / Operation | Tool: Vector | Tool: Graph | Rationale | Expected Answer |
|---|---|---|---|---|---|---|
| 1 | What is the brand of `ACU-1-01`? | Single-attribute lookup (1 row × 1 col) | `AC_Split`, row `ACU-1-01`, col `ยี่ห้อ` | — | Brand cell yields `TRANE` | `TRANE` |
| 2 | What is the pump model of `Cold Water Transfer Pump 1`? | Single-attribute lookup | `ระบบปั๊ม`, row `Cold Water Transfer Pump 1`, col `รุ่น` | — | Model = `CR45-6A-F-A-E-HQQE` (GRUNDFOS) | `CR45-6A-F-A-E-HQQE` |
| 3 | What is the refrigerant of `ACU-M2-VO1`? | Single-attribute lookup | `AC_VRV`, row `ACU-M2-VO1`, col `ชนิดสารทำความเย็น` | — | DAIKIN VRV outdoor uses `R410A` | `R410A` |
| 4 | What are the brand, refrigerant, and BTU of `AHU-8-15`? | Multi-attribute lookup (1 row × 3 cols) | `AC_Split`, row `AHU-8-15`, cols `ยี่ห้อ` + `ชนิดสารทำความเย็น` + `BTU` | — | All from one row | brand `TRANE`, refrigerant `R22`, BTU `100,000` |
| 5 | **[Inverse]** Which VRV indoor unit IDs have a BTU of `24,900`? | Inverse lookup — filter by attribute, return ID list | `AC_VRV`, filter `BTU = 24900`, return `รหัสแอร์` | — | 57 indoor units มี BTU 24,900 | List of 57 IDs (`FCU-M2-18`, `FCU-M2-19`, `FCU-2-18`, `FCU-3-01`, `FCU-3-02`, `FCU-4-01`…`FCU-4-04`, `FCU-4-07`…`FCU-4-10`, `FCU-4-13`…`FCU-4-14`, และอีก 41 ID ตามแถวที่ตรงเงื่อนไข) |

**Capability isolated ในหมวดนี้:** single-attr lookup, multi-attr lookup, inverse filter

---

## 2. Graph Queries (location / relationship เท่านั้น)

### คำถาม

1. On which floor is `FCU-M2-04` located?
2. Is `CEN88-CAM-1A-01` on floor 1?
3. Does `CEN88-ELIFT-R-8` serve floors 1 to 20?
4. Are `FCU-M2-01` and `FCU-M2-02` on the same floor?
5. **[Inverse]** Which pumps are on the roof floor?
6. **[Multi-hop]** Which lift brands serve floor 15?

### Plan & Ground Truth

| # | Query | Intent / Operation | Tool: Vector | Tool: Graph | Rationale | Expected Answer |
|---|---|---|---|---|---|---|
| 1 | On which floor is `FCU-M2-04` located? | Walk 1 `ContainedIn` edge | — | Node `FCU-M2-04`, `ContainedIn` relationship | Contained in storey `M2` | `M2` |
| 2 | Is `CEN88-CAM-1A-01` on floor 1? | Walk 1 edge, test endpoint | — | Node `CEN88-CAM-1A-01`, `ContainedIn`, test `storey = 1` | Storey equals floor 1 | `True` |
| 3 | Does `CEN88-ELIFT-R-8` serve floors 1 to 20? | Range check — collect `Serves` edges, compare set | — | Node `CEN88-ELIFT-R-8`, all `Serves` edges, verify range covers 1–20 | Served-storey set covers floors 1–20 | `True` (range `1-20` in `Lift` sheet) |
| 4 | Are `FCU-M2-01` and `FCU-M2-02` on the same floor? | Walk 2 edges, compare endpoints | — | Both nodes, `ContainedIn`, compare | Both traverse to storey `M2` | `True` (both on `M2`) |
| 5 | **[Inverse]** Which pumps are on the roof floor? | Inverse — filter graph nodes by 2 conditions | — | Filter `storey = roof` AND `type = Pump` | Roof hosts `Booster Pump 1, 2, 3` | `Booster Pump 1`, `Booster Pump 2`, `Booster Pump 3` |
| 6 | **[Multi-hop]** Which lift brands serve floor 15? | **Hop 1:** find lifts whose `Serves` edges include floor 15 → **Hop 2:** read each lift's `brand` attribute → dedupe | (Hop 2) `Lift` sheet, for each ID, read `ยี่ห้อ` | (Hop 1) Filter lift nodes with `Serves` edge to `storey = 15` → 5 IDs (`R-8`, `R-1`, `R-2`, `R-3`, `R-4`) | All 5 lifts that serve floor 15 → unique brand set | `MITSUBISHI` (only brand) |

**Capability isolated ในหมวดนี้:** location lookup, yes/no verify, range check, two-asset compare, inverse filter, **multi-hop (graph → vector → aggregate)**

---

## 3. Hybrid Queries (Vector + Graph)

### คำถาม

1. **[Null detection]** Which floor-3 rooms have `18,000 BTU` split-type AC units?
2. What are the brand and model of the generator in the basement?
3. Which floor-8 AC units are `TRANE` brand with `100,000 BTU`?
4. Are all Panasonic floor-2 cameras really on floor 2?
5. **[Inverse]** Where are the pumps with model `CR45-6A-F-A-E-HQQE` located?
6. **[Multi-hop]** What are the floors and total BTU of all VRV indoor units linked to outdoor unit `ACU-M2-VO1`?

### Plan & Ground Truth

| # | Query | Intent / Operation | Tool: Vector | Tool: Graph | Rationale | Expected Answer |
|---|---|---|---|---|---|---|
| 1 | **[Null detection]** Which floor-3 rooms have `18,000 BTU` split-type AC units? | Filter Excel; if empty, skip Graph and refuse | `AC_Split`, filter `BTU = 18000` AND `ชนิด = Air Splitype Unit` AND `ชั้น = 3` → empty | (skipped) | No 18,000 BTU split units on floor 3 | `None` — refuse to hallucinate (note: 18,000 BTU split AC อยู่ชั้น `R` เท่านั้น: `FCU-R-01`, `ACU-R-01`) |
| 2 | What are the brand and model of the generator in the basement? | Locate → read spec | `ระบบไฟฟ้า`, row `Generator`, cols `ยี่ห้อ` + `โมเดล` | Filter `storey = B` AND `type = Generator` → 1 node | Basement hosts one generator | brand `STAMFORD`, model `G12K364290` |
| 3 | Which floor-8 AC units are `TRANE` brand with `100,000 BTU`? | Multi-spec list — Excel filter ∩ Graph floor filter | `AC_Split`, filter `ยี่ห้อ = TRANE` AND `BTU = 100000` → candidate IDs | Intersect with `storey = 8` | 12 units on floor 8 | `ACU-8-13`, `AHU-8-13`, `ACU-8-14`, `AHU-8-14`, `ACU-8-15`, `AHU-8-15`, `ACU-8-16`, `AHU-8-16`, `ACU-8-17`, `AHU-8-17`, `ACU-8-18`, `AHU-8-18` |
| 4 | Are all Panasonic floor-2 cameras really on floor 2? | Universal check — filter Excel, verify each in Graph | `CCTV`, filter `ยี่ห้อ = Panasonic` AND `ชื่ออุปกรณ์ = Camera` AND `ชั้น = 2` → 4 IDs | For each camera, `ContainedIn`, verify `storey = 2` | All 4 confirmed on floor 2 | `True` (`CEN88-CAM-2A-01`, `CEN88-CAM-2B-02`, `CEN88-CAM-2B-03`, `CEN88-CAM-2B-04`) |
| 5 | **[Inverse]** Where are the pumps with model `CR45-6A-F-A-E-HQQE` located? | Inverse spec → location set | `ระบบปั๊ม`, filter `รุ่น = CR45-6A-F-A-E-HQQE` → 3 IDs | For each pump, `ContainedIn`, return storey | All 3 Cold Water Transfer Pumps in basement | All 3 pumps (`Cold Water Transfer Pump 1/2/3`) on **basement** |
| 6 | **[Multi-hop]** What are the floors and total BTU of all VRV indoor units linked to outdoor unit `ACU-M2-VO1`? | **Hop 1:** filter `AC_VRV` by `Link unit = ACU-M2-VO1` AND ID starts with `FCU` → FCU list. **Hop 2:** for each FCU, get floor via `ContainedIn`. **Hop 3:** aggregate floors (dedupe) and sum BTU | (Hop 1) `AC_VRV`, filter `Link unit = ACU-M2-VO1` AND `รหัสแอร์ LIKE FCU%` → 10 FCU IDs. (Hop 3) sum BTU column | (Hop 2) For each FCU node, `ContainedIn` → storey set | 10 indoor units, ทั้งหมดอยู่ M2 | Floors: `{M2}` (1 floor). Total BTU: `8 × 39,600 + 2 × 24,900 = 366,600` |

**Capability isolated ในหมวดนี้:** null detection, locate-then-read, multi-spec ∩ floor, universal check, inverse spec→location, **multi-hop (vector → graph → vector aggregate)**

---

## Appendix A: Ambiguous Queries (เก็บไว้ทดสอบ phase หลัง)

ตามที่ทีมตกลงในประชุม — เก็บไว้ทดสอบ "ระบบมี bias ไป interpretation ใดเป็นพิเศษหรือไม่" และ "ระบบขอ clarification กลับมาหรือไม่"

| # | Ambiguous Query | Possible Interpretations |
|---|---|---|
| A1 | Pumps on roof floor? | (a) list all pump IDs, (b) yes/no existence, (c) count |
| A2 | Generator in basement? | (a) yes/no, (b) get brand+model, (c) get full spec |
| A3 | Lift R-8? | (a) get all attributes, (b) location, (c) brand only |
| A4 | AHU-8-15 brand R22? | (a) verify both true, (b) ask which one, (c) confused — refuse |
| A5 | 9000 BTU units? | (a) list all, (b) only VRV, (c) only floor X, (d) count |

---

## Appendix B: BIM-only Queries (ต้องใช้ไฟล์ IFC, แยกชุดต่างหาก)

| # | Query | ต้องอ่านจาก |
|---|---|---|
| B1 | What is the wattage of downlight `L-DL-04`? | `Pset_LightFixtureTypeCommon.TotalWattage` |
| B2 | What is the IFC `GlobalId` of `FCU-M2-04`? | IFC entity `GlobalId` field |
| B3 | How many light fixtures are on floor 1 according to BIM? | Count IFC `IfcLightFixture` entities on storey 1 |

Excel ไม่เก็บ field เหล่านี้ → ต้อง parse IFC ก่อนทดสอบ

---

## สรุปการเปลี่ยนแปลงจาก v1 → v2

| ประเด็น | v1 | v2 |
|---|---|---|
| คำถามรวม | 15 | 17 (Vector 5 + Graph 6 + Hybrid 6) |
| Expected Answer column | ❌ | ✅ |
| Inverse coverage | บางส่วน | ทุก category มี ≥ 1 ข้อ |
| Multi-hop coverage | ❌ | Graph 1 ข้อ + Hybrid 1 ข้อ |
| Ambiguous queries | ทิ้ง | แยกเก็บใน Appendix A |
| BIM-only queries | คอมเมนต์ | แยกเป็น Appendix B |

### Pattern coverage table

| Category | Pattern | v2 query # |
|---|---|---|
| Vector | single-attr lookup | 1, 2, 3 |
| Vector | multi-attr lookup | 4 |
| Vector | inverse filter | 5 |
| Graph | location lookup (1 hop) | 1 |
| Graph | yes/no verify | 2 |
| Graph | range check | 3 |
| Graph | two-asset compare | 4 |
| Graph | inverse (set filter) | 5 |
| Graph | **multi-hop** | 6 |
| Hybrid | null detection | 1 |
| Hybrid | locate-then-read | 2 |
| Hybrid | multi-spec ∩ floor | 3 |
| Hybrid | universal check | 4 |
| Hybrid | inverse spec→location | 5 |
| Hybrid | **multi-hop (vector→graph→aggregate)** | 6 |
