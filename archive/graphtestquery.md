# Graph Query Test Design

## หลักคิด

Schema สองแบบมี trade-off ต่างกัน — 5 ข้อแรกให้ Consolidated ได้เปรียบ, 5 ข้อหลังให้ Decomposed ได้เปรียบ

---

## Consolidated — เด่นเมื่อ "ถามหลายอย่างเกี่ยวกับ node เดียว"

Properties ทุกอย่างอยู่บน node เดียว → **1 MATCH คืนทุกอย่าง ไม่ต้อง traverse เลย**

```
(:Asset {name, floor, brand, cooling_capacity_btu, refrigerant_type, ...})
         ↑ ทุก property อยู่ที่นี่
```

| Q | คำถาม | ทำไม Consolidated ได้เปรียบ |
|---|---|---|
| C1 | "What are all the specs of FCU-M2-04?" | 1 node touch คืน 5+ props ทันที |
| C2 | "Which DAIKIN ACs are in the building? Show floor and BTU." | `WHERE a.brand='DAIKIN' RETURN a.floor, a.cooling_capacity_btu` — inline |
| C3 | "Which R410A ACs have BTU above 30000?" | 2 conditions บน node เดียว ไม่ต้อง join |
| C4 | "How many Panasonic cameras are there?" | `WHERE a.brick_class='Camera' AND a.brand='Panasonic'` — 1-pass count |
| C5 | "Compare FCU-M2-01 and FCU-M2-02 — BTU, brand, refrigerant?" | 2 nodes, flat props return ตรง ไม่ traverse |

**Cypher ตัวอย่าง (C3):**
```cypher
MATCH (a:Asset {workspace_id: $workspace_id})
WHERE a.refrigerant_type = 'R410A'
  AND toInteger(a.cooling_capacity_btu) > 30000
RETURN a.name, a.floor, a.cooling_capacity_btu
```

---

## Decomposed — เด่นเมื่อ "ถามว่าใครมีค่าเดียวกัน"

ถ้า Asset หลายตัวมี `floor = "M2"` → ทุกตัวชี้ไปที่ **Property node เดียวกัน**

```
Asset A ──┐
Asset B ──┼──[:HAS_PROPERTY {key:'floor'}]──► (:Property {value:'M2'})
Asset C ──┘
           ↑ pivot จากตรงนี้ออกมาได้ทันที ไม่ต้อง scan Asset ทุกตัว
```

| Q | คำถาม | ทำไม Decomposed ได้เปรียบ |
|---|---|---|
| D1 | "What equipment is on floor M2?" | หา Property node `floor='M2'` → traverse ออกมาเลย |
| D2 | "Which floor has the most cameras? Top 3." | นับ incoming edges ของแต่ละ floor Property node |
| D3 | "Which ACs share the same outdoor unit as FCU-M2-04?" | pivot ผ่าน shared acu_id Property node |
| D4 | "How many pumps are in the basement?" | หา Property node `floor='ใต้ดิน'` → count connections |
| D5 | "What other equipment is on the same floor as CEN88-CAM-1A-01?" | หา floor Property ของ CAM-1A-01 → traverse ออกหา siblings |

**Cypher ตัวอย่าง (D5 — Decomposed pivot):**
```cypher
// หา floor Property node ของ CEN88-CAM-1A-01 แล้ว traverse ออกหา siblings
MATCH (cam:Asset {workspace_id: $workspace_id})-[:TAG]->(t)
WHERE t.value = 'CEN88-CAM-1A-01'
MATCH (cam)-[:HAS_PROPERTY {key: 'floor'}]->(floor_node)
MATCH (floor_node)<-[:HAS_PROPERTY {key: 'floor'}]-(sibling)
WHERE sibling <> cam
RETURN sibling.brick_class, floor_node.value AS floor
LIMIT 50
```

**Cypher ตัวอย่าง (D5 — Consolidated ต้องทำ 2 ขั้น):**
```cypher
MATCH (cam:Asset {workspace_id: $workspace_id})
WHERE cam.tag = 'CEN88-CAM-1A-01'
WITH cam.floor AS target_floor
MATCH (a:Asset {workspace_id: $workspace_id})
WHERE a.floor = target_floor AND a.tag <> 'CEN88-CAM-1A-01'
RETURN a.name, a.brick_class, a.floor LIMIT 50
```

---

## สรุป

| ถามแบบไหน | ใช้แบบไหน |
|---|---|
| "X มีสเปคอะไรบ้าง?" | Consolidated |
| "แอร์ยี่ห้อ A ที่มี BTU B?" | Consolidated |
| "ใครอยู่ชั้นเดียวกับ X?" | Decomposed |
| "ชั้นไหนมีอุปกรณ์เยอะสุด?" | Decomposed |
| "ตัวไหนใช้ outdoor unit เดียวกับ X?" | Decomposed |
