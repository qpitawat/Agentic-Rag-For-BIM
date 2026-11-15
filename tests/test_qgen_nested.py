"""
ตรวจว่าชุดซ้อน (--nested-shares) ซ้อนกันจริง ไม่ใช้ LLM หรือ Neo4j

  python tests/test_qgen_nested.py <ชุดสัดส่วนต่ำ>/questions.json <ชุดกลาง>/questions.json <ชุดสัดส่วนสูง>/questions.json

ชุดจาก --sweep-pool (มี sweep ใน generation_log.json) ตรวจเพิ่ม: จำนวนต่อประเภทตรงแผน, ไม่มีข้อแนบท้าย,
ข้อปฏิเสธมีคู่อยู่ในชุดเดียวกันมากที่สุดเท่าที่ทำได้ · ใส่คลังเป็นไฟล์แรกได้เพื่อตรวจว่าทุกชุดย่อยมาจากคลัง
"""

import json
import sys
from pathlib import Path


def load(path):
    return {q["query_id"]: q for q in json.loads(Path(path).read_text(encoding="utf-8"))}


def is_attached(q):
    return bool(q["params"].get("attached"))


def main():
    sets = [load(p) for p in sys.argv[1:]]
    failed = 0

    def check(name, ok, detail=""):
        nonlocal failed
        failed += not ok
        print(f"{'✓' if ok else '✗'} {name}" + (f": {detail}" if detail else ""))

    print("ข้อต่อชุด:", [len(s) for s in sets])
    check("ทุกชุดมีจำนวนข้อเท่ากัน", len({len(s) for s in sets}) == 1)

    attached = [{i for i, q in s.items() if is_attached(q)} for s in sets]
    check("ข้อแนบท้ายเหมือนกันทุกชุด", all(a == attached[0] for a in attached), f"{len(attached[0])} ข้อ")

    clean = [{i for i, q in s.items() if not q["must_reject"] and not is_attached(q)} for s in sets]
    rejects = [{i for i, q in s.items() if q["must_reject"]} for s in sets]
    for k in range(len(sets) - 1):
        check(f"ข้อตอบได้ชุด {k + 2} เป็นส่วนย่อยของชุด {k + 1}", clean[k + 1] <= clean[k], f"{len(clean[k + 1])} ⊂ {len(clean[k])}")
        check(f"ข้อปฏิเสธชุด {k + 1} เป็นส่วนย่อยของชุด {k + 2}", rejects[k] <= rejects[k + 1], f"{len(rejects[k])} ⊂ {len(rejects[k + 1])}")

    merged = {}
    same = True
    for s in sets:
        for i, q in s.items():
            key = (q["question"], json.dumps(q["items"], ensure_ascii=False, sort_keys=True))
            same &= merged.setdefault(i, key) == key
    check("query_id เดียวกันเป็นคำถามและเฉลยเดียวกันทุกชุด", same)

    for k, s in enumerate(sets, start=1):
        dangling = [i for i, q in s.items() if q.get("pair_of") and q["pair_of"] not in s]
        check(f"ชุด {k}: ไม่มี pair_of ที่ชี้ออกนอกชุด", not dangling, str(dangling[:3]) if dangling else "")
        base_missing = [i for i, q in s.items() if q.get("contrast_base") and q["contrast_base"] not in s]
        check(f"ชุด {k}: contrast_base อยู่ในชุด", not base_missing)
        pairs = sum(bool(q.get("pair_of")) and q["must_reject"] for q in s.values())
        print(f"  ชุด {k}: ปฏิเสธ {len(rejects[k - 1])} ข้อ, มีคู่ {pairs} ข้อ, ไม่มีคู่ {len(rejects[k - 1]) - pairs} ข้อ")

    # ชุดจาก --sweep-pool: ทุกประเภทต้องมีจำนวนข้อตอบได้และข้อปฏิเสธเท่ากัน และตรงกับแผนใน generation_log.json
    for k, (p, s) in enumerate(zip(sys.argv[1:], sets), start=1):
        log_path = Path(p).with_name("generation_log.json")
        log = json.loads(log_path.read_text(encoding="utf-8")) if log_path.exists() else {}
        sweep = log.get("sweep")
        if not sweep:
            continue
        per = {}
        for q in s.values():
            c = per.setdefault(q["type"], [0, 0])
            c[q["must_reject"]] += 1
        want = sweep["plan_per_type"][str(sweep["share"])] if sweep.get("role") == "subset" else sweep["pool_per_type"]
        ok = all(v == [want["answerable"], want["rejects"]] for v in per.values())
        check(f"ชุด {k}: ทุกประเภทมีตอบได้/ปฏิเสธ = {want['answerable']}/{want['rejects']}", ok,
              "" if ok else json.dumps(per, ensure_ascii=False))
        check(f"ชุด {k}: ไม่มีข้อแนบท้าย", not attached[k - 1])
        # ข้อปฏิเสธที่มีคู่อยู่ในชุด = min(ปฏิเสธ, ตอบได้) ต่อประเภท (มากที่สุดเท่าที่ทำได้)
        best = sum(min(a, r) for a, r in per.values())
        pairs = sum(bool(q.get("pair_of")) and q["must_reject"] for q in s.values())
        check(f"ชุด {k}: ข้อปฏิเสธที่มีคู่ในชุด {pairs} = สูงสุดที่ทำได้ {best}", pairs == best)

    print(f"\nไม่ผ่าน {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
