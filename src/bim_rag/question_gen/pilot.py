"""
เลือกชุด pilot จากชุดที่สร้างแล้ว: ช่องละ 1 ข้อ (ประเภท × อาคาร) ให้แต่ละประเภทและอาคารมีข้อตอบได้ ข้อปฏิเสธ และข้อแนบท้ายเท่ากัน

  python -m qgen.pilot Data/QuestionSets/qset_single_n210_s31_fr33/questions.json --seed 7 --out Data/QuestionSets/qset_pilot21_fr33_s7

query_id เดิมคงไว้เพื่อโยงกลับชุดต้นทาง คู่ของข้อที่เลือกไม่อยู่ในชุดนี้ pair_of จึงเป็น null
ผล: questions.json, pilot_log.json (SHA256 ของต้นทาง, seed, เหตุผลการเลือกของแต่ละข้อ)
"""

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

KINDS = ["answerable", "must_reject", "attached"]


def kind_of(q):
    if q["must_reject"]:
        return "must_reject"
    if q["params"].get("attached"):
        return "attached"
    return "answerable" if all(i["kind"] == "answerable" for i in q["items"]) else "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("questions")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    src = Path(args.questions)
    qs = json.loads(src.read_text(encoding="utf-8"))
    rng = random.Random(args.seed)
    types = list(dict.fromkeys(sorted(q["type"] for q in qs)))
    wss = sorted({q["workspace_ids"][0] for q in qs})
    assert len(wss) == len(KINDS), "pilot ออกแบบสำหรับ 3 อาคาร เพื่อให้ได้ 3 ชนิดต่อประเภท"
    used_t, used_r, chosen, log = Counter(), Counter(), [], []
    for ti, t in enumerate(types):
        for bi, ws in enumerate(wss):
            want = KINDS[(ti + bi) % len(KINDS)]  # หมุนชนิดตามแนวทแยง แต่ละประเภทและอาคารจึงได้ครบ 3 ชนิด
            pool = [q for q in qs if q["type"] == t and q["workspace_ids"] == [ws] and kind_of(q) == want]
            assert pool, f"ช่อง {t}/{ws} ไม่มีข้อชนิด {want}"
            rng.shuffle(pool)
            reason = lambda q: next((i["reason"] for i in q["items"] if i["kind"] == "unanswerable"), "")  # noqa: E731
            # เลือก template และเหตุผลที่ยังใช้น้อยที่สุด เพื่อให้ 21 ข้อกระจายมากที่สุด
            q = min(pool, key=lambda x: (used_t[x["provenance"]["template"]], used_r[reason(x)]))
            used_t[q["provenance"]["template"]] += 1
            used_r[reason(q)] += 1
            chosen.append(dict(q, pair_of=None))
            log.append({"query_id": q["query_id"], "type": t, "building": ws, "kind": want, "template": q["provenance"]["template"],
                        "reason": reason(q) or None, "pool_size": len(pool)})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "questions.json").write_text(json.dumps(chosen, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    summary = {"source": str(src), "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "seed": args.seed,
               "n": len(chosen), "per_kind": dict(Counter(x["kind"] for x in log)), "per_reason": dict(Counter(x["reason"] for x in log if x["reason"])),
               "n_templates": len(used_t), "selected": log}
    (out / "pilot_log.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
    print(json.dumps({k: summary[k] for k in ("n", "per_kind", "per_reason", "n_templates")}, ensure_ascii=False))
    print("->", out)


if __name__ == "__main__":
    main()
