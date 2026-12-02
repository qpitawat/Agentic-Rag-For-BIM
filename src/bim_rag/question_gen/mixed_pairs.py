"""
คู่คำถามแบบผสม (item-level): ข้อตอบได้ข้อเดียวกัน 2 แบบ — ไม่มีประโยคแนบ (clean) กับมีประโยคแนบ (attached)
เรียกผ่าน qgen.generate --mixed-pairs

  python -m qgen.generate --mixed-pairs 9 --seed 2027 --buildings chamchuri_01 \
      --types Factual,Relational,Multi-hop,Aggregation,Comparison,Existence,Lifecycle \
      --out Data/QuestionSets/qset_mixed63_s2027

ต่อประเภท (อาคารเดียว) สร้าง N คู่:
  clean    = ข้อตอบได้จาก template ประเภทนั้น ทุก item ตอบได้
  attached = clean ทุกตัวอักษร + ประโยคแนบ " Also, what is the <X> of <Y>?" ที่เป็น item ไม่มีคำตอบ 1 item
             item เดิมเหมือนเดิมทุกตัว (เฉลยเดียวกัน) item ที่แนบเป็นคำถามแยกต่างหาก ไม่อยู่ในการรวม/เปรียบเทียบ
  เหตุผลของ item ที่แนบมาจากตัวแนบที่มีอยู่ (templates.attach_missing_attr / attach_floor_attr):
    attribute_not_in_data        — คำถามที่มีอุปกรณ์หลัก (ถาม attribute ที่ข้อมูลไม่มี เช่น serial number)
    floor_attribute_not_in_data  — คำถามระดับชั้นที่ไม่มีอุปกรณ์หลัก (ถามข้อมูลระดับชั้นที่ข้อมูลไม่มี)
  แต่ละรอบสุ่มผู้สมัครจากทุก template ของประเภทนั้น แล้วเลือกคู่ที่เหตุผลถูกใช้น้อยสุดในประเภท (เสมอกัน = template ที่ใช้น้อยสุด)
  เหตุผลจึงกระจายใกล้เคียงกันเท่าที่ template ของประเภทนั้นอนุญาต

mixed_rank: ลำดับคู่ในประเภท เรียงวนตามเหตุผล · ชุด <out>_smoke = คู่ที่ mixed_rank <= --mixed-smoke (ค่าเริ่มต้น 1 คู่ต่อประเภท)
ถ้าประเภทใดได้ไม่ครบ N คู่ จะแจ้งและบันทึกใน generation_log.json (mixed.shortfall) ไม่เติมข้ามประเภท
โหมดนี้ไม่แตะเส้นทางเดิมของ generate.py ชุดเก่าจึงสร้างซ้ำได้เหมือนเดิม
"""

import copy
import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from bim_rag.config import QUESTION_SETS_DIR

from .common import BUILDINGS, NO_ANSWER_SOURCE, load_excel
from .templates import TEMPLATES, attach_floor_attr, attach_missing_attr

TRIES_PER_TEMPLATE = 25
MAX_ROUNDS_WITHOUT_PAIR = 3  # รอบที่ไม่มีผู้สมัครเลยติดกันกี่รอบจึงถือว่าประเภทนั้นหมด


def attach_one(rng, qq, ws):
    """แนบ item ไม่มีคำตอบ 1 item ให้สำเนาของ qq คืน (สำเนา, เหตุผล) หรือ None ถ้าแนบไม่ได้"""
    att = copy.deepcopy(qq)
    att["_ws"] = ws
    if not (attach_missing_attr(rng, att, k_max=1) or attach_floor_attr(rng, att)):
        return None
    att.pop("_ws", None)
    extra = att["items"][len(qq["items"]):]
    assert len(extra) == 1 and extra[0]["kind"] == "unanswerable"
    return att, extra[0]["reason"]


def run(args, helpers):
    canon_params, norm_text, sha, cell_table, question_counts, no_answer_breakdown, answer_limited = helpers
    n_pairs = int(args.mixed_pairs)
    wss = [w.strip() for w in args.buildings.split(",")]
    assert len(wss) == 1, "--mixed-pairs ใช้อาคารเดียว (--buildings chamchuri_01)"
    ws = wss[0]
    types = [t.strip() for t in args.types.split(",") if t.strip()]
    assert "Cross-building" not in types, "--mixed-pairs ไม่รองรับ Cross-building"
    rng = random.Random(args.seed)
    D = load_excel(ws)
    seen_keys, seen_text, seen_answers = set(), set(), set()
    used = Counter()
    stats = Counter()

    def try_template(fn):
        for _ in range(TRIES_PER_TEMPLATE):
            qq = fn(rng, D)
            if not qq:
                stats["rejected_by_template_constraint"] += 1
                continue
            if any(i["kind"] == "unanswerable" for i in qq["items"]):
                stats["template_has_unanswerable_item"] += 1
                continue
            key = (fn.__name__, ws, canon_params(qq["params"]))
            base_text = norm_text(qq["question"])
            if key in seen_keys or base_text in seen_text:
                stats["duplicate_prevented"] += 1
                continue
            akey = (fn.__name__, ws, tuple(sorted(str(i.get("value")) for i in qq["items"])), qq["params"].get("thing"))
            if fn.__name__ in answer_limited and akey in seen_answers:
                stats["same_answer_prevented"] += 1
                continue
            return qq, key, base_text, akey
        return None

    per_type, shortfall = {}, {}
    for t in types:
        reasons = Counter()
        pairs = []
        dry = 0
        while len(pairs) < n_pairs and dry < MAX_ROUNDS_WITHOUT_PAIR:
            pool = list(TEMPLATES[t]["ans"])
            rng.shuffle(pool)
            cands = []
            for fn in sorted(pool, key=lambda f: used[f.__name__]):
                r = try_template(fn)
                if not r:
                    continue
                qq, key, base_text, akey = r
                a = attach_one(rng, qq, ws)
                if not a:
                    stats["attach_not_possible"] += 1
                    continue
                att, reason = a
                if norm_text(att["question"]) in seen_text:
                    stats["duplicate_prevented"] += 1
                    continue
                cands.append((fn.__name__, qq, att, reason, key, base_text, akey))
            if not cands:
                dry += 1
                continue
            dry = 0
            name, qq, att, reason, key, base_text, akey = min(cands, key=lambda c: (reasons[c[3]], used[c[0]]))
            used[name] += 1
            seen_keys.add(key)
            seen_text.update({base_text, norm_text(att["question"])})
            if name in answer_limited:
                seen_answers.add(akey)
            reasons[reason] += 1
            pairs.append(({"type": t, "workspace_ids": [ws], "template": name, **qq, "mixed_role": "clean"},
                          {"type": t, "workspace_ids": [ws], "template": name, **att, "mixed_role": "attached"}, reason))
        if len(pairs) < n_pairs:
            shortfall[t] = {"pairs_needed": n_pairs, "pairs_made": len(pairs)}
            print(f"[WARN] {t}: ทำคู่ได้ {len(pairs)}/{n_pairs} ไม่เติมข้ามประเภท", file=sys.stderr)
        by_reason = defaultdict(list)
        for p in pairs:
            by_reason[p[2]].append(p)
        order_r = sorted(by_reason, key=lambda r_: (-len(by_reason[r_]), r_))
        ordered = []
        while any(by_reason.values()):
            for r_ in order_r:
                if by_reason[r_]:
                    ordered.append(by_reason[r_].pop(0))
        for k, (a, b, _r) in enumerate(ordered, start=1):
            a["mixed_rank"] = b["mixed_rank"] = k
            a["_mpair"] = b["_mpair"] = (t, k)
        per_type[t] = ordered

    questions = [q_ for t in types for a, b, _ in per_type[t] for q_ in (a, b)]
    rng.shuffle(questions)
    for n, q_ in enumerate(questions, start=1):
        q_["query_id"] = f"GEN-{n:04d}"
        for k, it in enumerate(q_["items"], start=1):
            it["id"] = f"i{k}"
        q_["must_reject"] = all(it["kind"] == "unanswerable" for it in q_["items"])
        q_["provenance"] = {"template": q_.pop("template"), "seed": args.seed, "source": "Excel (qgen.common.load_excel)"}
        q_.setdefault("hops", 1)
        una_items = [i for i in q_["items"] if i["kind"] == "unanswerable"]
        q_["no_answer_source"] = NO_ANSWER_SOURCE[una_items[0]["reason"]] if una_items else None
    ids = defaultdict(list)
    for q_ in questions:
        ids[q_["_mpair"]].append(q_["query_id"])
    for q_ in questions:
        q_["mixed_pair_of"] = next(i for i in ids[q_["_mpair"]] if i != q_["query_id"])
    fields = ["query_id", "type", "domain", "workspace_ids", "question", "items", "list_answer", "must_reject", "hops",
              "params", "entity", "provenance", "pair_of", "no_answer_source", "mixed_pair_of", "mixed_role", "mixed_rank"]
    out_qs = [{**{k: q_.get(k) for k in fields}} for q_ in questions]

    def reason_table(qs):
        tab = defaultdict(Counter)
        for q_ in qs:
            if q_["mixed_role"] == "attached":
                r_ = next(i["reason"] for i in q_["items"] if i["kind"] == "unanswerable")
                tab[q_["type"]][r_] += 1
        return {t: dict(tab[t]) for t in types if t in tab}

    out = Path(args.out) if args.out else QUESTION_SETS_DIR / f"qset_mixed_s{args.seed}"
    info = {"pairs_per_type_planned": n_pairs, "smoke_rank_max": args.mixed_smoke, "shortfall": shortfall}

    def write(qs, folder, role):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "questions.json").write_text(json.dumps(qs, ensure_ascii=False, indent=1), encoding="utf-8")
        log = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(["python -m qgen.generate"] + sys.argv[1:]),
            "seed": args.seed, "building": ws, "n_generated": len(qs), "question_counts": question_counts(qs),
            "pairs_per_type": {t: sum(1 for q_ in qs if q_["type"] == t and q_["mixed_role"] == "clean") for t in types},
            "pairs_total": sum(q_["mixed_role"] == "clean" for q_ in qs),
            "attached_reason_table": reason_table(qs),
            "attached_aspects": dict(Counter(i["aspect"].split(" of ")[0] for q_ in qs for i in q_["items"]
                                             if i["kind"] == "unanswerable")),
            "cell_table": cell_table(qs), "no_answer_breakdown": no_answer_breakdown(qs),
            "per_template": dict(Counter(q_["provenance"]["template"] for q_ in qs if q_["mixed_role"] == "clean")),
            "mixed": {**info, "role": role}, "generation_stats": dict(stats),
            "sources_sha256": {ws: {"excel": sha(BUILDINGS[ws]["excel"])}},
            "code_sha256": {p.name: sha(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))},
        }
        (folder / "generation_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        return log

    log = write(out_qs, out, "full")
    smoke = [q_ for q_ in out_qs if q_["mixed_rank"] <= args.mixed_smoke]
    write(smoke, out.with_name(f"{out.name}_smoke"), "smoke")
    print(json.dumps({k: log[k] for k in ("n_generated", "pairs_total", "pairs_per_type", "attached_reason_table")},
                     ensure_ascii=False, indent=1))
    print("->", out, "| smoke:", len(smoke) // 2, "คู่")
    if shortfall:
        print("[WARN] ไม่ครบตามแผน:", json.dumps(shortfall, ensure_ascii=False), file=sys.stderr)
