"""
สร้างชุดคำถามอัตโนมัติ (Action Item #3) — ดูการออกแบบที่ docs/question_set_design.md

  python -m qgen.generate --n 120 --seed 1
  python -m qgen.generate --n 300 --seed 7 --out Data/QuestionSets/qset_n300_s7

  python -m qgen.generate --n 210 --seed 31 --paired --full-reject-share 0.33 --attached-share 0.15 --types Factual,Relational,...
  python -m qgen.generate --n 210 --seed 31 --nested-shares 0.10,0.33,0.50 --attached-share 0.15 --types ... --out <ชื่อฐาน>

สัดส่วน: แต่ละประเภทเท่ากัน · คำถามอาคารเดียวกระจายเท่ากันทุกอาคาร
--balanced แบ่งเท่ากันทุกช่อง (ประเภท × อาคาร) ไม่เติมข้ามช่อง · --paired ทำคู่แบบ MuSiQue และเปิด --balanced ให้ด้วย
ถ้าไม่ระบุสองตัวนี้จะใช้วิธีแบ่งแบบเดิม เพื่อให้ชุดเก่าสร้างซ้ำได้เหมือนเดิมทุก byte
กันคำถามซ้ำตั้งแต่ตอนสร้าง (template + ค่าที่สุ่ม และข้อความคำถาม) · เฉลยคำนวณจาก Excel ต้นทาง
ตรวจผลด้วย python -m qgen.verify <out>/questions.json
--mixed-pairs N: คู่ไม่มี/มีประโยคแนบจากข้อเดียวกัน (โหมดแยก ดู qgen/mixed_pairs.py) ไม่ระบุ = ไม่เปลี่ยนพฤติกรรมเดิม
"""

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from bim_rag.config import QUESTION_SETS_DIR

from .common import BUILDINGS, NO_ANSWER_SOURCE, TYPES, load_excel
from .templates import CONTRAST, NO_CONTRAST, TEMPLATES, attach_any, make_contrast

# template ที่คำตอบมีได้ไม่กี่แบบ: เปลี่ยนแค่ชั้นแต่คำตอบเหมือนเดิม = ทดสอบเรื่องเดียวกันซ้ำ → ให้คำตอบเดียวกันได้ครั้งเดียว
ANSWER_LIMITED = {"x_buildings_with_floor", "u_cross_missing_floor", "u_total_btu_missing_floor", "u_out_of_scope",
                  "u_cross_total_missing_floor"}
# จำนวนครั้งที่ลองสุ่มต่อ template ก่อนถือว่า template นั้นหมดคำถามที่ไม่ซ้ำ (สำหรับช่องนี้)
TRIES_PER_TEMPLATE = 25
# โหมด --balanced ไม่ใช้ template ที่ "ต้องปฏิเสธ" เพียงบางส่วน เพราะจะทำให้จำนวนข้อที่ต้องปฏิเสธทั้งข้อต่อช่องไม่ตรงแผน
PARTIAL_UNA = {"u_compare_missing_floor"}
CROSS = "Cross-building"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def canon_params(p):
    """ค่าที่สุ่มในรูปแบบที่ลำดับไม่มีผล (เช่น เทียบชั้น A กับ B = เทียบ B กับ A)"""
    p = {k: (sorted(v) if k in ("floors", "attrs", "buildings") else v) for k, v in p.items() if k != "attached"}
    return json.dumps(p, sort_keys=True, ensure_ascii=False)


def norm_text(t):
    return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()


def spread(total, weights, order):
    """แบ่ง total ตามน้ำหนักด้วยวิธีเศษเหลือมากสุด (เศษเท่ากันไล่ตาม order) — ได้จำนวนต่างกันไม่เกิน 1 เมื่อน้ำหนักเท่ากัน"""
    tw = sum(weights.values())
    if not tw:
        return {c: 0 for c in weights}
    quota = {c: total * w / tw for c, w in weights.items()}
    out = {c: int(v) for c, v in quota.items()}
    rank = {c: i for i, c in enumerate(order)}
    for c in sorted(weights, key=lambda c: (-round(quota[c] - out[c], 9), rank[c]))[:total - sum(out.values())]:
        out[c] += 1
    return out


def cell_table(questions):
    """จำนวนข้อต่อช่อง (ประเภท × อาคาร) พร้อมจำนวนข้อที่ไม่มีคำตอบ"""
    table = {}
    for q_ in questions:
        b = q_["workspace_ids"][0] if len(q_["workspace_ids"]) == 1 else "cross"
        c = table.setdefault(q_["type"], {}).setdefault(b, {"questions": 0, "fully_no_answer": 0, "partly_no_answer": 0,
                                                            "any_no_answer": 0, "pairs": 0})
        una_n = sum(i["kind"] == "unanswerable" for i in q_["items"])
        c["questions"] += 1
        c["fully_no_answer"] += una_n == len(q_["items"])
        c["partly_no_answer"] += 0 < una_n < len(q_["items"])
        c["any_no_answer"] += una_n > 0
        c["pairs"] += bool(q_.get("pair_of")) and una_n == len(q_["items"])
    return table


def question_counts(questions):
    """นับระดับคำถามแยกชัดเจน: ปฏิเสธทั้งข้อ (นับแบบ benchmark) / แนบท้าย / ไม่มีคำตอบบางส่วนจากตัว template เอง / ตอบได้ล้วน"""
    n = max(1, len(questions))
    full = sum(all(i["kind"] == "unanswerable" for i in q_["items"]) for q_ in questions)
    attached = sum(bool(q_["params"].get("attached")) for q_ in questions)
    any_una = sum(any(i["kind"] == "unanswerable" for i in q_["items"]) for q_ in questions)
    out = {"total": len(questions), "fully_no_answer": full, "attached": attached,
           "template_partial_no_answer": any_una - full - attached, "answerable_only": len(questions) - any_una}
    out["fully_no_answer_share"] = round(full / n, 3)
    out["attached_share"] = round(attached / n, 3)
    return out


def no_answer_breakdown(questions):
    """นับที่มาของข้อที่ไม่มีคำตอบตามเหตุผลและตาม natural / constructed พร้อมสัดส่วนที่วัดได้จริง"""
    n = max(1, len(questions))
    una = [i for q_ in questions for i in q_["items"] if i["kind"] == "unanswerable"]
    first_una = lambda q_: next(i for i in q_["items"] if i["kind"] == "unanswerable")  # noqa: E731
    full = [q_ for q_ in questions if all(i["kind"] == "unanswerable" for i in q_["items"])]
    partly = [q_ for q_ in questions if any(i["kind"] == "unanswerable" for i in q_["items"]) and q_ not in full]
    src_of = lambda i: NO_ANSWER_SOURCE[i["reason"]]  # noqa: E731
    by_source = Counter(src_of(i) for i in una)
    return {
        "items_by_reason": dict(Counter(i["reason"] for i in una)),
        "items_by_source": dict(by_source),
        "share_of_no_answer_items_by_source": {k: round(v / max(1, len(una)), 3) for k, v in by_source.items()},
        "fully_no_answer_questions_by_reason": dict(Counter(first_una(q_)["reason"] for q_ in full)),
        "fully_no_answer_questions_by_source": dict(Counter(src_of(first_una(q_)) for q_ in full)),
        "partly_no_answer_questions_by_reason": dict(Counter(first_una(q_)["reason"] for q_ in partly)),
        "partly_no_answer_questions_by_source": dict(Counter(src_of(first_una(q_)) for q_ in partly)),
        "share_of_questions": {"fully_no_answer": round(len(full) / n, 3), "partly_no_answer": round(len(partly) / n, 3),
                               "any_no_answer": round((len(full) + len(partly)) / n, 3)},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120, help="จำนวนคำถามทั้งหมด")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--buildings", default="chamchuri_01,chamchuri_02,chamchuri_03")
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-answer-share", type=float, default=None,
                    help="(นิยามเดิม) สัดส่วนคำถามที่มี 'สิ่งที่ไม่มีในข้อมูล' อย่างน้อย 1 item โดยครึ่งหนึ่งปฏิเสธทั้งข้อ ครึ่งหนึ่งแนบท้าย — "
                         "ค่าเริ่มต้น 0.33 เมื่อไม่ได้ใช้ --paired (สร้างชุดเก่าที่ใช้ค่าเริ่มต้นเดิมซ้ำ ต้องระบุ 0.25 เอง) "
                         "เทียบกับ benchmark ให้ใช้ --full-reject-share")
    ap.add_argument("--unanswerable-share", type=float, default=None,
                    help="(แบบเดิม) สัดส่วนคำถามที่ต้องปฏิเสธทั้งข้อ — ถ้าระบุ จะไม่ใช้ --no-answer-share")
    ap.add_argument("--attach-share", type=float, default=None,
                    help="(แบบเดิม) สัดส่วนคำถามที่มีคำตอบที่จะแนบ item ที่ต้องปฏิเสธต่อท้าย")
    ap.add_argument("--types", default=",".join(TYPES),
                    help="ประเภทคำถามที่ต้องการ (คั่นด้วย ,) เช่น ไม่เอา Cross-building")
    ap.add_argument("--balanced", action="store_true",
                    help="แบ่งจำนวนข้อเท่ากันทุกช่อง (ประเภท × อาคาร) ไม่เติมข้ามช่อง ถ้าหารไม่ลงตัวหรือช่องไม่เต็มจะแจ้ง")
    ap.add_argument("--paired", action="store_true",
                    help="โหมดคู่แบบ MuSiQue (เปิด --balanced ให้ด้วย): ข้อที่ต้องปฏิเสธทั้งข้อสร้างจากข้อที่ตอบได้ในชุด")
    ap.add_argument("--full-reject-share", type=float, default=None,
                    help="สัดส่วนข้อที่ต้องปฏิเสธทั้งข้อของทั้งชุด นับแบบเดียวกับ benchmark (ค่าเริ่มต้นของ --paired คือ 0.33)")
    ap.add_argument("--attached-share", type=float, default=None,
                    help="สัดส่วนข้อที่ตอบได้และมี item ไม่มีคำตอบแนบท้าย ของทั้งชุด แยกจาก --full-reject-share (ค่าเริ่มต้นของ --paired คือ 0.15)")
    ap.add_argument("--nested-shares", default=None,
                    help="สร้างชุดซ้อนกันหลายสัดส่วน เช่น 0.10,0.33,0.50 ได้โฟลเดอร์ <out>_fr10, _fr33, _fr50: ข้อแนบท้ายเหมือนกันทุกชุด "
                         "ข้อที่ตอบได้ของชุดสัดส่วนสูงเป็นส่วนย่อยของชุดสัดส่วนต่ำ")
    ap.add_argument("--sweep-pool", default=None,
                    help="คลังสำหรับ sweep (อาคารเดียว): 'A,R' = ข้อตอบได้ A และข้อปฏิเสธ R ต่อประเภท ข้อปฏิเสธทุกข้อเป็นคู่ "
                         "ดู qgen/sweep_pool.py · ใช้กับ --sweep-shares, --sweep-size")
    ap.add_argument("--sweep-shares", default=None, help="สัดส่วนข้อปฏิเสธของชุดย่อย (ค่าเริ่มต้น 0.10,0.25,0.50,0.75)")
    ap.add_argument("--sweep-size", type=int, default=20, help="จำนวนข้อต่อประเภทของชุดย่อย (ค่าเริ่มต้น 20)")
    ap.add_argument("--mixed-pairs", type=int, default=None,
                    help="คู่แบบผสม (อาคารเดียว): N คู่ต่อประเภท แต่ละคู่คือข้อตอบได้ข้อเดียวกันแบบไม่มี/มีประโยคแนบ item ไม่มีคำตอบ 1 item "
                         "ดู qgen/mixed_pairs.py")
    ap.add_argument("--mixed-smoke", type=int, default=1, help="ชุด <out>_smoke = คู่ลำดับ 1..k ต่อประเภท (ค่าเริ่มต้น 1)")
    args = ap.parse_args()
    if args.mixed_pairs:  # โหมดแยก ไม่ผ่านเส้นทางเดิม
        from .mixed_pairs import run as mixed_run
        return mixed_run(args, (canon_params, norm_text, sha, cell_table, question_counts, no_answer_breakdown, ANSWER_LIMITED))
    if args.sweep_pool:  # โหมดแยก ไม่ผ่านเส้นทางเดิม ชุดเก่าจึงสร้างซ้ำได้เหมือนเดิม
        from .sweep_pool import run as sweep_run
        return sweep_run(args, (canon_params, norm_text, sha, cell_table, question_counts, no_answer_breakdown, ANSWER_LIMITED))
    nested = sorted(float(x) for x in args.nested_shares.split(",")) if args.nested_shares else None
    assert not nested or nested[-1] <= 0.5, "--nested-shares เกิน 0.50 ไม่ได้ เพราะข้อปฏิเสธจะมากกว่าข้อที่ตอบได้"
    # นิยามใหม่: สองตัวเลขแยกกันและนับจากทั้งชุด ใช้เมื่อระบุเอง หรือใช้ --paired โดยไม่ได้ระบุตัวเลือกแบบเดิม
    new_shares = (nested is not None or args.full_reject_share is not None or args.attached_share is not None
                  or (args.paired and args.no_answer_share is None and args.unanswerable_share is None and args.attach_share is None))
    balanced = args.balanced or args.paired or new_shares
    paired = args.paired or nested is not None
    full_reject = nested[-1] if nested else (0.33 if args.full_reject_share is None else args.full_reject_share)
    attached_share = 0.15 if args.attached_share is None else args.attached_share
    if args.no_answer_share is None:
        args.no_answer_share = 0.33

    legacy = args.unanswerable_share is not None or args.attach_share is not None
    if legacy:
        full_share, attach_share = args.unanswerable_share or 0.0, args.attach_share or 0.0
    else:
        # ครึ่งหนึ่งเป็นคำถามที่ต้องปฏิเสธทั้งข้อ อีกครึ่งเป็น item ที่แนบต่อท้ายคำถามปกติ — แล้วเติมให้ถึงเป้าตอนท้าย
        full_share, attach_share = args.no_answer_share / 2, 0.0
    if new_shares:
        full_share, attach_share = full_reject, attached_share
    types = [t.strip() for t in args.types.split(",") if t.strip()]
    assert all(t in TYPES for t in types), f"ประเภทที่รู้จัก: {TYPES}"
    rng = random.Random(args.seed)
    wss = [w.strip() for w in args.buildings.split(",")]
    ALL = {ws: load_excel(ws) for ws in wss}
    out = Path(args.out) if args.out else QUESTION_SETS_DIR / f"qset_n{args.n}_s{args.seed}"

    if not balanced:
        # ช่องคำถาม: ประเภทละเท่ากัน · คำถามอาคารเดียววนอาคาร · ในแต่ละประเภทกำหนดล่วงหน้าว่าข้อไหน "ต้องปฏิเสธทั้งข้อ"
        # (สัดส่วนเท่ากันทุกประเภท) และข้อที่มีคำตอบข้อไหนจะแนบ item ที่ต้องปฏิเสธต่อท้าย
        per_type = {t: args.n // len(types) + (1 if i < args.n % len(types) else 0) for i, t in enumerate(types)}
        slots = []
        for ti, t in enumerate(types):
            n_una = round(per_type[t] * full_share)
            kinds = ["una"] * n_una + ["ans"] * (per_type[t] - n_una)
            rng.shuffle(kinds)
            for k, kind in enumerate(kinds):
                slots.append((t, None if t == "Cross-building" else wss[(k + ti) % len(wss)], kind,
                              kind == "ans" and rng.random() < attach_share))
        rng.shuffle(slots)

    questions, seen_keys, seen_text, seen_answers = [], set(), set(), set()
    used = Counter()
    stats = Counter()

    def try_template(fn, t, ws, want_attach):
        for _ in range(TRIES_PER_TEMPLATE):
            qq = fn(rng, ALL) if t == "Cross-building" else fn(rng, ALL[ws])
            if not qq:
                stats["rejected_by_template_constraint"] += 1
                continue
            key = (fn.__name__, ws, canon_params(qq["params"]))
            base_text = norm_text(qq["question"])  # ก่อนแนบ item ที่ต้องปฏิเสธ — กันคำถามเดิมที่แค่ต่อท้ายต่างกัน
            if key in seen_keys or base_text in seen_text:
                stats["duplicate_prevented"] += 1
                continue
            akey = (fn.__name__, ws, tuple(sorted(str(i.get("value") or i.get("reason")) for i in qq["items"])),
                    qq["params"].get("thing"))
            if fn.__name__ in ANSWER_LIMITED and akey in seen_answers:
                stats["same_answer_prevented"] += 1
                continue
            if want_attach:
                qq["_ws"] = ws or ""
                stats["attached"] += bool(attach_any(rng, qq))
            return qq, key, base_text, akey
        return None

    plan = pairing = None
    unfilled = []
    if balanced:
        # แผนต่อช่อง: คำถามอาคารเดียว = ประเภท × อาคาร, ข้ามอาคาร = 1 ช่องต่อประเภท
        per_t = args.n // len(types)
        cell_n = {(t, b): (per_t if t == CROSS else per_t // len(wss)) for t in types for b in ([None] if t == CROSS else wss)}
        n_planned = sum(cell_n.values())
        order = []  # ไล่ตามแนวทแยง เพื่อให้เศษกระจายเท่ากันทั้งประเภทและอาคาร
        for step in range(len(wss)):
            for ti, t in enumerate(types):
                c = (t, None) if t == CROSS else (t, wss[(ti + step) % len(wss)])
                if c not in order:
                    order.append(c)
        whole_total = round(n_planned * full_share)
        whole = spread(whole_total, cell_n, order)
        whole = {c: min(v, cell_n[c] // 2 if paired else cell_n[c]) for c, v in whole.items()}
        # ข้อที่ไม่อยู่ในคู่และไม่ได้ถูกจองเป็นข้อที่ต้องปฏิเสธ
        free = {c: cell_n[c] - whole[c] * (2 if paired else 1) for c in cell_n}
        if nested:
            attach_total = 0  # ชุดซ้อนมีแผนของตัวเองด้านล่าง
        elif new_shares:
            attach_total = round(attached_share * n_planned)
        else:
            attach_total = (max(0, round(args.no_answer_share * n_planned) - sum(whole.values())) if not legacy
                            else round(attach_share * sum(free.values())))
        attachable = {c: (0 if c[0] == CROSS else free[c]) for c in cell_n}  # คำถามข้ามอาคารแนบ item ท้ายไม่ได้
        attach_plan = spread(min(attach_total, sum(attachable.values())), attachable, order)

        def cell_name(c):
            return f"{c[0]} / {c[1] or 'cross'}"

        notes = []
        if n_planned != args.n:
            notes.append(f"n = {args.n} หารช่องไม่ลงตัว ใช้ {n_planned} ข้อ (ตัดทิ้ง {args.n - n_planned}) ไม่เติมข้ามช่อง")
        if sum(whole.values()) < whole_total:
            notes.append(f"ข้อที่ต้องปฏิเสธทั้งข้อตามเป้า {whole_total} ได้แผน {sum(whole.values())} เพราะแต่ละช่องจุคู่ได้จำกัด")
        if attach_total > sum(attach_plan.values()):
            notes.append(f"แนบ item ตามเป้า {attach_total} ได้แผน {sum(attach_plan.values())} (คำถามข้ามอาคารแนบ item ท้ายไม่ได้)")
        plan = {"n_requested": args.n, "n_planned": n_planned, "dropped_by_rounding": args.n - n_planned,
                "per_cell": {cell_name(c): v for c, v in cell_n.items()},
                "fully_no_answer_plan": {cell_name(c): v for c, v in whole.items()},
                "attach_plan": {cell_name(c): v for c, v in attach_plan.items()}, "notes": notes}
        pairing = {"mode": "contrast pairs" if paired else "off", "pairs_made": 0,
                   "templates_without_contrast": NO_CONTRAST, "contrast_failed_draws": {}, "contrast_way": {}}

        def add(name, t, ws, qq, key, base_text, akey):
            used[name] += 1
            seen_keys.add(key)
            seen_text.add(base_text)
            seen_text.add(norm_text(qq["question"]))
            if name in ANSWER_LIMITED:
                seen_answers.add(akey)
            questions.append({"type": t, "workspace_ids": sorted(ALL) if ws is None else [ws], "template": name, **qq})
            return questions[-1]

        def make_pair(t, ws):
            pool = [f for f in TEMPLATES[t]["ans"] if f.__name__ in CONTRAST]
            rng.shuffle(pool)
            for fn in sorted(pool, key=lambda f: used[f.__name__]):
                name = fn.__name__
                for _ in range(TRIES_PER_TEMPLATE):
                    r = try_template(fn, t, ws, False)
                    if not r:
                        break
                    qq, key, base_text, akey = r
                    if any(i["kind"] == "unanswerable" for i in qq["items"]):
                        continue  # ข้อที่ตอบได้ในคู่ต้องตอบได้ทุก item
                    con, _why = make_contrast(rng, name, ALL if ws is None else ALL[ws], qq)
                    ckey = (name, ws, canon_params(con["params"])) if con else None
                    if not con or ckey in seen_keys or norm_text(con["question"]) in seen_text:
                        pairing["contrast_failed_draws"][name] = pairing["contrast_failed_draws"].get(name, 0) + 1
                        continue
                    a = add(name, t, ws, qq, key, base_text, akey)
                    b = add(name, t, ws, con, ckey, norm_text(con["question"]), None)
                    a["_pair"] = b["_pair"] = pairing["pairs_made"]
                    pairing["pairs_made"] += 1
                    way = con["params"]["contrast"]
                    pairing["contrast_way"][way] = pairing["contrast_way"].get(way, 0) + 1
                    return True
            return False

        def make_single(t, ws, kind):
            pool = [f for f in TEMPLATES[t][kind] if f.__name__ not in PARTIAL_UNA]
            rng.shuffle(pool)
            for fn in sorted(pool, key=lambda f: used[f.__name__]):
                r = try_template(fn, t, ws, False)
                if r:
                    add(fn.__name__, t, ws, *r)
                    return True
            return False

        if nested:
            # ชุดซ้อน: สร้างคลังเดียว แล้วแต่ละสัดส่วนเลือกข้อจากคลังนี้ ข้อเดิมจึงมี query_id และถ้อยคำเดิมทุกชุด
            r_of = {s_: spread(round(s_ * n_planned), cell_n, order) for s_ in nested}
            for lo, hi in zip(nested, nested[1:]):
                assert all(r_of[lo][c] <= r_of[hi][c] for c in cell_n), "แผนข้อปฏิเสธต่อช่องไม่ซ้อนกัน"
            r_max = r_of[nested[-1]]
            # ข้อแนบท้ายคงที่ทุกชุด ไล่เศษจากท้าย เพื่อให้ช่องที่มีข้อปฏิเสธมากได้ข้อแนบท้ายน้อย และยังจับคู่ได้ครบในสัดส่วนกลาง
            att_w = {c: (0 if c[0] == CROSS else cell_n[c] - r_max[c]) for c in cell_n}
            att = spread(min(round(attached_share * n_planned), sum(att_w.values())), att_w, list(reversed(order)))
            core = {c: cell_n[c] - r_max[c] - att[c] for c in cell_n}   # ข้อตอบได้ล้วนที่อยู่ในทุกชุด
            n_pairs = {c: min(r_max[c], core[c]) for c in cell_n}
            n_extra = {c: r_max[c] - n_pairs[c] for c in cell_n}        # ข้อปฏิเสธที่ไม่มีคู่ สร้างจากข้อแนบท้าย
            assert all(n_extra[c] <= att[c] for c in cell_n), "ข้อปฏิเสธที่ไม่มีคู่มากกว่าข้อแนบท้าย"
            attach_plan = att
            n_clean = {c: cell_n[c] - r_of[nested[0]][c] - att[c] - n_pairs[c] for c in cell_n}
            parts = {c: {"clean": [], "rejects": [], "attached": []} for c in cell_n}

            def miss_family(c, kind):
                stats["slot_unfilled"] += 1
                unfilled.append({"type": c[0], "building": c[1] or "cross", "slot": kind})
                print(f"[WARN] เติมช่อง {cell_name(c)} ({kind}) ไม่ได้ เว้นว่างไว้ ไม่เติมจากช่องอื่น", file=sys.stderr)

            def make_attached(c, want_contrast):
                """ข้อแนบท้าย: ถ้า want_contrast สร้างข้อปฏิเสธจากคำถามก่อนแนบด้วย คืน (ข้อแนบท้าย, ข้อปฏิเสธ | None)"""
                t, ws = c
                pool = [f for f in TEMPLATES[t]["ans"] if not want_contrast or f.__name__ in CONTRAST]
                rng.shuffle(pool)
                for fn in sorted(pool, key=lambda f: used[f.__name__]):
                    name = fn.__name__
                    for _ in range(TRIES_PER_TEMPLATE):
                        r = try_template(fn, t, ws, False)
                        if not r:
                            break
                        qq, key, base_text, akey = r
                        if any(i["kind"] == "unanswerable" for i in qq["items"]):
                            continue
                        con = ckey = None
                        if want_contrast:
                            con, _why = make_contrast(rng, name, ALL if ws is None else ALL[ws], qq)
                            ckey = (name, ws, canon_params(con["params"])) if con else None
                            if not con or ckey in seen_keys or norm_text(con["question"]) in seen_text:
                                pairing["contrast_failed_draws"][name] = pairing["contrast_failed_draws"].get(name, 0) + 1
                                continue
                        qq["_ws"] = ws or ""
                        if not attach_any(rng, qq):
                            continue  # template นี้แนบไม่ได้
                        stats["attached"] += 1
                        a_q = add(name, t, ws, qq, key, base_text, akey)
                        c_q = add(name, t, ws, con, ckey, norm_text(con["question"]), None) if con else None
                        if c_q:
                            way = con["params"]["contrast"]
                            pairing["contrast_way"][way] = pairing["contrast_way"].get(way, 0) + 1
                            pairing["unpaired_rejects_from_attached"] = pairing.get("unpaired_rejects_from_attached", 0) + 1
                        return a_q, c_q
                return None

            pair_slots = [c for c, v in n_pairs.items() for _ in range(v)]
            rng.shuffle(pair_slots)
            for c in pair_slots:
                if make_pair(*c):
                    a_q, c_q = questions[-2:]
                    parts[c]["clean"].append(a_q)
                    parts[c]["rejects"].append(c_q)
                else:
                    miss_family(c, "pair")
            attach_slots = [(c, k < n_extra[c]) for c, v in att.items() for k in range(v)]
            rng.shuffle(attach_slots)
            pending_extra = {c: [] for c in cell_n}
            for c, want in attach_slots:
                made = make_attached(c, want)
                if not made:
                    miss_family(c, "attached")
                    continue
                parts[c]["attached"].append(made[0])
                if made[1]:
                    made[1]["_base"] = made[0]
                    pending_extra[c].append(made[1])
            clean_slots = [c for c, v in n_clean.items() for _ in range(v)]
            rng.shuffle(clean_slots)
            for c in clean_slots:
                if make_single(c[0], c[1], "ans"):
                    parts[c]["clean"].append(questions[-1])
                else:
                    miss_family(c, "ans")
            for c in cell_n:  # ข้อปฏิเสธที่มีคู่เข้าชุดก่อน ข้อที่ไม่มีคู่จะเข้าเฉพาะชุดสัดส่วนสูง
                parts[c]["rejects"] += pending_extra[c]
            rng.shuffle(questions)
            for k, q_ in enumerate(questions, start=1):
                q_["_qid"] = f"GEN-{k:04d}"
            for q_ in questions:
                q_["contrast_base"] = q_.pop("_base")["_qid"] if "_base" in q_ else None
            position = {q_["_qid"]: k for k, q_ in enumerate(questions)}

            def family_set(share):
                """คืนอาร์กิวเมนต์ของ finish() สำหรับสัดส่วนนี้ ทำสำเนาทุกข้อเพราะ finish แก้ไขข้อคำถาม"""
                chosen = []
                for c in cell_n:
                    r = r_of[share][c]
                    chosen += parts[c]["rejects"][:r] + parts[c]["attached"]
                    chosen += parts[c]["clean"][:cell_n[c] - r - att[c]]
                chosen.sort(key=lambda q_: position[q_["_qid"]])
                tag = f"fr{round(share * 100):02d}"
                base = Path(args.out) if args.out else QUESTION_SETS_DIR / f"qset_nested_n{args.n}_s{args.seed}"
                info = {"family": base.name, "shares": nested, "this_share": share, "attached_fixed": sum(att.values()),
                        "pairs_available_at_max_share": sum(n_pairs.values()),
                        "unpaired_rejects_at_max_share": sum(n_extra.values()), "pool_size": len(questions)}
                set_plan = {"n_requested": args.n, "n_planned": n_planned, "dropped_by_rounding": args.n - n_planned,
                            "per_cell": {cell_name(c): v for c, v in cell_n.items()},
                            "fully_no_answer_plan": {cell_name(c): v for c, v in r_of[share].items()},
                            "attach_plan": {cell_name(c): v for c, v in att.items()}, "notes": list(notes)}
                unpaired = sum(max(0, r_of[share][c] - n_pairs[c]) for c in cell_n)
                if unpaired:
                    set_plan["notes"].append(f"สัดส่วน {share}: ข้อปฏิเสธ {unpaired} ข้อไม่มีคู่ เพราะข้อตอบได้ล้วนมีไม่พอเมื่อคงข้อแนบท้ายไว้ "
                                             "ข้อเหล่านี้สร้างจากข้อแนบท้าย (ดู contrast_base)")
                return json.loads(json.dumps(chosen, ensure_ascii=False)), base.with_name(f"{base.name}_{tag}"), set_plan, info
        else:
            # ทำคู่ก่อน เพราะข้อที่ตอบได้ในคู่มีเงื่อนไขมากกว่า แล้วค่อยเติมข้อที่เหลือ
            slots = [(*c, "pair" if paired else "una") for c, v in whole.items() for _ in range(v)]
            rng.shuffle(slots)
            rest = [(*c, "ans") for c, v in free.items() for _ in range(v)]
            rng.shuffle(rest)
            for t, ws, kind in slots + rest:
                if not (make_pair(t, ws) if kind == "pair" else make_single(t, ws, kind)):
                    stats["slot_unfilled"] += 1
                    unfilled.append({"type": t, "building": ws or "cross", "slot": kind})
                    print(f"[WARN] เติมช่อง {t} / {ws or 'cross'} ({kind}) ไม่ได้ เว้นว่างไว้ ไม่เติมจากช่องอื่น", file=sys.stderr)

            # แนบ item ที่ไม่มีคำตอบภายในช่องเดียวกันเท่านั้น และไม่แตะข้อในคู่
            positions = list(range(len(questions)))
            rng.shuffle(positions)
            attached_cell = Counter()
            for i in positions:
                q_ = questions[i]
                c = (q_["type"], None if q_["type"] == CROSS else q_["workspace_ids"][0])
                if attached_cell[c] >= attach_plan[c] or "_pair" in q_ or any(it["kind"] == "unanswerable" for it in q_["items"]):
                    continue
                q_["_ws"] = "" if q_["type"] == CROSS else q_["workspace_ids"][0]
                if attach_any(rng, q_):
                    attached_cell[c] += 1
                    stats["attached"] += 1
            short = {cell_name(c): attach_plan[c] - attached_cell[c] for c in attach_plan if attached_cell[c] < attach_plan[c]}
            if short:
                plan["attach_shortfall"] = short
                print(f"[WARN] แนบ item ไม่ครบตามแผนในบางช่อง: {short}", file=sys.stderr)
        rng.shuffle(questions)  # ข้อคู่จะไม่อยู่ติดกัน
    else:
        for t, ws, kind, want_attach in slots:
            made = None
            # template ที่ใช้น้อยที่สุดในประเภทนี้ก่อน (ให้หลากหลาย); ถ้า template ไหนหมดคำถามที่ไม่ซ้ำ ไปตัวถัดไป
            # ถ้าทั้งกลุ่มหมดจริงๆ ค่อยใช้อีกกลุ่ม (ans <-> una) เพื่อไม่ให้ช่องว่าง
            for group in (kind, "una" if kind == "ans" else "ans"):
                pool = list(TEMPLATES[t][group])
                rng.shuffle(pool)
                for fn in sorted(pool, key=lambda f: used[f.__name__]):
                    r = try_template(fn, t, ws, want_attach and group == "ans")
                    if r:
                        made = (fn.__name__, *r)
                        break
                if made:
                    if group != kind:
                        stats["slot_switched_group"] += 1
                    break
            if not made:
                stats["slot_unfilled"] += 1
                print(f"[WARN] เติมช่อง {t}/{ws} ไม่ได้ (ไม่มีคำถามใหม่ที่ไม่ซ้ำ)", file=sys.stderr)
                continue
            name, qq, key, base_text, akey = made
            used[name] += 1
            seen_keys.add(key)
            seen_text.add(base_text)
            seen_text.add(norm_text(qq["question"]))
            if name in ANSWER_LIMITED:
                seen_answers.add(akey)
            questions.append({"type": t, "workspace_ids": sorted(ALL) if ws is None else [ws], "template": name, **qq})

        if not legacy:
            # เติม item ที่ต้องปฏิเสธต่อท้ายคำถามปกติ จนสัดส่วนคำถามที่มีสิ่งที่ไม่มีในข้อมูล = เป้า
            target = round(args.no_answer_share * len(questions))
            have = sum(any(i["kind"] == "unanswerable" for i in q["items"]) for q in questions)
            order = list(range(len(questions)))
            rng.shuffle(order)
            for i in order:
                if have >= target:
                    break
                q_ = questions[i]
                if any(it["kind"] == "unanswerable" for it in q_["items"]):
                    continue
                q_["_ws"] = q_["workspace_ids"][0] if len(q_["workspace_ids"]) == 1 else ""
                if attach_any(rng, q_):
                    stats["attached"] += 1
                    have += 1

    def finish(questions, out, set_plan, nested_info=None):
        out.mkdir(parents=True, exist_ok=True)
        pair_ids = {}
        for n, qq in enumerate(questions, start=1):
            qq["query_id"] = qq.get("_qid") or f"GEN-{n:04d}"
            if "_pair" in qq:
                pair_ids.setdefault(qq["_pair"], []).append(qq["query_id"])
            for k, it in enumerate(qq["items"], start=1):
                it["id"] = f"i{k}"
            qq["must_reject"] = all(it["kind"] == "unanswerable" for it in qq["items"])
            qq["provenance"] = {"template": qq.pop("template"), "seed": args.seed, "source": "Excel (qgen.common.load_excel)"}
        for qq in questions:
            qq.setdefault("hops", 1)
        fields = ["query_id", "type", "domain", "workspace_ids", "question", "items", "list_answer",
                  "must_reject", "hops", "params", "entity", "provenance"]
        if balanced:  # field ใหม่มีเฉพาะโหมดใหม่ ชุดเก่าจึงยังเหมือนเดิมทุก byte
            fields += ["pair_of", "no_answer_source"] + (["contrast_base"] if nested else [])
            for qq in questions:
                una_items = [i for i in qq["items"] if i["kind"] == "unanswerable"]
                ids = pair_ids.get(qq.get("_pair"), [])
                qq["pair_of"] = next((i for i in ids if i != qq["query_id"]), None)
                qq["no_answer_source"] = NO_ANSWER_SOURCE[una_items[0]["reason"]] if una_items else None
        questions = [{k: qq[k] for k in fields} for qq in questions]

        (out / "questions.json").write_text(json.dumps(questions, ensure_ascii=False, indent=1), encoding="utf-8")
        items = [it for qq in questions for it in qq["items"]]
        log = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(["python -m qgen.generate"] + sys.argv[1:]),
            "n_requested": args.n, "question_counts": question_counts(questions), "n_generated": len(questions), "seed": args.seed,
            "per_type": dict(Counter(q["type"] for q in questions)),
            "per_building": dict(Counter(q["workspace_ids"][0] if len(q["workspace_ids"]) == 1 else "cross" for q in questions)),
            "per_domain": dict(Counter(q["domain"] for q in questions)),
            "items": {"answerable": sum(i["kind"] == "answerable" for i in items),
                      "unanswerable": sum(i["kind"] == "unanswerable" for i in items)},
            "fully_unanswerable_questions": sum(q["must_reject"] for q in questions),
            "questions_with_any_no_answer_item": sum(any(i["kind"] == "unanswerable" for i in q["items"]) for q in questions),
            "no_answer_share_measured": round(sum(any(i["kind"] == "unanswerable" for i in q["items"]) for q in questions)
                                              / max(1, len(questions)), 3),
            "per_hops": dict(Counter(str(q["hops"]) for q in questions)),
            "max_items_per_question": max(len(q["items"]) for q in questions),
            "generation_stats": dict(stats),
            "cell_table": cell_table(questions),
            "no_answer_breakdown": no_answer_breakdown(questions),
            "balance": set_plan,
            "nested": nested_info,
            "unfilled_slots": unfilled,
            "pairing": pairing,
            "questions_with_attached_unanswerable": stats["attached"],
            "settings": {"no_answer_share": None if legacy or new_shares else args.no_answer_share,
                         "full_reject_share": full_reject if new_shares else None, "attached_share": attached_share if new_shares else None, "fully_unanswerable_share": full_share,
                         "attach_share": attach_share, "types": types, "balanced": balanced, "paired": paired},
            "per_template": dict(used),
            "sources_sha256": {ws: {"excel": sha(BUILDINGS[ws]["excel"])} for ws in wss},
            "code_sha256": {p.name: sha(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))},
        }
        (out / "generation_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({k: log[k] for k in ("n_generated", "no_answer_share_measured", "per_hops", "per_type", "per_building", "items", "fully_unanswerable_questions",
                                              "max_items_per_question", "generation_stats", "question_counts")}, ensure_ascii=False, indent=1))
        print("ตารางต่อช่อง (ข้อทั้งหมด / ไม่มีคำตอบทั้งข้อ / บางส่วน / คู่):")
        for t, row in log["cell_table"].items():
            print(f"  {t:15}", "  ".join(f"{b}: {c['questions']}/{c['fully_no_answer']}/{c['partly_no_answer']}/{c['pairs']}" for b, c in sorted(row.items())))
        print("ที่มาของข้อที่ไม่มีคำตอบ:", json.dumps(log["no_answer_breakdown"], ensure_ascii=False))
        if set_plan:
            for note in set_plan["notes"]:
                print("[WARN]", note, file=sys.stderr)
        elif stats["slot_switched_group"] or stats["slot_unfilled"]:
            print(f"[WARN] โหมดเดิม: ช่องที่ใช้ template อีกกลุ่มแทน {stats['slot_switched_group']}, ช่องที่เติมไม่ได้ {stats['slot_unfilled']}", file=sys.stderr)
        print("->", out)

    if nested:
        for sh in nested:
            finish(*family_set(sh))
    else:
        out.mkdir(parents=True, exist_ok=True)
        finish(questions, out, plan)


if __name__ == "__main__":
    main()
