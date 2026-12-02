"""
คลังคำถามสำหรับ sweep สัดส่วนข้อที่ไม่มีคำตอบ (เฟส 4 ของงานรายงาน 2) — เรียกผ่าน qgen.generate --sweep-pool

  python -m qgen.generate --sweep-pool 18,15 --sweep-shares 0.10,0.25,0.50,0.75 --sweep-size 20 --seed 41 \
      --buildings chamchuri_01 --types Factual,Relational,Multi-hop,Aggregation,Comparison,Existence,Lifecycle \
      --out Data/QuestionSets/qset_pool231_s41

ต่อประเภท (อาคารเดียว): ข้อตอบได้ A ข้อ (ทุก item ตอบได้ ไม่มีข้อแนบท้าย) + ข้อปฏิเสธทั้งข้อ R ข้อ ซึ่งทุกข้อเป็นคู่แบบ MuSiQue
ของข้อตอบได้ในคลัง (ทำคู่ด้วย CONTRAST เดิม) ข้อตอบได้ที่เหลือ A − R ข้อไม่มีคู่

ชุดย่อยของสัดส่วน s ขนาด m ต่อประเภท: ข้อปฏิเสธ round(s·m) ข้อแรก + ข้อตอบได้ m − round(s·m) ข้อแรก ตามลำดับ (sweep_rank)
  ข้อตอบได้: ลำดับ 1..R คือข้อที่มีคู่ (ตามลำดับคู่) แล้วจึงข้อไม่มีคู่ -> ชุดสัดส่วนสูงเป็นส่วนย่อยของชุดสัดส่วนต่ำ
  ข้อปฏิเสธ: ลำดับตามคู่ -> ชุดสัดส่วนต่ำเป็นส่วนย่อยของชุดสัดส่วนสูง และข้อปฏิเสธในชุดมีคู่อยู่ในชุดเดียวกันมากที่สุดเท่าที่ทำได้
  ลำดับคู่เรียงแบบวนตามเหตุผล (round robin) เพื่อให้ชุดเล็กมีเหตุผลหลากหลาย

การกระจายเหตุผล: ตอนทำคู่ ลองทุกวิธีของ template นั้น แล้วเลือกวิธีที่เหตุผลถูกใช้น้อยที่สุดในประเภทนั้น (ใกล้เคียงกันเท่าที่ template รองรับ)
ไม่เติมข้ามประเภทหรือข้ามอาคาร ถ้าไม่พอจะแจ้งและบันทึกใน generation_log.json (sweep.shortfall) แล้วจบด้วย exit code 2
โหมดนี้ไม่แตะเส้นทางเดิมของ generate.py ชุดเก่าจึงสร้างซ้ำได้เหมือนเดิม
"""

import json
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime

from bim_rag.config import QUESTION_SETS_DIR

from .common import BUILDINGS, NO_ANSWER_SOURCE, load_excel
from .templates import CONTRAST, TEMPLATES

TRIES_PER_TEMPLATE = 25


def run(args, helpers):
    canon_params, norm_text, sha, cell_table, question_counts, no_answer_breakdown, answer_limited = helpers
    n_ans, n_rej = (int(x) for x in args.sweep_pool.split(","))
    assert n_rej <= n_ans, "ข้อปฏิเสธต้องไม่มากกว่าข้อตอบได้ (ทุกข้อปฏิเสธต้องมีคู่)"
    shares = sorted(float(x) for x in (args.sweep_shares or "0.10,0.25,0.50,0.75").split(","))
    size = args.sweep_size
    plan = {s: (size - round(s * size), round(s * size)) for s in shares}
    for s, (a, r) in plan.items():
        assert a <= n_ans and r <= n_rej, f"สัดส่วน {s}: ต้องการตอบได้ {a} / ปฏิเสธ {r} ต่อประเภท เกินคลัง {n_ans}/{n_rej}"
    wss = [w.strip() for w in args.buildings.split(",")]
    assert len(wss) == 1, "--sweep-pool ใช้อาคารเดียว (--buildings chamchuri_01)"
    ws = wss[0]
    types = [t.strip() for t in args.types.split(",") if t.strip()]
    assert "Cross-building" not in types, "--sweep-pool ไม่รองรับ Cross-building"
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
            key = (fn.__name__, ws, canon_params(qq["params"]))
            base_text = norm_text(qq["question"])
            if key in seen_keys or base_text in seen_text:
                stats["duplicate_prevented"] += 1
                continue
            akey = (fn.__name__, ws, tuple(sorted(str(i.get("value") or i.get("reason")) for i in qq["items"])),
                    qq["params"].get("thing"))
            if fn.__name__ in answer_limited and akey in seen_answers:
                stats["same_answer_prevented"] += 1
                continue
            return qq, key, base_text, akey
        return None

    def add(name, t, qq, key, base_text, akey):
        used[name] += 1
        seen_keys.add(key)
        seen_text.add(base_text)
        seen_text.add(norm_text(qq["question"]))
        if name in answer_limited and akey:
            seen_answers.add(akey)
        q_ = {"type": t, "workspace_ids": [ws], "template": name, **qq}
        return q_

    def reason_of(q_):
        return next(i["reason"] for i in q_["items"] if i["kind"] == "unanswerable")

    per_type = {}
    shortfall = {}
    contrast_way = Counter()
    for t in types:
        reasons = Counter()
        pairs = []
        while len(pairs) < n_rej:
            made = False
            pool = [f for f in TEMPLATES[t]["ans"] if f.__name__ in CONTRAST]
            rng.shuffle(pool)
            for fn in sorted(pool, key=lambda f: used[f.__name__]):
                name = fn.__name__
                for _ in range(TRIES_PER_TEMPLATE):
                    r = try_template(fn)
                    if not r:
                        break
                    qq, key, base_text, akey = r
                    if any(i["kind"] == "unanswerable" for i in qq["items"]):
                        continue
                    ways = list(CONTRAST[name])
                    rng.shuffle(ways)
                    cands = []
                    for way in ways:
                        con = way(rng, D, qq)
                        if not con:
                            continue
                        ckey = (name, ws, canon_params(con["params"]))
                        if ckey in seen_keys or norm_text(con["question"]) in seen_text:
                            continue
                        cands.append((con, ckey))
                    if not cands:
                        stats["contrast_failed_draws"] += 1
                        continue
                    con, ckey = min(cands, key=lambda c: reasons[reason_of(c[0])])  # เหตุผลที่ใช้น้อยสุดก่อน (เสมอกัน = ลำดับสุ่ม)
                    a = add(name, t, qq, key, base_text, akey)
                    b = add(name, t, con, ckey, norm_text(con["question"]), None)
                    reasons[reason_of(b)] += 1
                    contrast_way[con["params"]["contrast"]] += 1
                    pairs.append((a, b))
                    made = True
                    break
                if made:
                    break
            if not made:
                break
        extras = []
        while len(extras) < n_ans - n_rej:
            made = False
            pool = list(TEMPLATES[t]["ans"])
            rng.shuffle(pool)
            for fn in sorted(pool, key=lambda f: used[f.__name__]):
                r = try_template(fn)
                if r and not any(i["kind"] == "unanswerable" for i in r[0]["items"]):
                    extras.append(add(fn.__name__, t, *r))
                    made = True
                    break
            if not made:
                break
        if len(pairs) < n_rej or len(extras) < n_ans - n_rej:
            shortfall[t] = {"pairs_needed": n_rej, "pairs_made": len(pairs),
                            "extra_answerable_needed": n_ans - n_rej, "extra_answerable_made": len(extras)}
            print(f"[WARN] {t}: ทำคู่ได้ {len(pairs)}/{n_rej}, ข้อตอบได้เพิ่ม {len(extras)}/{n_ans - n_rej} ไม่เติมข้ามประเภท",
                  file=sys.stderr)
        # เรียงคู่แบบวนตามเหตุผล: เหตุผลที่มีมากก่อน แล้วไล่ตามลำดับที่สร้าง
        by_reason = defaultdict(list)
        for p in pairs:
            by_reason[reason_of(p[1])].append(p)
        order_r = sorted(by_reason, key=lambda r_: (-len(by_reason[r_]), r_))
        ordered = []
        while any(by_reason.values()):
            for r_ in order_r:
                if by_reason[r_]:
                    ordered.append(by_reason[r_].pop(0))
        for k, (a, b) in enumerate(ordered, start=1):
            a["sweep_rank"], b["sweep_rank"] = k, k
            a["_pair"] = b["_pair"] = (t, k)
        for k, e in enumerate(extras, start=len(ordered) + 1):
            e["sweep_rank"] = k
        per_type[t] = {"answerable": [a for a, _ in ordered] + extras, "rejects": [b for _, b in ordered]}

    questions = [q_ for t in types for q_ in per_type[t]["answerable"] + per_type[t]["rejects"]]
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
    partner = {}
    for q_ in questions:
        if "_pair" in q_:
            partner.setdefault(q_["_pair"], []).append(q_["query_id"])
    fields = ["query_id", "type", "domain", "workspace_ids", "question", "items", "list_answer", "must_reject", "hops",
              "params", "entity", "provenance", "pair_of", "no_answer_source", "sweep_rank"]
    for q_ in questions:
        ids = partner.get(q_.get("_pair"), [])
        q_["pair_of"] = next((i for i in ids if i != q_["query_id"]), None)
    pool_out = [{k: q_[k] for k in fields} for q_ in questions]

    out = QUESTION_SETS_DIR / f"qset_pool_s{args.seed}" if not args.out else __import__("pathlib").Path(args.out)
    subsets = {}
    for s, (a_n, r_n) in plan.items():
        tag = f"fr{round(s * 100):02d}"
        ids = {q_["query_id"] for q_ in pool_out
               if (q_["must_reject"] and q_["sweep_rank"] <= r_n) or (not q_["must_reject"] and q_["sweep_rank"] <= a_n)}
        subsets[tag] = {"share": s, "per_type": {"answerable": a_n, "rejects": r_n},
                        "query_ids": [q_["query_id"] for q_ in pool_out if q_["query_id"] in ids]}

    def reason_table(qs):
        tab = defaultdict(Counter)
        for q_ in qs:
            if q_["must_reject"]:
                r_ = next(i["reason"] for i in q_["items"] if i["kind"] == "unanswerable")
                tab[q_["type"]][f"{r_}/{NO_ANSWER_SOURCE[r_]}"] += 1
        return {t: dict(c) for t, c in tab.items()}

    def write(qs, folder, info):
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "questions.json").write_text(json.dumps(qs, ensure_ascii=False, indent=1), encoding="utf-8")
        log = {
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "command": " ".join(["python -m qgen.generate"] + sys.argv[1:]),
            "seed": args.seed, "building": ws, "n_generated": len(qs), "question_counts": question_counts(qs),
            "per_type": dict(Counter(q_["type"] for q_ in qs)),
            "per_type_answerable_rejects": {t: {"answerable": sum(1 for q_ in qs if q_["type"] == t and not q_["must_reject"]),
                                                "rejects": sum(1 for q_ in qs if q_["type"] == t and q_["must_reject"])} for t in types},
            "reject_reason_table": reason_table(qs),
            "pairs_in_set": sum(1 for q_ in qs if q_["must_reject"] and q_["pair_of"]),
            "cell_table": cell_table(qs), "no_answer_breakdown": no_answer_breakdown(qs),
            "per_template": dict(Counter(q_["provenance"]["template"] for q_ in qs)),
            "sweep": info, "generation_stats": dict(stats), "contrast_way": dict(contrast_way),
            "sources_sha256": {ws: {"excel": sha(BUILDINGS[ws]["excel"])}},
            "code_sha256": {p.name: sha(p) for p in sorted(Path(__file__).resolve().parent.glob("*.py"))},
        }
        (folder / "generation_log.json").write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding="utf-8")
        return log

    info = {"pool_per_type": {"answerable": n_ans, "rejects": n_rej}, "subset_size_per_type": size,
            "shares": shares, "plan_per_type": {str(s): {"answerable": a, "rejects": r} for s, (a, r) in plan.items()},
            "shortfall": shortfall}
    log = write(pool_out, out, {**info, "role": "pool"})
    (out / "subsets.json").write_text(json.dumps(subsets, ensure_ascii=False, indent=1), encoding="utf-8")
    for tag, sub in subsets.items():
        keep = set(sub["query_ids"])
        qs = [dict(q_, pair_of=q_["pair_of"] if q_["pair_of"] in keep else None) for q_ in pool_out if q_["query_id"] in keep]
        write(qs, out.with_name(f"{out.name}_{tag}"), {**info, "role": "subset", "tag": tag, "share": sub["share"]})
    print(json.dumps({k: log[k] for k in ("n_generated", "per_type_answerable_rejects", "reject_reason_table", "pairs_in_set")},
                     ensure_ascii=False, indent=1))
    for tag, sub in subsets.items():
        print(tag, len(sub["query_ids"]), "ข้อ")
    print("->", out)
    if shortfall:
        print("[WARN] คลังไม่ครบตามแผน:", json.dumps(shortfall, ensure_ascii=False), file=sys.stderr)
        sys.exit(2)
