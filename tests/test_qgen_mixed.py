"""
ทดสอบโหมด --mixed-pairs ของ qgen ไม่ใช้ LLM หรือ Neo4j

  python tests/test_qgen_mixed.py Data/QuestionSets/qset_mixed63_s2027/questions.json [--regression]

1) คุณสมบัติของคู่ในชุดจริง: ทุกข้อมีคู่ 1 คู่, clean ตอบได้ทุก item, attached = clean + " Also, ..." + item ไม่มีคำตอบ 1 item,
   item เดิมเหมือนกัน, ไม่มีข้อปฏิเสธทั้งข้อ, ชุด _smoke มาจากชุดเต็มและมีคู่ครบ
2) verify จับคู่ที่จงใจทำให้ผิดได้ (ใช้ run_verify จาก test_qgen_verify)
3) --regression: สร้างชุดเก่า 2 ชุด (qset_pool231_s2026 จาก --sweep-pool และ qset_single_n210_s31 จาก --nested-shares ซึ่งผ่าน
   attach_any) ใหม่ด้วยโค้ดปัจจุบัน แล้วเทียบ questions.json กับไฟล์ที่เก็บไว้ทุก byte — ยืนยันว่าค่าเริ่มต้นไม่เปลี่ยน
"""

import copy
import filecmp
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC / "tests"))
from test_qgen_verify import run_verify  # noqa: E402

TYPES = "Factual,Relational,Multi-hop,Aggregation,Comparison,Existence,Lifecycle"
REGRESSION = [
    ("qset_pool231_s2026", ["--sweep-pool", "18,15", "--sweep-shares", "0.10,0.25,0.50,0.75", "--sweep-size", "20",
                            "--seed", "2026", "--buildings", "chamchuri_01", "--types", TYPES], ["", "_fr10", "_fr75"]),
    ("qset_single_n210_s31", ["--n", "210", "--seed", "31", "--types", TYPES, "--nested-shares", "0.10,0.33,0.50",
                              "--attached-share", "0.15"], ["_fr10", "_fr33", "_fr50"]),
]

failed = 0


def check(name, ok, detail=""):
    global failed
    failed += not ok
    print(f"{'✓' if ok else '✗'} {name}" + (f": {detail}" if detail else ""))


def invariants(path):
    qs = json.loads(Path(path).read_text(encoding="utf-8"))
    by = {q["query_id"]: q for q in qs}
    roles = [q.get("mixed_role") for q in qs]
    check("ทุกข้อมี mixed_role", all(roles), f"{len(qs)} ข้อ")
    check("clean = attached", roles.count("clean") == roles.count("attached"), f"{roles.count('clean')} คู่")
    check("ทุกข้อชี้คู่ที่ชี้กลับ", all(by[q["mixed_pair_of"]]["mixed_pair_of"] == q["query_id"] for q in qs))
    check("ไม่มีข้อปฏิเสธทั้งข้อ", not any(q["must_reject"] for q in qs))
    bad = []
    for q in qs:
        if q["mixed_role"] != "attached":
            continue
        c = by[q["mixed_pair_of"]]
        n = len(c["items"])
        ok = (q["question"].startswith(c["question"] + " Also, ")
              and all(i["kind"] == "answerable" for i in c["items"])
              and [(i["aspect"], i.get("value")) for i in q["items"][:n]] == [(i["aspect"], i.get("value")) for i in c["items"]]
              and len(q["items"]) == n + 1 and q["items"][-1]["kind"] == "unanswerable")
        if not ok:
            bad.append(q["query_id"])
    check("attached = clean + item ไม่มีคำตอบ 1 item", not bad, str(bad[:5]))
    smoke = Path(path).parent.with_name(Path(path).parent.name + "_smoke") / "questions.json"
    if smoke.exists():
        sq = json.loads(smoke.read_text(encoding="utf-8"))
        sid = {q["query_id"] for q in sq}
        check("ชุด smoke มาจากชุดเต็ม (query_id/คำถามเดียวกัน)",
              all(q["query_id"] in by and by[q["query_id"]]["question"] == q["question"] for q in sq), f"{len(sq)} ข้อ")
        check("ชุด smoke มีคู่ครบในชุด", all(q["mixed_pair_of"] in sid for q in sq))
    return qs


def mutations(qs):
    att = next(q for q in qs if q["mixed_role"] == "attached")
    cid = att["mixed_pair_of"]
    cases = []

    def case(name, fn, want_id, want_check):
        bad = copy.deepcopy(qs)
        b = {q["query_id"]: q for q in bad}
        fn(b)
        cases.append((name, bad, want_id, want_check))

    case("ข้อความ attached ไม่ขึ้นต้นด้วยข้อความ clean", lambda b: b[att["query_id"]].update(question="X " + att["question"]),
         att["query_id"], "mixed_wording")
    case("เปลี่ยนเฉลยของ item เดิมใน attached",
         lambda b: b[att["query_id"]]["items"][0].update(value="WRONG-VALUE"), att["query_id"], "mixed_items")
    case("แนบ item ไม่มีคำตอบ 2 item",
         lambda b: b[att["query_id"]]["items"].append(dict(b[att["query_id"]]["items"][-1], id="i9")), att["query_id"], "mixed_items")
    case("clean มี item ไม่มีคำตอบ",
         lambda b: b[cid]["items"].append(dict(b[att["query_id"]]["items"][-1], id="i9")), cid, "mixed_kind")
    case("คู่ไม่ชี้กลับ", lambda b: b[cid].update(mixed_pair_of="GEN-9999"), cid, "mixed_link")
    case("ค่าที่สุ่มต่างกัน", lambda b: b[att["query_id"]]["params"].update(_tamper=1), att["query_id"], "mixed_params")
    for name, bad, want_id, want_check in cases:
        flagged = run_verify(bad)
        check(f"verify จับได้: {name}", want_check in flagged.get(want_id, []), str(flagged.get(want_id, [])))
    flagged = run_verify(qs)
    check("ชุดจริงไม่มี fail", not flagged, str(list(flagged.items())[:3]))


def regression():
    with tempfile.TemporaryDirectory() as tmp:
        for name, argv, suffixes in REGRESSION:
            out = Path(tmp) / name
            r = subprocess.run([sys.executable, str(SRC / "scripts" / "build_question_set.py"), *argv, "--out", str(out)], cwd=SRC,
                               capture_output=True, text=True, encoding="utf-8")
            if r.returncode not in (0,):
                check(f"สร้าง {name} ใหม่ได้", False, r.stderr[-500:])
                continue
            for s in suffixes:
                new, old = out.with_name(out.name + s) / "questions.json", SRC / "Data/QuestionSets" / f"{name}{s}" / "questions.json"
                check(f"{name}{s} เหมือนไฟล์ที่เก็บไว้ทุก byte", new.exists() and filecmp.cmp(new, old, shallow=False))


def main():
    path = next(a for a in sys.argv[1:] if not a.startswith("--"))
    qs = invariants(path)
    mutations(qs)
    if "--regression" in sys.argv:
        regression()
    print(f"\nไม่ผ่าน {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
