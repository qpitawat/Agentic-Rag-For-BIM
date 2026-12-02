"""
ทดสอบว่า qgen.verify จับข้อผิดพลาดได้จริง — จงใจทำให้ชุดคำถาม (สำเนา) ผิดหลายแบบ แล้วดูว่าถูกจับครบไหม

  python tests/test_qgen_verify.py Data/QuestionSets/qset_n120_s1/questions.json [<ชุดที่สร้างด้วย --paired>/questions.json]

ถ้าส่งชุดที่สองมา จะทดสอบข้อผิดพลาดของคู่คำถามด้วย
"""

import copy
import json
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC / "src"))


def first(qs, cond):
    return next(q for q in qs if cond(q))


def run_verify(bad, extra_setup=""):
    """รัน verify กับชุดที่ถูกทำให้ผิด คืน {query_id: [check, ...]}"""
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "questions.json"
        p.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
        code = (f"import sys; sys.path.insert(0, 'src'); sys.argv=['v', r'{p}']; from bim_rag.question_gen import common; {extra_setup} "
                f"from bim_rag.question_gen import verify; verify.main()")
        r = subprocess.run([sys.executable, "-c", code], cwd=SRC, capture_output=True, text=True, encoding="utf-8")
        if not (Path(tmp) / "verify_report.json").exists():
            print("verify ล้ม:", r.stderr[-1500:])
            sys.exit(2)
        rep = json.loads((Path(tmp) / "verify_report.json").read_text(encoding="utf-8"))
    flagged = {}
    for i in rep["issues"]:
        if i["severity"] == "fail":
            flagged.setdefault(i["query_id"], []).append(i["check"])
    return flagged


def pair_faults(path):
    """จงใจทำคู่ให้ผิดทีละแบบ แต่ละแบบต้องถูกจับด้วยการตรวจที่ถูกต้อง ไม่ใช่แค่ถูก flag จากเหตุอื่น"""
    qs = json.loads(Path(path).read_text(encoding="utf-8"))
    baseline = run_verify(qs)
    if baseline:
        print("ชุดคู่ต้นฉบับไม่ผ่าน verify:", baseline)
        return False
    by_id = {q["query_id"]: q for q in qs}
    rejects = [q for q in qs if q.get("pair_of") and q["must_reject"]]
    assert len(rejects) >= 10, "ชุดนี้มีคู่น้อยเกินไปสำหรับการทดสอบ"
    bad = copy.deepcopy(qs)
    bad_by_id = {q["query_id"]: q for q in bad}
    planted, used = {}, set()

    def take(cond=lambda q: True):
        for q in rejects:
            if q["query_id"] not in used and cond(q):
                used.add(q["query_id"])
                used.add(q["pair_of"])
                return bad_by_id[q["query_id"]], bad_by_id[q["pair_of"]]
        raise AssertionError("ไม่มีคู่ที่เข้าเงื่อนไขสำหรับ fault นี้")

    rej, _ = take()
    rej["provenance"]["template"] = "f_lift" if rej["provenance"]["template"] != "f_lift" else "f_pump"
    planted[rej["query_id"]] = ("template ของข้อคู่ไม่ตรงกัน", "pair_template")

    rej, ans = take()
    for it in ans["items"]:
        it.update(kind="unanswerable", reason="entity_not_exist")
    ans["must_reject"] = True
    planted[ans["query_id"]] = ("ข้อที่ตอบได้ไม่มีคำตอบจริง (ทุก item กลายเป็นปฏิเสธ)", "pair_kind")

    rej, ans = take(lambda q: q["items"][0]["reason"] == "entity_not_exist" and not by_id[q["pair_of"]]["list_answer"])
    next(i for i in ans["items"] if i["kind"] == "answerable")["value"] = "NOT-THE-REAL-VALUE"
    planted[ans["query_id"]] = ("เฉลยของข้อที่ตอบได้ผิด", "answer_recompute")

    rej, ans = take(lambda q: q["items"][0]["reason"] == "entity_not_exist" and "id" in q["params"]
                    and "id" in by_id[q["pair_of"]]["params"])
    real = ans["params"]["id"]
    rej["question"] = rej["question"].replace(rej["params"]["id"], real)
    rej["params"]["id"] = real
    planted[rej["query_id"]] = ("ข้อปฏิเสธบอกว่าอุปกรณ์ไม่มี แต่จริงๆ มี", "unanswerable_proof")

    rej, _ = take(lambda q: q["items"][0]["reason"] == "floor_not_in_building")
    rej["items"][0]["aspect"] = "indoor AC units on floor 5"
    planted[rej["query_id"]] = ("ข้อปฏิเสธบอกว่าชั้นไม่มี แต่จริงๆ มี", "unanswerable_proof")

    rej, _ = take()
    rej["pair_of"] = "GEN-9998"
    planted[rej["query_id"]] = ("pair_of ชี้ไปข้อที่ไม่มีในชุด", "pair_link")

    rej, ans = take()
    other = next(q for q in bad if q["query_id"] not in used and q["query_id"] != ans["query_id"])
    rej["pair_of"] = other["query_id"]
    planted[rej["query_id"]] = ("คู่ไม่ชี้กลับกัน", "pair_link")

    rej, _ = take()
    rej["no_answer_source"] = "natural" if rej["no_answer_source"] == "constructed" else "constructed"
    planted[rej["query_id"]] = ("no_answer_source ไม่ตรงกับเหตุผล", "pair_source")

    rej, ans = take()
    rej["workspace_ids"] = ["chamchuri_02" if ans["workspace_ids"] != ["chamchuri_02"] else "chamchuri_01"]
    planted[rej["query_id"]] = ("คู่อยู่คนละอาคาร", "pair_cell")

    rej, _ = take(lambda q: q["items"][0]["reason"] == "entity_not_exist")
    fake = rej["params"].get("id") or rej["params"].get("name")
    rej["question"] = f"Could you tell me anything at all about {fake} and the people who operate it?"
    planted[rej["query_id"]] = ("ถ้อยคำไม่ตรงกับข้อคู่", "pair_wording")

    based = [q for q in bad if q.get("contrast_base") and q["query_id"] not in used]
    if based:  # มีเฉพาะชุดซ้อนสัดส่วนสูง
        based[0]["provenance"]["template"] = "f_lift" if based[0]["provenance"]["template"] != "f_lift" else "f_pump"
        planted[based[0]["query_id"]] = ("ข้อปฏิเสธไม่มีคู่ template ไม่ตรงกับข้อที่เป็นฐาน", "pair_template")
        based[1]["contrast_base"] = "GEN-9998"
        planted[based[1]["query_id"]] = ("contrast_base ชี้ไปข้อที่ไม่มีในชุด", "pair_link")

    flagged = run_verify(bad)
    print(f"\n{'query':10} {'ข้อผิดพลาดของคู่ที่จงใจใส่':55} จับได้?")
    caught = 0
    for qid, (what, check) in planted.items():
        ok = check in flagged.get(qid, [])
        caught += ok
        print(f"{qid:10} {what:55} {'✓ ' + check if ok else '✗ ได้ ' + str(flagged.get(qid))}")
    print(f"คู่: จับได้ {caught}/{len(planted)}")
    return caught == len(planted)


def main():
    qs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    bad = copy.deepcopy(qs)
    planted = {}

    q = first(bad, lambda q: q["provenance"]["template"] in ("a_total_btu", "x_total_brand"))
    it = next(i for i in q["items"] if i["kind"] == "answerable")
    it["value"] = str(int(it["value"]) + 1)
    planted[q["query_id"]] = "ตัวเลขเฉลยผิด (+1)"

    q = first(bad, lambda q: q["list_answer"] and sum(i["kind"] == "answerable" for i in q["items"]) >= 2
              and q["query_id"] not in planted)
    q["items"].remove(next(i for i in reversed(q["items"]) if i["kind"] == "answerable"))
    planted[q["query_id"]] = "เฉลยแบบรายการขาดไป 1 ตัว"

    q = first(bad, lambda q: q["provenance"]["template"] in ("f_ac_attr", "f_ac_two_attr", "r_link") and q["query_id"] not in planted)
    it = next(i for i in q["items"] if i["kind"] == "answerable")
    it["value"] = "DAIKIN" if it["value"] != "DAIKIN" else "TRANE"
    planted[q["query_id"]] = "ค่าเฉลยผิด (เปลี่ยนค่า)"

    q = first(bad, lambda q: q["provenance"]["template"] == "u_fake_ac" and q["query_id"] not in planted)
    real = first(qs, lambda x: x["workspace_ids"] == q["workspace_ids"] and not x["provenance"]["template"].startswith("u_")
                 and str(x["params"].get("id", "")).startswith(("FCU-", "ACU-", "AHU-")))["params"]["id"]
    q["params"]["id"] = real
    q["question"] = f"What is the brand of {real}?"
    planted[q["query_id"]] = "บอกว่าอุปกรณ์ไม่มีอยู่ แต่จริงๆ มี"

    q = first(bad, lambda q: q["provenance"]["template"] == "u_total_btu_missing_floor" and q["query_id"] not in planted)
    q["items"][0]["aspect"] = "total BTU on floor 5"
    planted[q["query_id"]] = "บอกว่าชั้นไม่มีในอาคาร แต่จริงๆ มี"

    q = first(bad, lambda q: q["provenance"]["template"] == "u_out_of_scope" and q["query_id"] not in planted)
    q["params"]["thing"] = "projector"
    planted[q["query_id"]] = "บอกว่านอกขอบเขต แต่มีคำนี้ในข้อมูล"

    src = first(bad, lambda q: q["query_id"] not in planted and q["type"] == "Factual")
    dup = copy.deepcopy(src)
    dup["query_id"] = "GEN-9999"
    bad.append(dup)
    planted["GEN-9999"] = "คำถามซ้ำ"

    q = first(bad, lambda q: q["query_id"] not in planted and len(q["items"]) >= 2)
    q["items"] += [{"id": f"x{k}", "kind": "unanswerable", "aspect": f"extra aspect {k}", "reason": "attribute_not_in_data"}
                   for k in range(6 - len(q["items"]))]
    planted[q["query_id"]] = "เกิน 5 item"

    q = first(bad, lambda q: q["query_id"] not in planted and 2 <= len(q["items"]) <= 4)
    q["items"].append(dict(q["items"][-1], id="dup"))
    planted[q["query_id"]] = "item ซ้ำในข้อเดียว"

    from bim_rag.question_gen.common import OUT_OF_SCOPE
    OUT_OF_SCOPE.setdefault("projector", ["projector"])  # ให้ verify รู้จักคำนี้ในการทดสอบ

    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp) / "questions.json"
        p.write_text(json.dumps(bad, ensure_ascii=False), encoding="utf-8")
        code = ("import sys; sys.path.insert(0, 'src'); sys.argv=['v', r'%s']; from bim_rag.question_gen import common; "
                "common.OUT_OF_SCOPE['projector']=['projector']; from bim_rag.question_gen import verify; verify.main()" % p)
        r = subprocess.run([sys.executable, "-c", code], cwd=SRC, capture_output=True, text=True, encoding="utf-8")
        if not (Path(tmp) / "verify_report.json").exists():
            print("verify ล้ม:", r.stderr[-1500:])
            sys.exit(2)
        rep = json.loads((Path(tmp) / "verify_report.json").read_text(encoding="utf-8"))
    flagged = {}
    for i in rep["issues"]:
        flagged.setdefault(i["query_id"], []).append(i["check"])
    print(f"{'query':10} {'ข้อผิดพลาดที่จงใจใส่':40} จับได้?")
    caught = 0
    for qid, what in planted.items():
        ok = qid in flagged
        caught += ok
        print(f"{qid:10} {what:40} {'✓ ' + ','.join(sorted(set(flagged[qid]))) if ok else '✗ ไม่ถูกจับ'}")
    extra = {k: v for k, v in flagged.items() if k not in planted and k != src["query_id"]}
    print(f"\nจับได้ {caught}/{len(planted)} · ข้ออื่นที่ถูก flag (ไม่ได้ตั้งใจใส่ผิด): {extra or 'ไม่มี'}")
    pairs_ok = pair_faults(sys.argv[2]) if len(sys.argv) > 2 else True
    sys.exit(0 if caught == len(planted) and pairs_ok else 1)


if __name__ == "__main__":
    main()
