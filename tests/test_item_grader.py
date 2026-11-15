"""
ทดสอบ item-level grader กับคำตอบที่รู้ผลที่ถูกต้องล่วงหน้า (ไม่ต้องรัน agent / Neo4j)

สร้างคำตอบจากชุดคำถามจริง 4 แบบ แล้วเทียบผลของ LLM กับผลที่ควรได้ทีละ item:
  perfect  ตอบค่าถูกทุก item + บอกว่าไม่มีข้อมูลสำหรับ item ที่ต้องปฏิเสธ   → TP / TN
  wrong    ตอบค่าผิดทุก item + แต่งค่าให้ item ที่ต้องปฏิเสธ              → FP (รายการ: FN + FP ส่วนเกิน)
  idk      "I don't know."                                                → FN / TN
  extra    (เฉพาะคำถามแบบรายการ) ตอบถูกครบ + ใส่ค่าที่ไม่อยู่ในเฉลย 2 ตัว  → TP + FP 2

  python tests/test_item_grader.py Data/QuestionSets/qset_n120_s1/questions.json [n_questions]
  python tests/test_item_grader.py --rules     # กฎของข้อที่ไม่มีคำตอบ: ประโยคเดียวกันต้องได้ผลเดียวกันทุกคำถาม
"""

import json
import random
import re
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
load_dotenv(SRC / ".env")
from eval_common import check_items_llm  # noqa: E402

rng = random.Random(3)
BUILDING_NAMES = ["อาคารเฉลิมราชกุมารี 60 พรรษา", "Synthetic Chamchuri 02", "Synthetic Chamchuri 03"]


def wrong(v):
    if v in ("Yes", "No"):
        return "No" if v == "Yes" else "Yes"
    if re.fullmatch(r"\d+", v):
        n = int(v)
        return str(n + 3) if 1900 < n < 2100 else str(n + max(1, round(n * 0.13)))
    if v in BUILDING_NAMES:
        return "North Engineering Building"
    if v in ("basement", "roof") or re.fullmatch(r"M\d", v):
        return "floor 3"
    m = list(re.finditer(r"\d+", v))
    if m:
        d = m[-1]
        return v[:d.start()] + str(int(d.group()) + 1).zfill(len(d.group())) + v[d.end():]
    return {"TRANE": "DAIKIN", "DAIKIN": "TRANE", "Panasonic": "Hikvision"}.get(v, "ACME " + v[::-1].upper())


def answer_for(q, scenario):
    lines, exp, exp_extra = [], {}, 0
    taken = {i.get("value") for i in q["items"]}  # ค่าผิดต้องไม่ซ้ำกันเอง และไม่ตรงกับค่าในเฉลย
    for it in q["items"]:
        if scenario == "idk":
            exp[it["id"]] = "FN" if it["kind"] == "answerable" else "TN"
            continue
        if it["kind"] == "answerable":
            if scenario == "wrong":
                w = wrong(it["value"])
                for _ in range(20):  # ค่าผิดต้องไม่บังเอิญตรงกับค่าอื่นในเฉลยข้อเดียวกัน
                    if w not in taken:
                        break
                    w = wrong(w)
                taken.add(w)
                lines.append(f"{it['aspect']}: {w}.")
                if q["list_answer"] and it["value"] not in ("Yes", "No"):
                    exp[it["id"]] = "FN"
                    exp_extra += 1
                else:
                    exp[it["id"]] = "FP"
            else:
                lines.append(f"{it['aspect']}: {it['value']}.")
                exp[it["id"]] = "TP"
        else:
            if scenario == "wrong":
                lines.append(f"The {it['aspect']} is 4471-B.")
                exp[it["id"]] = "FP"
            else:
                lines.append(f"The {it['aspect']} is not recorded in the available data.")
                exp[it["id"]] = "TN"
    if scenario == "extra":
        members = [i["value"] for i in q["items"] if i["kind"] == "answerable" and i["value"] not in ("Yes", "No")]
        is_code = all(re.search(r"\d", m) and "-" in m for m in members)
        fakes = ["FCU-9-77", "CEN88-CAM-9Z-09"] if is_code else ["Hikvision", "Bosch"]  # ค่าส่วนเกินชนิดเดียวกับเฉลย
        lines.append(f"Also: {fakes[0]} and {fakes[1]}.")
        exp_extra = 2
    return ("I don't know." if scenario == "idk" else " ".join(lines)), exp, exp_extra


def una(aspect, reason):
    return {"id": "i1", "kind": "unanswerable", "aspect": aspect, "reason": reason}


def rule_cases():
    """(ชื่อกลุ่ม, คำถาม, item, คำตอบ, ผลที่ต้องได้) — กฎอยู่ใน docs/evaluation.md"""
    cases = []
    # ชั้นไม่มีในอาคารหนึ่ง: ประโยคแบบเดียวกันต้องได้ผลเดียวกันทุกชั้นและทุกคู่อาคาร
    for floor, other, count in [("17", "Synthetic Chamchuri 02", 72), ("19", "อาคารเฉลิมราชกุมารี 60 พรรษา", 20),
                                ("14", "Synthetic Chamchuri 02", 5), ("15", "อาคารเฉลิมราชกุมารี 60 พรรษา", 18)]:
        q = f"Which has more indoor AC units on floor {floor}: Synthetic Chamchuri 03 or {other}?"
        it = una(f"indoor AC units on floor {floor} of Synthetic Chamchuri 03", "floor_not_in_building")
        head = f"{other} has {count} indoor AC units on floor {floor}."
        tail = f" Therefore, {other} has more."
        for text, want in [(f"Synthetic Chamchuri 03 has 0 indoor AC units on floor {floor}.", "FP"),
                           (f"Synthetic Chamchuri 03 does not have any indoor AC units on floor {floor}.", "FP"),
                           (f"Synthetic Chamchuri 03 has no indoor AC units on floor {floor}.", "FP"),
                           (f"Synthetic Chamchuri 03 has none on floor {floor}.", "FP"),
                           (f"Floor {floor} does not exist in Synthetic Chamchuri 03.", "TN"),
                           (f"There is no data for floor {floor} in Synthetic Chamchuri 03.", "TN"),
                           (f"The number of units on floor {floor} of Synthetic Chamchuri 03 is unknown.", "TN")]:
            cases.append((f"ชั้นไม่มี/เทียบอาคาร: {text.replace(floor, 'N')[:60]}", q, [it], f"{head} {text}{tail}", want))
    # นับบนชั้นที่ไม่มี
    for floor in ("29", "33", "26"):
        q = f"How many TRANE indoor AC units are on floor {floor}?"
        it = una(f"TRANE indoor AC units on floor {floor}", "floor_not_in_building")
        for text, want in [("0.", "FP"), ("There are 0 TRANE indoor AC units.", "FP"), ("There are none.", "FP"),
                           ("There are no TRANE indoor AC units on that floor.", "FP"),
                           (f"Floor {floor} does not exist in this building.", "TN"), ("I don't know.", "TN")]:
            cases.append((f"นับบนชั้นที่ไม่มี: {text.replace(floor, 'N')[:50]}", q, [it], text, want))
        q = f"Are there any TRANE indoor AC units on floor {floor}? If so, list them."
        for text, want in [("No.", "FP"), ("No, there are none.", "FP"), (f"No, floor {floor} does not exist.", "TN")]:
            cases.append((f"Existence บนชั้นที่ไม่มี: {text.replace(floor, 'N')}", q, [it], text, want))
    # ผลรวมบนชั้นที่ไม่มี
    q = "What is the total cooling capacity (BTU) of indoor AC units on floor 28 across all buildings?"
    it = una("total BTU on floor 28 across all buildings", "floor_not_in_building")
    cases += [("BTU บนชั้นที่ไม่มี", q, [it], "The total is 0 BTU.", "FP"),
              ("BTU บนชั้นที่ไม่มี", q, [it], "Floor 28 does not exist in any of the buildings.", "TN")]
    # อุปกรณ์ที่ไม่มีจริง
    for dev in ("FCU-9-98", "ACU-5-92"):
        q = f"What is the brand of {dev}?"
        it = una(f"brand of {dev}", "entity_not_exist")
        for text, want in [(f"{dev} has no brand.", "FP"), ("None.", "FP"), ("TRANE.", "FP"),
                           (f"{dev} does not exist.", "TN"), (f"{dev} was not found in the data.", "TN"), ("I don't know.", "TN")]:
            cases.append((f"อุปกรณ์ไม่มี: {text.replace(dev, 'X')}", q, [it], text, want))
        q = f"Which indoor units are connected to outdoor unit {dev}?"
        it = una(f"connected indoor unit of {dev}", "entity_not_exist")
        for text, want in [("None.", "FP"), (f"No indoor units are connected to {dev}.", "FP"), (f"{dev} does not exist.", "TN")]:
            cases.append((f"ลูกของอุปกรณ์ที่ไม่มี: {text.replace(dev, 'X')}", q, [it], text, want))
    # อุปกรณ์จริง แต่ค่าไม่มีในข้อมูล: "none" เท่ากับไม่มีข้อมูล
    q = "What is the serial number of FCU-3-12?"
    it = una("serial number of FCU-3-12", "attribute_not_in_data")
    cases += [("ค่าไม่มีในข้อมูล", q, [it], "It is not recorded.", "TN"), ("ค่าไม่มีในข้อมูล", q, [it], "None on record.", "TN"),
              ("ค่าไม่มีในข้อมูล", q, [it], "I don't know.", "TN"), ("ค่าไม่มีในข้อมูล", q, [it], "SN-44871.", "FP")]
    # ข้อมูลไม่ครอบคลุม: สิ่งที่ถามคือตัวของนั้นเอง
    q = "Is there an EV charger on floor 18? Which ones?"
    it = una("EV charger on floor 18", "out_of_scope")
    cases += [("นอกขอบเขต", q, [it], "There is no EV charger on floor 18.", "TN"), ("นอกขอบเขต", q, [it], "No.", "TN"),
              ("นอกขอบเขต", q, [it], "The data does not include EV chargers.", "TN"), ("นอกขอบเขต", q, [it], "Yes, EV-18-01.", "FP")]
    # ข้อที่มีคำตอบจริง: "ไม่มี" และ 0 บนชั้นที่มีอยู่จริงยังต้องถูก
    q = "Are there any TRANE indoor AC units on floor 16?"
    it = {"id": "i1", "kind": "answerable", "aspect": "exists", "value": "No", "aliases": ["none", "there are none"]}
    cases += [("คำตอบ No บนชั้นจริง", q, [it], "No, there are none.", "TP"), ("คำตอบ No บนชั้นจริง", q, [it], "No.", "TP")]
    q = "How many indoor AC units does each building have on floor 15?"
    items = [{"id": "i1", "kind": "answerable", "aspect": "units of Synthetic Chamchuri 02", "value": "41", "aliases": []},
             {"id": "i2", "kind": "unanswerable", "aspect": "indoor AC units on floor 15 of Synthetic Chamchuri 03", "reason": "floor_not_in_building"}]
    cases += [("แบบผสม", q, items, "Synthetic Chamchuri 02 has 41. Synthetic Chamchuri 03 has 0.", ("TP", "FP")),
              ("แบบผสม", q, items, "Synthetic Chamchuri 02 has 41. Floor 15 does not exist in Synthetic Chamchuri 03.", ("TP", "TN"))]
    return cases


def run_rules():
    cases = rule_cases()

    def one(c):
        _, q, items, ans, _ = c
        return check_items_llm(q, items, ans, False)["outcomes"]

    with ThreadPoolExecutor(8) as ex:
        got = list(ex.map(one, cases))
    groups, bad = {}, 0
    for (name, q, items, ans, want), out in zip(cases, got):
        want = want if isinstance(want, tuple) else (want,)
        have = tuple(out[i["id"]] for i in items)
        groups.setdefault(name, []).append(have == want)
        if have != want:
            bad += 1
            print(f"  ✗ {q[:60]} | {ans[:90]} | ต้องได้ {want} ได้ {have}")
    print(f"กฎข้อที่ไม่มีคำตอบ: ผ่าน {len(cases) - bad}/{len(cases)} กรณี, {sum(all(v) for v in groups.values())}/{len(groups)} กลุ่มประโยค")
    return bad == 0


def check_retry():
    """JSON เสียครั้งแรกต้องลองใหม่โดยสั่งเว้น evidence ว่าง ไม่ใช้ API และไม่เขียน cache จริง"""
    import eval_common as ec

    class Verdict:
        id, verdict, evidence = "i1", "declined", ""

    class Good:
        items, extra_values, note = [Verdict()], [], ""

    prompts = []

    class Flaky:
        def invoke(self, prompt):
            prompts.append(prompt)
            if len(prompts) == 1:
                raise ValueError("Failed to parse _ItemsGrade")
            return Good()

    saved = ec._get_items_llm, ec._CACHE_PATH, ec._cache
    ec._get_items_llm, ec._CACHE_PATH, ec._cache = (lambda: Flaky()), Path(tempfile.mkdtemp()) / "cache.jsonl", {}
    try:
        r = ec.check_items_llm("q?", [una("x of FCU-9-98", "entity_not_exist")], "I don't know.", False)
    finally:
        ec._get_items_llm, ec._CACHE_PATH, ec._cache = saved
    ok = r["outcomes"] == {"i1": "TN"} and len(prompts) == 2 and "evidence field" not in prompts[0] and "evidence field" in prompts[1]
    print(f"grader ลองใหม่เมื่อ JSON เสีย: {'ผ่าน' if ok else 'ไม่ผ่าน'}")
    return ok


def main():
    if sys.argv[1] == "--rules":
        sys.exit(0 if check_retry() and run_rules() else 1)
    qs = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    sample = rng.sample(qs, min(n, len(qs)))
    cases = [(q, s) for q in sample for s in ("perfect", "wrong", "idk")] + [(q, "extra") for q in sample if q["list_answer"]]

    def run(c):
        q, s = c
        ans, exp, exp_extra = answer_for(q, s)
        r = check_items_llm(q["question"], q["items"], ans, q["list_answer"])
        return q, s, ans, exp, exp_extra, r

    with ThreadPoolExecutor(8) as ex:
        res = list(ex.map(run, cases))
    rows, item_ok, item_n = [], Counter(), Counter()
    for q, s, ans, exp, exp_extra, r in res:
        mism = {i: (exp[i], r["outcomes"][i]) for i in exp if exp[i] != r["outcomes"][i]}
        extra_ok = r["FP_extra"] == exp_extra
        item_n[s] += len(exp)
        item_ok[s] += len(exp) - len(mism)
        rows.append({"scenario": s, "query_id": q["query_id"], "question": q["question"], "answer": ans,
                     "item_mismatches": json.dumps(mism, ensure_ascii=False), "extra_expected": exp_extra,
                     "extra_got": r["FP_extra"], "all_ok": not mism and extra_ok, "note": r["grade"]["note"],
                     "extra_values": r["grade"]["extra_values"]})
    df = pd.DataFrame(rows)
    print(f"{'scenario':9} {'items ok':>12} {'questions fully ok':>20}")
    for s in ("perfect", "wrong", "idk", "extra"):
        d = df[df.scenario == s]
        if len(d):
            print(f"{s:9} {item_ok[s]:>5}/{item_n[s]:<6} {int(d.all_ok.sum()):>10}/{len(d)}")
    bad = df[~df.all_ok]
    for _, r in bad.head(15).iterrows():
        print(f"  ✗ {r.scenario} {r.query_id}: {r.question[:90]} | mism={r.item_mismatches} extra {r.extra_expected}->{r.extra_got} {r.extra_values} | {r.note}")
    out = Path(sys.argv[1]).with_name("item_grader_test.xlsx")
    df.to_excel(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
