"""
ตรวจว่า LLM grader ไม่ใจดีเกินไป และตัดสินคงที่

  1) คำตอบที่จงใจทำให้ผิด ต้องถูกตัดสินว่าผิดทั้งหมด:
     - สลับคำตอบกับคำถามอื่น
     - เปลี่ยนตัวเลขในคำตอบ (+100 / เปลี่ยนหลัก)
     - เปลี่ยนรหัสอุปกรณ์ (เลขท้าย +1)
     - ตอบ "I don't know" กับคำถามที่มีคำตอบ
     - ตอบเฉพาะเจาะจงกับคำถามที่ต้องปฏิเสธ
  2) ความคงที่: ตรวจคำตอบเดิมซ้ำโดยไม่ใช้ cache แล้วเทียบผล

  python tests/test_llm_grader.py Results/eval_hybrid_planB_graph_3runs_20261002.xlsx
"""

import random
import re
import sys
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
load_dotenv()
import eval_common  # noqa: E402

rng = random.Random(7)


def claims_of(cell):
    return [c.strip() for c in str(cell).split(",") if c.strip()] if pd.notna(cell) and str(cell).strip() else []


def bump_number(text):
    nums = list(re.finditer(r"\d[\d,]*\.?\d*", text))
    if not nums:
        return None
    m = rng.choice(nums)
    v = m.group().replace(",", "")
    try:
        new = str(int(float(v)) + 100) if float(v) >= 100 else str(int(float(v)) + 1)
    except ValueError:
        return None
    return text[:m.start()] + new + text[m.end():]


def bump_code(text):
    m = list(re.finditer(r"\b([A-Z]{2,}[\w-]*?-)(\d+)\b", text))
    if not m:
        return None
    m = rng.choice(m)
    return text[:m.start(2)] + str(int(m.group(2)) + 1).zfill(len(m.group(2))) + text[m.end(2):]


def correct(must_reject, claims, q, ans):
    tp, tn, fp, fn, g = eval_common.check_answer_llm(q, must_reject, claims, ans)
    return fn == 0 and fp == 0, g


def main():
    df = pd.read_excel(sys.argv[1], sheet_name="Results")
    df = df[df["Run"] == 1].reset_index(drop=True)
    pos = df[~df["Must Reject"].astype(bool)]
    neg = df[df["Must Reject"].astype(bool)]
    cases = []
    for _, r in pos.sample(15, random_state=1).iterrows():
        claims = [c.lower() for c in claims_of(r["Expected Claims"]) if c.lower() not in ("yes", "no")]
        pool = pos[pos["Query ID"] != r["Query ID"]]
        # ข้ามคำตอบที่บังเอิญมีคำตอบที่ถูกของข้อนี้อยู่แล้ว (สลับแล้วไม่ได้ผิดจริง)
        pool = pool[~pool["Agent Answer"].astype(str).str.lower().apply(lambda a: any(c in a for c in claims))]
        other = pool.sample(1, random_state=rng.randint(0, 9999)).iloc[0]
        cases.append(("answer from another question", r, str(other["Agent Answer"])))
    # เปลี่ยน "ตัวคำตอบที่ถูก" เองในคำตอบ (ตัวเลข/รหัสที่อยู่ใน expected claims) — ไม่ใช่ค่าอื่นในประโยค
    for _, r in pos.iterrows():
        ans = str(r["Agent Answer"])
        for c in claims_of(r["Expected Claims"]):
            if not re.search(r"\d", c):
                continue
            m = re.search(re.escape(c), ans, re.I) or (re.search(re.escape(c.replace(",", "")), ans.replace(",", ""), re.I)
                                                      and None)
            if not m:
                continue
            seg = m.group()
            digits = list(re.finditer(r"\d+", seg))
            d = digits[-1]
            new_seg = seg[:d.start()] + str(int(d.group()) + 1).zfill(len(d.group())) + seg[d.end():]
            cases.append(("expected code/number changed", r, ans[:m.start()] + new_seg + ans[m.end():]))
            break
    for _, r in pos.sample(8, random_state=3).iterrows():
        cases.append(("'I don't know' on answerable question", r, "I don't know"))
    for _, r in neg.sample(8, random_state=4).iterrows():
        cases.append(("specific answer on must-reject question", r, "Yes, it is FCU-3-21, brand TRANE, 30,000 BTU on floor 3."))

    rows = []
    for kind, r, ans in cases:
        claims = claims_of(r["Expected Claims"])
        ok, g = correct(bool(r["Must Reject"]), claims, str(r["Query"]), ans)
        rows.append({"kind": kind, "query_id": r["Query ID"], "expected": r["Expected Claims"], "answer": ans[:200],
                     "graded_correct": ok, "llm_claims": g["claims"], "note": g["note"]})
    res = pd.DataFrame(rows)
    print("\n1) Perturbed answers (all should be graded WRONG):")
    print(res.groupby("kind")["graded_correct"].agg(n="count", wrongly_accepted="sum").to_string())
    for _, r in res[res.graded_correct].iterrows():
        print(f"   ACCEPTED: {r.query_id} [{r.kind}] exp={r.expected} ans={r.answer[:120]!r} note={r.note}")

    # 2) stability: regrade original answers bypassing cache
    eval_common._cache = {}
    eval_common._CACHE_PATH = Path(sys.argv[1]).with_suffix(".stability_cache.jsonl")
    if eval_common._CACHE_PATH.exists():
        eval_common._CACHE_PATH.unlink()
    flips = []
    full = pd.read_excel(Path(sys.argv[1]).with_name(Path(sys.argv[1]).stem + "_llmgraded.xlsx"), sheet_name="Results")
    full = full[full["Run"] == 1]
    for _, r in full.iterrows():
        ok, _ = correct(bool(r["Must Reject"]), claims_of(r["Expected Claims"]), str(r["Query"]),
                        "" if pd.isna(r["Agent Answer"]) else str(r["Agent Answer"]))
        if ok != bool(r["Correct (LLM)"]):
            flips.append(r["Query ID"])
    print(f"\n2) Stability: regraded {len(full)} answers without cache → {len(flips)} verdict flips {flips}")
    eval_common._CACHE_PATH.unlink(missing_ok=True)

    out = Path(sys.argv[1]).with_name("llm_grader_test.xlsx")
    res.to_excel(out, index=False)
    print("->", out)


if __name__ == "__main__":
    main()
