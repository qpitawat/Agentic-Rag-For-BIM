"""
สร้างการแก้ grading ของผล paper ขึ้นใหม่ (ไม่เรียก LLM ไม่รัน agent อ่าน xlsx อย่างเดียว)

ไฟล์ regrade_check.xlsx (ชีต A_grader_fixes) ที่ใช้ทำตัวเลขใน paper หาไม่เจอ สคริปต์นี้จึงทำการแก้
ตามรายการที่เจ้าของงานให้ไว้ (15 พ.ย. 2026) แล้วคำนวณ metric ด้วยสูตรเดิมของ evaluator.py ที่ commit d7afd87

กติกาการนับ (check_answer ที่ d7afd87):
  ข้อ must_reject: มีวลีปฏิเสธ -> TN=1 ไม่งั้น FP=1
  ข้อตอบได้: มีวลีปฏิเสธ -> FN=ทุก claim · ไม่งั้น TP=claim ที่พบเป็น substring, FN=ที่เหลือ, FP=1 เมื่อ TP=0 เท่านั้น
การแก้ = เปลี่ยนว่า claim ไหน "พบ" ในคำตอบ (หรือข้อปฏิเสธข้อไหนนับว่าปฏิเสธ) แล้วนับใหม่ด้วยกติกาเดิม
ข้อบกพร่องเชิงระบบที่ไม่แก้: FP ของข้อตอบได้นับเฉพาะตอน TP=0 ค่าที่ตอบเกินหรือผิดบางส่วนจึงไม่ถูกนับ

  python experiments/paper_grading_fix.py [--variant strict|broad] [--out Results/report2/source/paper_fix]

variant:
  strict  วลีปฏิเสธเพิ่มเฉพาะที่เจ้าของงานระบุ: "not available", "n/a", "not a property"
  broad   เพิ่ม "not modeled", "does not contain", "no information" (ใช้ดูความไวของผล ไม่ใช่ตัวหลัก)
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
GT = {c["query_id"]: c for c in json.loads((SRC / "Data/Chamchuri/ground_truth.json").read_text(encoding="utf-8"))}
REJECT = ["i don't know", "none", "not found", "no data"]  # check_answer เดิม
EXTRA_REFUSAL = {"strict": ["not available", "n/a", "not a property"],
                 "broad": ["not available", "n/a", "not a property", "not modeled", "does not contain", "no information"]}
NEG_FIX_IDS = {"N-014", "N-016", "N-017", "N-020", "N-004"}
# "No specific data regarding helipads on the roof is available" (N-017, always-hybrid 0731) = not available
EXTRA_REFUSAL_RE = re.compile(r"no specific data[^.]* available")

# claim ที่ grader ไม่เจอ แต่ระบบตอบถูก: (query_id, claim) -> ฟังก์ชันตรวจคำตอบ
CLAIM_PRESENT = {
    ("R-007", "basement"): lambda a: "ระดับพื้นชั้นใต้ดิน" in a,
    ("R-004", "MDB-2"): lambda a: "mdb2" in a.lower(),
    ("R-002", "Generator Diesel-C2000 D5 Cummins"): lambda a: "1883840" in a,
    ("R-009", "Generator"): lambda a: "1883840" in a,
    ("M-006", "5700"): lambda a: re.search(r"5699\.9", a) is not None,
    ("F-010", "Yes"): lambda a: a.strip().rstrip(".").lower() == "true",
    ("M-014", "Yes"): lambda a: a.strip().rstrip(".").lower() == "true",
    ("M-012", "Yes"): lambda a: a.strip().rstrip(".").lower() == "true",
}
# claim ที่ grader ให้ถูก แต่ระบบตอบผิด
CLAIM_ABSENT = {
    ("M-009", "2"): lambda a: "floor 3 has the higher" in a.lower(),
}


def m003_wrong_count(a: str) -> bool:
    """M-003: ตอบจำนวนผิด (20 แทน 42) -> นับ FP 1 แม้ TP ของชั้นจะเป็น 1"""
    return "42" not in a and re.search(r"\b20\b", a) is not None


def regrade_row(qid: str, must_reject: bool, answer, variant: str, only_ids=None) -> tuple[int, int, int, int, str]:
    """คืน (TP, TN, FP, FN, ชื่อการแก้ที่ใช้ หรือ '')"""
    a = "" if pd.isna(answer) else str(answer)
    al = a.lower()
    use = (lambda q: True) if only_ids is None else (lambda q: q in only_ids)
    rejection = any(p in al for p in REJECT)
    if must_reject:
        if rejection:
            return 0, 1, 0, 0, ""
        if use(qid) and qid in NEG_FIX_IDS and (any(p in al for p in EXTRA_REFUSAL[variant]) or EXTRA_REFUSAL_RE.search(al)):
            return 0, 1, 0, 0, f"{qid}:refusal_phrase"
        return 0, 0, 1, 0, ""
    claims = GT[qid]["expected_claims"]
    if rejection:
        return 0, 0, 0, len(claims), ""
    fixes = []
    tp = 0
    for c in claims:
        found = str(c).lower() in al
        if use(qid) and (qid, c) in CLAIM_PRESENT and not found and CLAIM_PRESENT[(qid, c)](a):
            found = True
            fixes.append(f"{qid}:{c}+")
        if use(qid) and (qid, c) in CLAIM_ABSENT and found and CLAIM_ABSENT[(qid, c)](a):
            found = False
            fixes.append(f"{qid}:{c}-")
        tp += found
    fn = len(claims) - tp
    fp = 1 if tp == 0 else 0
    if use(qid) and qid == "M-003" and fp == 0 and m003_wrong_count(a):
        fp = 1
        fixes.append("M-003:wrong_count")
    return tp, 0, fp, fn, "|".join(fixes)


def summarize(g: pd.DataFrame) -> dict:
    """สูตรเดียวกับ evaluator.summarize_group ที่ d7afd87"""
    tp, tn, fn = g.TP.sum(), g.TN.sum(), g.FN.sum()
    mr = g["Must Reject"].astype(bool)
    fp_neg, fp_pos = g.loc[mr, "FP"].sum(), g.loc[~mr, "FP"].sum()
    fp = fp_neg + fp_pos
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    # paper ใช้ precision ที่นับ FP เฉพาะข้อตอบได้ (ตรวจแล้วตรงทุกวิธี) ส่วน sheet Summary ของไฟล์นับ FP ทุกข้อ
    pa = tp / (tp + fp_pos) if tp + fp_pos else 0.0
    return {"precision_allfp": p, "f1_allfp": 2 * p * r / (p + r) if p + r else 0.0,
            "precision": pa, "recall": r, "f1": 2 * pa * r / (pa + r) if pa + r else 0.0,
            "ra": tn / (tn + fp_neg) if tn + fp_neg else np.nan,
            "fully_correct": int(((g.FN == 0) & (g.FP == 0)).sum()), "n": len(g)}


def per_run_mean(df: pd.DataFrame, key: str) -> pd.DataFrame:
    rows = []
    for (k, run), g in df.groupby([key, "Run"]):
        rows.append({key: k, "Run": run, **summarize(g)})
    r = pd.DataFrame(rows)
    out = r.groupby(key).agg(**{f"{m}_mean": (m, "mean") for m in ["precision", "recall", "f1", "ra", "fully_correct", "precision_allfp", "f1_allfp"]},
                             **{f"{m}_sd": (m, "std") for m in ["f1", "ra", "fully_correct"]},
                             runs=("Run", "nunique"))
    return out.reset_index()


def apply(df: pd.DataFrame, variant: str, only_ids=None) -> pd.DataFrame:
    df = df.copy()
    res = [regrade_row(q, bool(m), a, variant, only_ids) for q, m, a in zip(df["Query ID"], df["Must Reject"], df["Agent Answer"])]
    df["TP_orig"], df["TN_orig"], df["FP_orig"], df["FN_orig"] = df.TP, df.TN, df.FP, df.FN
    df["TP"], df["TN"], df["FP"], df["FN"], df["fix_applied"] = zip(*res)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="strict", choices=["strict", "broad"])
    ap.add_argument("--out", default=str(SRC / "Results/report2/source/paper_fix"))
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = {
        "ablation_0820": (SRC / "Results/graph_fallback_eval_20260820_165314.xlsx", "Agent"),
        "router_0731": (SRC / "Results/report2/source/router_eval_20260731_132538.xlsx", "Strategy"),
        "router_0805": (SRC / "Results/report2/source/router_eval_20260805_233341.xlsx", "Strategy"),
    }
    summaries = []
    for name, (path, key) in files.items():
        raw = pd.read_excel(path, "Results", keep_default_na=False, na_values=[])  # คำตอบ "None" ต้องเป็นข้อความ ไม่ใช่ NaN
        # ตรวจว่ากติกาเดิมให้ผลเท่าไฟล์ (ถ้าไม่เท่า แปลว่าเข้าใจกติกาผิด)
        chk = apply(raw, args.variant, only_ids=set())
        mism = int(((chk.TP != chk.TP_orig) | (chk.TN != chk.TN_orig) | (chk.FP != chk.FP_orig) | (chk.FN != chk.FN_orig)).sum())
        fixed = apply(raw, args.variant)
        fixed.drop(columns=[c for c in ["Vector Result", "Graph Result", "Logs"] if c in fixed]).to_csv(
            out / f"{name}_rows_{args.variant}.csv", index=False, encoding="utf-8")
        for cond, d in [("file_original", raw), ("fixed_" + args.variant, fixed)]:
            s = per_run_mean(d, key)
            s.insert(0, "condition", cond)
            s.insert(0, "source", name)
            s["rule_reproduce_mismatch_rows"] = mism
            summaries.append(s.rename(columns={key: "strategy"}))
        n_fix = fixed[fixed.fix_applied != ""].groupby(key).size().to_dict()
        print(f"{name}: กติกาเดิมคำนวณซ้ำไม่ตรงไฟล์ {mism} แถว · แถวที่ถูกแก้ {n_fix}")

    # k sweep: ไม่มีข้อความคำตอบในไฟล์ แก้ได้เฉพาะ R-007 โดยอนุมานจากผลรายแถว
    k = pd.read_excel(SRC / "Results/k_sweep_merged_20260819_220135.xlsx", "Raw Results")
    kf = k.copy()
    m = (kf["Query ID"] == "R-007") & (kf.TP == 0) & (kf.FP == 1)  # ให้ค่ามาแต่ไม่มี "basement" (FN-only = ปฏิเสธ ไม่แก้)
    kf.loc[m, ["TP", "FP", "FN"]] = [1, 0, 0]
    print(f"k_sweep: แก้ R-007 {int(m.sum())} แถว จาก {int((kf['Query ID'] == 'R-007').sum())}")
    for cond, d in [("file_original", k), ("fixed_R007", kf)]:
        rows = []
        for (kk, run), g in d.groupby(["k", "Run"]):
            rows.append({"k": kk, "Run": run, **summarize(g), "tokens": g["Total Tokens"].mean()})
        r = pd.DataFrame(rows).groupby("k").mean(numeric_only=True).reset_index().drop(columns=["Run"])
        r = r.rename(columns={c: f"{c}_mean" for c in ["precision", "recall", "f1", "ra", "fully_correct", "precision_allfp", "f1_allfp"]})
        r.insert(0, "condition", cond)
        r.insert(0, "source", "k_sweep_0819")
        summaries.append(r.rename(columns={"k": "strategy"}).assign(strategy=lambda x: "vector_k" + x.strategy.astype(str)))
    allsum = pd.concat(summaries, ignore_index=True)
    allsum.to_csv(out / f"summary_{args.variant}.csv", index=False, encoding="utf-8")
    pd.set_option("display.width", 250)
    print(allsum[["source", "condition", "strategy", "precision_mean", "recall_mean", "f1_mean", "f1_allfp_mean", "ra_mean", "fully_correct_mean"]]
          .round(4).to_string())


if __name__ == "__main__":
    main()
