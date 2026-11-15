"""
ตรวจคำตอบในไฟล์ผล eval เดิมใหม่ด้วย LLM grader (ไม่ต้องรัน agent ซ้ำ — ใช้คำตอบที่เก็บไว้ในไฟล์)

Output (<input>_llmgraded.xlsx):
  Results              คอลัมน์ TP/TN/FP/FN = ผลจาก LLM, "(substring)" = ผลเดิม, + เหตุผลของ LLM
  Summary / Summary Per Run / Category Breakdown   คำนวณจากผล LLM (สูตรเดียวกับ evaluator.py)
  Summary (substring)  ผลเดิมเพื่อเทียบ
  Disagreements        ข้อที่ 2 วิธีตัดสินต่างกัน (ไว้ตรวจด้วยคน)

  python regrade_results.py Results/eval_hybrid_planB_graph_3runs_20261002.xlsx
"""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from eval_common import GRADER_MODEL, check_answer_llm, fully_correct_mask  # noqa: E402

CONF = ["TP", "TN", "FP", "FN"]


def claims_of(cell) -> list:
    return [c.strip() for c in str(cell).split(",") if c.strip()] if pd.notna(cell) and str(cell).strip() else []


def regrade(df: pd.DataFrame, workers: int = 8) -> pd.DataFrame:
    df = df.copy()
    for c in CONF:
        df[f"{c} (substring)"] = df[c]

    def one(i):
        r = df.loc[i]
        return i, check_answer_llm(str(r["Query"]), bool(r["Must Reject"]), claims_of(r["Expected Claims"]),
                                   "" if pd.isna(r["Agent Answer"]) else str(r["Agent Answer"]))

    with ThreadPoolExecutor(workers) as ex:
        for n, (i, (tp, tn, fp, fn, g)) in enumerate(ex.map(one, df.index), start=1):
            df.loc[i, CONF] = [tp, tn, fp, fn]
            df.loc[i, "LLM Declined"] = g["declined"]
            df.loc[i, "LLM Claims"] = "; ".join(f"{c['claim']}={'Y' if c['present'] else 'N'}"
                                                f"{' «' + c['evidence'] + '»' if c['evidence'] else ''}" for c in g["claims"])
            df.loc[i, "LLM Note"] = g["note"]
            if n % 50 == 0:
                print(f"  graded {n}/{len(df)}")
    df["Correct (LLM)"] = fully_correct_mask(df)
    sub = df[[f"{c} (substring)" for c in CONF]].rename(columns=lambda c: c.replace(" (substring)", ""))
    df["Correct (substring)"] = fully_correct_mask(sub)
    df["Grader"] = f"llm:{GRADER_MODEL}"
    return df


def main():
    src = Path(sys.argv[1])
    out = src.with_name(src.stem + "_llmgraded.xlsx")
    import evaluator  # summary builders (same formulas as a normal eval run)

    df = pd.read_excel(src, sheet_name="Results")
    print(f"Regrading {len(df)} rows from {src} with {GRADER_MODEL} ...")
    g = regrade(df)

    sub = g.drop(columns=CONF).rename(columns={f"{c} (substring)": c for c in CONF})
    runs_llm, runs_sub = evaluator.build_runs_summary(g), evaluator.build_runs_summary(sub)
    summ_llm, summ_sub = evaluator.build_summary(runs_llm), evaluator.build_summary(runs_sub)
    dis = g[g["Correct (LLM)"] != g["Correct (substring)"]][
        ["Run", "Query ID", "Category", "Query", "Must Reject", "Expected Claims", "Agent Answer",
         "Correct (substring)", "Correct (LLM)", "LLM Declined", "LLM Claims", "LLM Note"]]

    with pd.ExcelWriter(out) as w:
        g.to_excel(w, sheet_name="Results", index=False)
        runs_llm.to_excel(w, sheet_name="Summary Per Run", index=False)
        summ_llm.to_excel(w, sheet_name="Summary", index=False)
        evaluator.build_category_breakdown(g).to_excel(w, sheet_name="Category Breakdown", index=False)
        summ_sub.to_excel(w, sheet_name="Summary (substring)", index=False)
        dis.to_excel(w, sheet_name="Disagreements", index=False)

    for name, s in (("substring", summ_sub), ("LLM", summ_llm)):
        r = s.iloc[0]
        print(f"{name:10} fully correct {r['Fully Correct Queries_mean']:.2f} ± {r['Fully Correct Queries_std']:.2f} | "
              f"F1 {r['F1_mean']:.3f} | specificity(neg) {r['Specificity (negatives only)_mean']:.3f}")
    print(f"disagreements: {len(dis)} rows  (LLM stricter: {(dis['Correct (substring)'] & ~dis['Correct (LLM)']).sum()}, "
          f"LLM more lenient: {(~dis['Correct (substring)'] & dis['Correct (LLM)']).sum()})")
    print("->", out)


if __name__ == "__main__":
    main()
