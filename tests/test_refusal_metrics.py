import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from bim_rag.evaluation.grading import answer_metrics  # noqa: E402


def row(qid, reject, tp=0, tn=0, wrong=0, extra=0, fab=0, fn=0, pair=None, answer="x"):
    return {"Query ID": qid, "Must Reject": reject, "TP": tp, "TN": tn, "FP": wrong + extra + fab, "FN": fn,
            "FP (wrong)": wrong, "FP (extra)": extra, "FP (fabricated)": fab, "Pair Of": pair, "Agent Answer": answer}


ROWS = [
    # pair 1: both correct
    row("Q01", False, tp=2, pair="Q02"), row("Q02", True, tn=1, pair="Q01"),
    # pair 2: answerable correct, reject fabricated
    row("Q03", False, tp=1, pair="Q04"), row("Q04", True, fab=1, pair="Q03"),
    # pair 3: answerable wrongly refused, reject correct
    row("Q05", False, fn=2, pair="Q06"), row("Q06", True, tn=2, pair="Q05"),
    # single: wrong answer (not a refusal)
    row("Q07", False, wrong=1),
    # single: list, 1 correct 1 missing 1 extra (not a refusal, has TP)
    row("Q08", False, tp=1, fn=1, extra=1),
    # single: partly answered + attached item fabricated, not counted in answerable P/R
    row("Q09", False, tp=1, fab=1),
    # single: system error, counts as a wrong refusal and in Agent Errors
    row("Q10", False, fn=1, answer="Error: boom"),
]

EXPECTED = {
    "Must-Reject Questions": 3, "Refused Correctly": 2, "Refusal Accuracy": 2 / 3,
    "Answerable Questions": 7, "False Refusals": 2, "False-Refusal Rate": 2 / 7,
    "TP (answerable)": 5, "FP (answerable)": 2, "FN (answerable)": 4,
    "Precision (answerable)": 5 / 7, "Recall (answerable)": 5 / 9, "F1 (answerable)": 2 * (5 / 7) * (5 / 9) / (5 / 7 + 5 / 9),
    "Attached Items": 1, "Attached Item Accuracy": 0.0,
    "Pairs": 3, "Pairs Both Correct": 1, "Pair Accuracy": 1 / 3, "Agent Errors": 1,
}


def same(a, b):
    return (math.isnan(a) and math.isnan(b)) or abs(a - b) < 1e-9


def main():
    failed = 0

    def check(name, got, want):
        nonlocal failed
        ok = same(float(got), float(want))
        failed += not ok
        print(f"{'✓' if ok else '✗'} {name}: {got}" + ("" if ok else f" (ต้องได้ {want})"))

    got = answer_metrics(pd.DataFrame(ROWS))
    for k, want in EXPECTED.items():
        check(k, got[k], want)

    # no reject questions and no pairs: zero denominators must give NaN, not 0
    empty = answer_metrics(pd.DataFrame([row("Q11", False, tp=1)]))
    check("ไม่มีข้อปฏิเสธ -> Refusal Accuracy เป็น NaN", empty["Refusal Accuracy"], float("nan"))
    check("ไม่มีคู่ -> Pair Accuracy เป็น NaN", empty["Pair Accuracy"], float("nan"))

    # no answerable questions: F1 must be NaN
    only = answer_metrics(pd.DataFrame([row("Q12", True, tn=1)]))
    check("ไม่มีข้อตอบได้ -> F1 เป็น NaN", only["F1 (answerable)"], float("nan"))

    # answerable but nothing correct: F1 is a real 0, not NaN
    none_right = answer_metrics(pd.DataFrame([row("Q13", False, wrong=1, fn=1)]))
    check("ตอบไม่ถูกเลย -> F1 เป็น 0", none_right["F1 (answerable)"], 0.0)

    # only one question of a pair in the subset: not counted as a pair
    half = answer_metrics(pd.DataFrame([row("Q01", False, tp=1, pair="Q02")]))
    check("เหลือครึ่งคู่ -> ไม่นับ", half["Pairs"], 0)

    print(f"\nไม่ผ่าน {failed}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
