import argparse
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
SRC = EXP.parents[1]
sys.path.insert(0, str(SRC / "src"))
sys.path.insert(0, str(EXP))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=["before", "after"], required=True)
    ap.add_argument("--strategy", choices=["keyword-routed", "llm-routed"], required=True)
    ap.add_argument("--run", type=int, required=True)
    a = ap.parse_args()

    from run_condition import load_variant
    load_variant(a.cond)
    import pandas as pd
    from bim_rag.evaluation import router_eval as rt
    from bim_rag.evaluation.grading import check_answer_llm

    cases = rt.load_ground_truth(rt.GROUND_TRUTH_FILE)
    rows = rt.run_strategy(a.strategy, cases, a.run)
    gt = {c["query_id"]: c for c in cases}
    for r in rows:
        tc = gt[r["Query ID"]]
        for k in ("TP", "TN", "FP", "FN"):
            r[f"{k} (substring)"] = r[k]
        tp, tn, fp, fn, g = check_answer_llm(tc["question"], tc.get("must_reject", False),
                                             tc.get("expected_claims") or [], r["Agent Answer"])
        r.update({"TP": tp, "TN": tn, "FP": fp, "FN": fn, "Fully Correct": fn == 0 and fp == 0,
                  "LLM Declined": g["declined"], "LLM Note": g["note"],
                  "LLM Claims": "; ".join(f"{c['claim']}={'Y' if c['present'] else 'N'}" for c in g["claims"]),
                  "Condition": a.cond, "Agent": a.strategy})
    raw = EXP / "raw"
    stem = f"{a.cond}_{a.strategy}_run{a.run}"
    with open(raw / f"{stem}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    pd.DataFrame(rows).to_excel(raw / f"{stem}.xlsx", index=False)
    print(f"saved {len(rows)} rows -> {raw / stem}.jsonl/.xlsx")


if __name__ == "__main__":
    main()
