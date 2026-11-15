"""Experiment C: keyword / LLM router over {vector k=50, hybrid k=50} with a variant hybrid copy.

Uses router/router_test.py's run_strategy unchanged (routers, k=50, routing-token accounting),
with model.HybridAgent swapped for variants/<cond>/HybridAgent.py. router_test grades with the
substring grader, so every row is regraded with eval_common.check_answer_llm (the grader used for
experiments A/B); the substring result is kept in "<X> (substring)" columns.
"always-hybrid" is not rerun here: it is the same hybrid_agent_node at k=50 as experiment A.

  python experiments/cypher_fix_ablation_20261113/run_router.py --cond after --strategy keyword-routed --run 1
"""
import argparse
import json
import sys
from pathlib import Path

EXP = Path(__file__).resolve().parent
SRC = EXP.parents[1]
sys.path.insert(0, str(SRC))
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
    from router import router_test as rt
    from eval_common import check_answer_llm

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
