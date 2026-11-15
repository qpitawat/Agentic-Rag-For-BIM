"""Run one (condition, agent, run) pass over the 100-question legacy set with a variant agent copy.

Reuses evaluator.run_agent_pass unchanged (same grader: eval_common.check_answer_llm, same
token/latency accounting). Only model.GraphAgent / model.HybridAgent are swapped for the
copies in variants/<cond>/ before evaluator is imported.

  python experiments/cypher_fix_ablation_20261113/run_condition.py --cond after --agent hybrid --run 1
  python experiments/cypher_fix_ablation_20261113/run_condition.py --cond before --agent graph --run 1 --ids N-017,N-024,M-004
"""
import argparse
import importlib.util
import json
import sys
import types
from pathlib import Path

EXP = Path(__file__).resolve().parent
SRC = EXP.parents[1]
sys.path.insert(0, str(SRC))


def load_variant(cond: str):
    for name in ("GraphAgent", "HybridAgent"):
        path = EXP / "variants" / cond / f"{name}.py"
        spec = importlib.util.spec_from_file_location(f"model.{name}", path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[f"model.{name}"] = mod
        spec.loader.exec_module(mod)
    # evaluator imports model.MultiBuildingAgent, which is not in the repo; it is only used for
    # cross-building questions (none in this 100-question set), so a stub is enough.
    stub = types.ModuleType("model.MultiBuildingAgent")
    stub.multi_building_agent_node = lambda state: (_ for _ in ()).throw(RuntimeError("not used"))
    sys.modules["model.MultiBuildingAgent"] = stub


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=["before", "after"], required=True)
    ap.add_argument("--agent", choices=["graph", "hybrid"], required=True)
    ap.add_argument("--run", type=int, required=True)
    ap.add_argument("--ids", default="", help="comma-separated query ids (default: all 100)")
    ap.add_argument("--tag", default="", help="suffix for output file name")
    a = ap.parse_args()

    load_variant(a.cond)
    import contextlib
    import pandas as pd
    import evaluator

    # MLflow off: parallel processes race on creating one sqlite store, and every value it
    # would log is already in the per-run jsonl/xlsx written below.
    class _NoMlflow:
        start_run = staticmethod(lambda **k: contextlib.nullcontext())
        def __getattr__(self, name):
            return lambda *a, **k: None
    evaluator.mlflow = _NoMlflow()

    raw = EXP / "raw"
    raw.mkdir(exist_ok=True)

    cases = evaluator.load_ground_truth(evaluator.GROUND_TRUTH_FILE)
    if a.ids:
        keep = set(a.ids.split(","))
        cases = [c for c in cases if c["query_id"] in keep]

    # provenance: the exact cached Cypher-prompt prefix this condition sends
    agent_mod = sys.modules["model.GraphAgent" if a.agent == "graph" else "model.HybridAgent"]
    wstate = agent_mod._get_workspace_state("chamchuri_01")
    prefix = wstate["static_prefix"]
    if a.cond == "before":
        assert "hvac_unit_role" not in prefix and "FIELDS AVAILABLE PER ELEMENT TYPE" not in prefix
        assert "null AS <ThatField>" not in prefix
    else:
        assert "hvac_unit_role" in prefix and "FIELDS AVAILABLE PER ELEMENT TYPE" in prefix
    (EXP / "prompts").mkdir(exist_ok=True)
    (EXP / "prompts" / f"cypher_prefix_{a.cond}_{a.agent}.txt").write_text(prefix, encoding="utf-8")

    rows = evaluator.run_agent_pass(a.agent, "chamchuri_01", "Data/Chamchuri/vector_store", cases, a.run,
                                    grader="llm")
    for r in rows:
        r["Condition"] = a.cond
    stem = f"{a.cond}_{a.agent}_run{a.run}{('_' + a.tag) if a.tag else ''}"
    with open(raw / f"{stem}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")
    pd.DataFrame(rows).to_excel(raw / f"{stem}.xlsx", index=False)
    print(f"saved {len(rows)} rows -> {raw / stem}.jsonl/.xlsx")


if __name__ == "__main__":
    main()
