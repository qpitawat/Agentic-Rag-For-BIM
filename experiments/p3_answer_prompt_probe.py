"""
เฟส 3 (สาเหตุ Graph ถดถอย): ป้อน Context เดิมให้ answer prompt ของ paper เทียบของปัจจุบัน

ใช้ Graph Result ที่บันทึกไว้จริง (paper = graph_fallback_eval_20260820_165314, ปัจจุบัน = p3_cur_fb_run1)
ไม่รัน Cypher ใหม่ ไม่แตะ Neo4j  answer prompt ของ paper ดึงจาก git tag pre-planB-2026-10-01
โมเดลเดียวกับ GraphAgent (gemini-2.5-flash, temperature 0)  3 ครั้งต่อเงื่อนไข

  python experiments/p3_answer_prompt_probe.py
ผล: Results/report2/p3/answer_prompt_probe/probe.csv + manifest.json
"""

import ast
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv

SRC = Path(__file__).resolve().parent.parent
OUT = SRC / "Results/report2/p3/answer_prompt_probe"
TAG = "pre-planB-2026-10-01"
PAPER_X = SRC / "Results/report2/p3/paper_regraded/graph_fallback_eval_20260820_165314.xlsx"
CUR_X = next((SRC / "Results/report2/p3/p3_cur_fb_run1").glob("graph_fallback_eval_*.xlsx"))
QIDS = ["F-013", "M-002", "R-016"]
REPEATS = 3


def answer_prompt_fn(source: str):
    """ดึงเฉพาะฟังก์ชัน _build_answer_prompt จากซอร์ส (ไม่ import โมดูล ไม่ต่อ Neo4j)"""
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_build_answer_prompt")
    ns = {}
    exec(compile(ast.Module([node], []), "<prompt>", "exec"), ns)
    return ns["_build_answer_prompt"]


def main():
    load_dotenv(SRC / ".env")
    import os
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.0, google_api_key=os.getenv("Gemini_key"))

    paper_src = subprocess.run(["git", "show", f"{TAG}:model/GraphAgent.py"], cwd=SRC,
                               capture_output=True, text=True, encoding="utf-8").stdout
    prompts = {"paper_prompt": answer_prompt_fn(paper_src),
               "current_prompt": answer_prompt_fn((SRC / "model/GraphAgent.py").read_text(encoding="utf-8"))}
    ctx = {}
    for lab, f in [("paper_ctx", PAPER_X), ("current_ctx", CUR_X)]:
        d = pd.read_excel(f, "Results")
        d = d[(d.Agent == "graph") & (d.Run == 1)]
        for q in QIDS:
            r = d[d["Query ID"] == q].iloc[0]
            ctx[(q, lab)] = (r.Query, str(r["Graph Result"]), str(r["Expected Claims"]))

    rows = []
    for (q, clab), (query, gdata, exp) in ctx.items():
        for plab, fn in prompts.items():
            for i in range(1, REPEATS + 1):
                resp = llm.invoke(fn(gdata, query))
                c = resp.content
                text = c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict))
                text = text.strip()
                hit = all(e.strip().lower() in text.lower() for e in exp.split(","))
                rows.append({"qid": q, "context": clab, "prompt": plab, "rep": i, "expected": exp,
                             "contains_expected": hit, "answer": text, "graph_result": gdata})
                print(q, clab, plab, i, hit, text[:80])
    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(OUT / "probe.csv", index=False, encoding="utf-8-sig")
    m = {"script": "experiments/p3_answer_prompt_probe.py", "paper_prompt_from": f"git {TAG}:model/GraphAgent.py",
         "current_prompt_from": "model/GraphAgent.py (working tree)",
         "git_head": subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=SRC, capture_output=True,
                                    text=True).stdout.strip(),
         "paper_ctx_file": str(PAPER_X.relative_to(SRC)), "current_ctx_file": str(CUR_X.relative_to(SRC)),
         "model": "gemini-2.5-flash", "temperature": 0.0, "repeats": REPEATS, "llm_calls": len(rows),
         "finished": datetime.now().isoformat(timespec="seconds"),
         "note": "contains_expected = every expected claim appears as a substring (case-insensitive); informal check only"}
    (OUT / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
