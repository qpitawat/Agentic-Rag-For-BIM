"""
ตรวจย้อน: แถวที่คำตอบของ agent ขึ้นต้นด้วย "Error" ในผลที่รายงาน 2 ใช้ (ไม่เรียก LLM)
grader ทั้งสองแบบอาจนับคำตอบ "Error: ..." เป็นการปฏิเสธ (TN) จึงต้องรู้ว่ามีกี่แถว

  python experiments/audit_error_rows.py
ผล: Results/report2/t_error_rows_audit.csv (1 แถวต่อ ไฟล์ × วิธี × run) + พิมพ์รายการแถวที่พบ
"""

import json
import re
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent.parent
R = SRC / "Results"

# การล้มที่ agent ใน model/ ซ่อนไว้ (คืน "I don't know." แทน "Error"): ข้อความใน log
FAIL_RE = re.compile(r"Failed to fetch Neo4j schema|Cypher generation failed|Cypher fix generation failed|"
                     r"Neo4j Connection Failed|Cypher execution failed \(attempt 4/4\)")


def nonempty(v):
    return isinstance(v, str) and v.strip() not in ("", "nan", "[]", "None")


XLSX = [  # (phase ที่ใช้, ไฟล์, ชีต, คอลัมน์วิธี)
    ("2,3 (paper)", "Results/graph_fallback_eval_20260820_165314.xlsx", "Results", "Agent"),
    ("2,3 (paper)", "Results/report2/source/router_eval_20260731_132538.xlsx", "Results", "Strategy"),
    ("2,3 (paper)", "Results/report2/source/router_eval_20260805_233341.xlsx", "Results", "Strategy"),
    ("4.5 (paper k sweep)", "Results/k_sweep_20260819_213143.xlsx", None, None),
    ("4.5 (paper k sweep)", "Results/k_sweep_20260819_215949.xlsx", None, None),
]


def xlsx_rows():
    out = []
    files = list(XLSX)
    for i in (1, 2, 3):
        f = next((R / "report2/p3" / f"p3_cur_fb_run{i}").glob("graph_fallback_eval_*.xlsx"))
        files.append(("3 (current)", str(f.relative_to(SRC)), "Results", "Agent"))
    for s in ("keyword", "llm"):
        files.append(("3 (current)", f"Results/report2/p3/p3_cur_router_{s}/router_eval.xlsx", "Results", "Strategy"))
    for phase, f, sheet, col in files:
        x = pd.ExcelFile(SRC / f)
        sh = sheet or next(s for s in x.sheet_names if "raw" in s.lower())
        d = x.parse(sh)
        col = col or next(c for c in ("Agent", "Strategy", "Top K", "k", "K") if c in d.columns)
        ans = next((c for c in d.columns if c.lower() in ("agent answer", "answer")), None)
        if ans is None:  # ไฟล์ไม่เก็บคำตอบ (paper k sweep: Raw Results มีแค่ TP/TN/FP/FN) ตรวจจากคำตอบไม่ได้
            out.append({"phase": phase, "file": f, "sheet": sh, "strategy": "(all)", "run": "", "rows": len(d),
                        "error_rows": None, "error_query_ids": "ตรวจไม่ได้: ไฟล์ไม่เก็บคำตอบ"})
            continue
        d["_err"] = d[ans].astype(str).str.strip().str.startswith("Error")
        logs = d["Logs"].astype(str) if "Logs" in d else pd.Series("", index=d.index)
        d["_logfail"] = logs.str.contains(FAIL_RE)
        atok = sum(d[c].fillna(0) for c in ("Answer Full-Price Tokens", "Answer Cached Tokens", "Answer Output Tokens") if c in d)
        has_ctx = d.get("Graph Result", pd.Series("", index=d.index)).map(nonempty) |             d.get("Vector Result", pd.Series("", index=d.index)).map(nonempty)
        d["_ansfail"] = d[ans].astype(str).str.strip().str.lower().str.startswith("i don't know") & (atok == 0) & has_ctx
        keys = [col] + (["Run"] if "Run" in d.columns else []) + (["Top K"] if "Top K" in d.columns and col != "Top K" else [])
        for k, g in d.groupby(keys, dropna=False):
            k = k if isinstance(k, tuple) else (k,)
            out.append({"phase": phase, "file": f, "sheet": sh, "strategy": str(k[0]),
                        "run": k[1] if len(k) > 1 else "", "rows": len(g), "error_rows": int(g._err.sum()),
                        "error_query_ids": ";".join(g.loc[g._err, "Query ID"].astype(str)) if "Query ID" in g else "",
                        "silent_fail_log_rows": int(g._logfail.sum()),
                        "silent_fail_log_ids": ";".join(g.loc[g._logfail, "Query ID"].astype(str)),
                        "answer_step_no_tokens_rows": int(g._ansfail.sum()),
                        "answer_step_no_tokens_ids": ";".join(g.loc[g._ansfail, "Query ID"].astype(str))})
    return out


def trace_rows():
    out = []
    for pat, phase in [("r2_p4_pool231_*_run*_20261115", "4"), ("r2_p4_latency42_all_run1_*", "4 (latency42)"),
                       ("r2_p45_pool231_vector_k25_run1_*", "4.5")]:
        for d in sorted(R.glob(f"multi/{pat}")):
            p = d / "trace.jsonl"
            if not p.exists():
                continue
            ts = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines()]
            by = {}
            for t in ts:
                by.setdefault(t["strategy"], []).append(t)
            for s, g in by.items():
                err = [t["query_id"] for t in g if str(t.get("answer", "")).strip().startswith("Error")]
                lf = [t["query_id"] for t in g if FAIL_RE.search(" ".join(map(str, t.get("log") or [])))]
                af = [t["query_id"] for t in g if str(t.get("answer", "")).strip().lower().startswith("i don't know")
                      and not ((t.get("usage") or {}).get("answer") or {}).get("prompt_tokens")
                      and (nonempty(str(t.get("graph_rows") or "")) or nonempty(str(t.get("vector_context") or "")))]
                out.append({"phase": phase, "file": str(p.relative_to(SRC)), "sheet": "", "strategy": s,
                            "run": d.name.split("_run")[-1].split("_")[0], "rows": len(g), "error_rows": len(err),
                            "error_query_ids": ";".join(err),
                            "silent_fail_log_rows": len(lf), "silent_fail_log_ids": ";".join(lf),
                            "answer_step_no_tokens_rows": len(af), "answer_step_no_tokens_ids": ";".join(af)})
    return out


def main():
    t = pd.DataFrame(xlsx_rows() + trace_rows())
    t.to_csv(SRC / "Results/report2/t_error_rows_audit.csv", index=False, encoding="utf-8-sig")
    print(t.groupby("phase")[["rows", "error_rows", "silent_fail_log_rows", "answer_step_no_tokens_rows"]].sum().to_string())
    hid = t[(t.silent_fail_log_rows > 0) | (t.answer_step_no_tokens_rows > 0)]
    print(hid[["phase", "file", "strategy", "run", "silent_fail_log_rows", "silent_fail_log_ids", "answer_step_no_tokens_rows",
               "answer_step_no_tokens_ids"]].to_string(index=False) if len(hid) else "ไม่พบร่องรอยการล้มที่ถูกซ่อน")
    print(t[t.error_rows.isna()][["file", "rows", "error_query_ids"]].to_string(index=False))
    print(t[t.error_rows > 0].to_string(index=False) if (t.error_rows > 0).any() else "ไม่มีแถวที่ขึ้นต้นด้วย Error (ในไฟล์ที่ตรวจได้)")


if __name__ == "__main__":
    main()
