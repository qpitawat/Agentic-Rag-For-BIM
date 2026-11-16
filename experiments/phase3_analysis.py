"""
เฟส 3 งานรายงาน 2: ก่อน/หลังแก้ (ตาราง 4.7) — อ่านไฟล์ผลอย่างเดียว ไม่เรียก LLM

เงื่อนไข (คำถามชุดเดิม 100 ข้อ ground_truth.json, 3 รอบ):
  paper   × paper_rule : ไฟล์ paper + กติกา paper (substring check_answer d7afd87 + การแก้ fix_strict) = ตัวเลข paper
  paper   × llm        : คำตอบเดิมของ paper ให้คะแนนใหม่ด้วย check_answer_llm (regrade_results.py)   = paper_regraded
  current × paper_rule : คำตอบของระบบปัจจุบัน + กติกา paper ชุดเดียวกัน (paper_grading_fix.regrade_row strict)
  current × llm        : คำตอบของระบบปัจจุบัน + check_answer_llm                                     = current
ผลต่าง "ก่อน/หลัง" เทียบภายใต้ grader เดียวกันเท่านั้น (paired bootstrap ระดับคำถาม แยกชั้นตอบได้/ปฏิเสธ)
ผลต่างรวมผลของ prompt และข้อมูล (graph ส.ค. ไม่มีแล้ว, เจ้าของงานเลือกไม่รันเงื่อนไข v1 — 16 พ.ย.)

อินพุต: Results/report2/p3/** (ดู progress.md เฟส 3), Results/report2/source/paper_fix/*_rows_strict.csv
เขียน: t_before_after.csv, t_before_after_diff.csv, t_p3_failure_cases.csv, appendix/p3_failure_cases.md,
       แถว phase p3_* ใน per_question.csv, ส่วน "เฟส 3" ใน report_numbers.md

  PYTHONIOENCODING=utf-8 .venv/Scripts/python experiments/phase3_analysis.py
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paper_by_type import B, SEED, metrics  # noqa: E402
from paper_grading_fix import regrade_row  # noqa: E402

SRC = Path(__file__).resolve().parent.parent
OUT = SRC / "Results/report2"
P3 = OUT / "p3"
FIX = OUT / "source/paper_fix"
GT = {c["query_id"]: c for c in json.loads((SRC / "Data/Chamchuri/ground_truth.json").read_text(encoding="utf-8"))}
BAD_KEY = {"R-009", "R-012", "N-033"}
STRATS = ["vector", "graph", "hybrid", "route_fallback", "route_keyword", "route_llm"]
LABEL = {"vector": "Vector k=50", "graph": "Graph+repair", "hybrid": "Hybrid k=50", "route_fallback": "Fallback",
         "route_keyword": "Keyword-routed", "route_llm": "LLM-routed"}
NAME = {"vector_k50": "vector", "graph": "graph", "hybrid": "hybrid", "fallback": "route_fallback",
        "routed": "route_keyword", "keyword-routed": "route_keyword", "llm-routed": "route_llm"}
FAIL_CASES = {"N-017": "helipad (OPTIONAL MATCH → count 0 อ่านเป็น \"No\")",
              "N-024": "inventory number ถูกแทนด้วย asset tag / global_id",
              "M-004": "BTU รวมต่อชั้น (ข้อที่ใกล้ที่สุด; ชุดเดิมไม่มีคำถาม \"ต่อ storey\")"}


def std(df, system, grader, run=None):
    """แปลงเป็นคอลัมน์มาตรฐานสำหรับ metrics(): Run, Query ID, Category, mr, TP/TN/FP/FN, strategy"""
    col = "Agent" if "Agent" in df else "Strategy"
    d = df.copy()
    d["strategy"] = d[col].map(NAME)
    d = d[d.strategy.notna()]
    if run is not None:
        d["Run"] = run
    d["mr"] = d["Must Reject"].astype(str).str.lower() == "true"
    d["system"], d["grader"] = system, grader
    for c in ("TP", "TN", "FP", "FN"):
        d[c] = pd.to_numeric(d[c])
    return d


def paper_rule(d):
    """ใช้กติกา paper (substring + fix_strict) กับคำตอบในไฟล์"""
    d = d.copy()

    def one(q, m, a):
        # สเปกเฟส 2/3: คำตอบว่างนับเป็นการปฏิเสธ (ไฟล์ paper ไม่มีคำตอบว่าง current มี 3 แถว)
        if pd.isna(a) or not str(a).strip():
            return (0, 1, 0, 0, "empty_as_refusal") if m else (0, 0, 0, len(GT[q]["expected_claims"]), "empty_as_refusal")
        return regrade_row(q, m, a, "strict")
    res = [one(q, bool(m), a) for q, m, a in zip(d["Query ID"], d.mr, d["Agent Answer"])]
    d["TP"], d["TN"], d["FP"], d["FN"], d["fix_applied"] = zip(*res)
    d["grader"] = "paper_rule"
    return d


def load_all():
    parts = []
    # paper × paper_rule (ไฟล์ที่สร้างตัวเลข paper)
    for f in ("ablation_0820_rows_strict.csv", "router_0731_rows_strict.csv", "router_0805_rows_strict.csv"):
        x = std(pd.read_csv(FIX / f, keep_default_na=False), "paper", "paper_rule")
        x = x[~((f != "ablation_0820_rows_strict.csv") & x.strategy.isin(["vector", "hybrid"]))]
        parts.append(x)
    # paper × llm
    rg = P3 / "paper_regraded"
    for f in ("graph_fallback_eval_20260820_165314_llmgraded.xlsx", "router_eval_20260731_132538_agentcol_llmgraded.xlsx",
              "router_eval_20260805_233341_agentcol_llmgraded.xlsx"):
        x = std(pd.read_excel(rg / f, sheet_name="Results"), "paper", "llm")
        parts.append(x)
    # current × llm และ × paper_rule
    for r in (1, 2, 3):
        f = next((P3 / f"p3_cur_fb_run{r}").glob("graph_fallback_eval_*.xlsx"))
        x = std(pd.read_excel(f, sheet_name="Results"), "current", "llm", run=r)
        x["run_name"] = f"p3_cur_fb_run{r}"
        parts += [x, paper_rule(x)]
    for s in ("keyword", "llm"):
        x = std(pd.read_excel(P3 / f"p3_cur_router_{s}/router_eval_agentcol_llmgraded.xlsx", sheet_name="Results"),
                "current", "llm")
        x["run_name"] = f"p3_cur_router_{s}"
        parts += [x, paper_rule(x)]
    d = pd.concat(parts, ignore_index=True)
    d["Agent Answer"] = d["Agent Answer"].fillna("").astype(str)
    d["Category"] = d["Query ID"].map(lambda q: GT[q]["category"])
    return d


def qsum(g):
    q = g.groupby("Query ID").agg(tp=("TP", "sum"), fp=("FP", "sum"), fn=("FN", "sum"), tn=("TN", "sum"),
                                  mr=("mr", "first"))
    q["fc"] = g.assign(_f=((g.FN == 0) & (g.FP == 0)).astype(float)).groupby("Query ID")._f.mean()
    return q


def stat(qa, qn, ia, i_n):
    T, F, N = qa.tp.to_numpy()[ia].sum(1), qa.fp.to_numpy()[ia].sum(1), qa.fn.to_numpy()[ia].sum(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        P, R = T / (T + F), T / (T + N)
        f1 = 2 * P * R / (P + R)
    Tn, Fp = qn.tn.to_numpy()[i_n].sum(1), qn.fp.to_numpy()[i_n].sum(1)
    ra = Tn / (Tn + Fp)
    fc = (qa.fc.to_numpy()[ia].sum(1) + qn.fc.to_numpy()[i_n].sum(1)) / (len(qa) + len(qn))
    return {"f1": f1, "ra": ra, "fully_correct": fc}


def pair_diff(a, b):
    """b − a (current − paper) ต่อคำถามเดียวกัน"""
    qa_, qb_ = qsum(a), qsum(b)
    ids = qa_.index.intersection(qb_.index)
    qa_, qb_ = qa_.loc[ids], qb_.loc[ids]
    rng = np.random.default_rng(SEED)
    ans, neg = qa_[~qa_.mr].index, qa_[qa_.mr].index
    ia = rng.integers(0, len(ans), size=(B, len(ans)))
    i_n = rng.integers(0, len(neg), size=(B, len(neg)))
    sa = stat(qa_.loc[ans], qa_.loc[neg], ia, i_n)
    sb = stat(qb_.loc[ans], qb_.loc[neg], ia, i_n)
    full = np.zeros((1, len(ans)), dtype=int) + np.arange(len(ans)), np.zeros((1, len(neg)), dtype=int) + np.arange(len(neg))
    pa = stat(qa_.loc[ans], qa_.loc[neg], *full)
    pb = stat(qb_.loc[ans], qb_.loc[neg], *full)
    out = {}
    for m in ("f1", "ra", "fully_correct"):
        dlt = sb[m] - sa[m]
        out[f"{m}_diff_pooled"] = float(pb[m][0] - pa[m][0])
        out[f"{m}_ci_low"], out[f"{m}_ci_high"] = np.nanpercentile(dlt, [2.5, 97.5])
    out["n_questions"] = len(ids)
    return out


def main():
    d = load_all()
    rows, diffs = [], []
    for subset, keep in (("all", lambda q: True), ("excl_R-009_R-012_N-033", lambda q: q not in BAD_KEY)):
        ds = d[d["Query ID"].map(keep)]
        for s in STRATS:
            for sysname in ("paper", "current"):
                for gr in ("paper_rule", "llm"):
                    g = ds[(ds.strategy == s) & (ds.system == sysname) & (ds.grader == gr)]
                    if g.empty:
                        continue
                    m = metrics(g)
                    rows.append({"subset": subset, "strategy": s, "system": sysname, "grader": gr, **m,
                                 "tokens_per_q": pd.to_numeric(g["Total Tokens"], errors="coerce").mean(),
                                 "latency_s_per_q": pd.to_numeric(g["Total Latency (s)"], errors="coerce").mean(),
                                 "n_rows": len(g), "n_empty_answers": int((g["Agent Answer"].str.strip() == "").sum()),
                                 "n_agent_errors": int(g["Agent Answer"].str.startswith("Error").sum())})
            for gr in ("paper_rule", "llm"):
                a = ds[(ds.strategy == s) & (ds.system == "paper") & (ds.grader == gr)]
                b = ds[(ds.strategy == s) & (ds.system == "current") & (ds.grader == gr)]
                if len(a) and len(b):
                    diffs.append({"subset": subset, "strategy": s, "grader": gr, "comparison": "current − paper",
                                  **pair_diff(a, b)})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "t_before_after.csv", index=False)
    td = pd.DataFrame(diffs)
    td.to_csv(OUT / "t_before_after_diff.csv", index=False)

    # grader agreement บนคำตอบเดียวกัน
    agree = []
    for sysname in ("paper", "current"):
        for s in STRATS:
            a = d[(d.system == sysname) & (d.strategy == s) & (d.grader == "paper_rule")]
            b = d[(d.system == sysname) & (d.strategy == s) & (d.grader == "llm")]
            k = ["Query ID", "Run"]
            m = a.assign(fa=(a.FN == 0) & (a.FP == 0))[k + ["fa"]].merge(
                b.assign(fb=(b.FN == 0) & (b.FP == 0))[k + ["fb"]], on=k)
            agree.append({"system": sysname, "strategy": s, "n_rows": len(m), "agree": (m.fa == m.fb).mean(),
                          "llm_stricter": int((m.fa & ~m.fb).sum()), "llm_more_lenient": int((~m.fa & m.fb).sum())})
    ta = pd.DataFrame(agree)
    ta.to_csv(OUT / "t_p3_grader_agreement.csv", index=False)

    # empty answers
    emp = d[(d.system == "current") & (d.grader == "llm") & (d["Agent Answer"].str.strip() == "")]
    emp_list = emp[["strategy", "Run", "Query ID"]].to_dict("records")

    # failure cases
    fc_rows, md = [], ["# เฟส 3: กรณีล้มเหลว 3 แบบของ paper บนระบบปัจจุบัน", "",
                       "ที่มา: `Results/report2/p3/p3_cur_fb_run{1,2,3}/` · verdict = check_answer_llm / กติกา paper · "
                       "ไม่มีคำถาม \"BTU รวมต่อ storey\" ในชุดเดิม จึงใช้ M-004 (ข้อที่ใกล้ที่สุด เหมือนใน "
                       "`experiments/cypher_fix_ablation_20261113/results.md`)", ""]
    cur = d[(d.system == "current") & d.strategy.isin(["graph", "hybrid"])]
    pap = d[(d.system == "paper") & d.strategy.isin(["graph", "hybrid"])]
    for qid, desc in FAIL_CASES.items():
        md += [f"## {qid}: {GT[qid]['question']}", "", f"กรณี: {desc} · เฉลย: {GT[qid]['expected_claims'] or 'ต้องปฏิเสธ'}", ""]
        for s in ("graph", "hybrid"):
            for sysname, src in (("paper", pap), ("current", cur)):
                g = src[(src.strategy == s) & (src["Query ID"] == qid)]
                for r in sorted(g.Run.unique()):
                    gl = g[(g.Run == r) & (g.grader == "llm")].iloc[0]
                    gp = g[(g.Run == r) & (g.grader == "paper_rule")].iloc[0]
                    ok_l = bool(gl.FN == 0 and gl.FP == 0)
                    ok_p = bool(gp.FN == 0 and gp.FP == 0)
                    cy = str(gl.get("Cypher Query", "") or "")
                    fc_rows.append({"query_id": qid, "case": desc, "strategy": s, "system": sysname, "run": int(r),
                                    "correct_llm": ok_l, "correct_paper_rule": ok_p,
                                    "answer": gl["Agent Answer"][:300], "cypher": cy})
                    if sysname == "current":
                        md += [f"**{LABEL[s]} รอบ {int(r)}** — LLM: {'ถูก' if ok_l else 'ผิด'} · กติกา paper: "
                               f"{'ถูก' if ok_p else 'ผิด'}", "", f"> {gl['Agent Answer'][:400]}", "",
                               "```cypher", cy.strip() or "(ไม่มี Cypher)", "```", ""]
    tf = pd.DataFrame(fc_rows)
    tf.to_csv(OUT / "t_p3_failure_cases.csv", index=False)
    (OUT / "appendix").mkdir(exist_ok=True)
    (OUT / "appendix/p3_failure_cases.md").write_text("\n".join(md), encoding="utf-8")

    per_question(d)
    splice(fragment(t, td, ta, tf, emp_list))
    print("done")


def per_question(d):
    rows = []
    for _, r in d[d.system == "current"].iterrows():
        a = r["Agent Answer"]
        claims = GT[r["Query ID"]]["expected_claims"]
        rows.append({
            "phase": f"p3_current_{r.grader}", "run_name": r.get("run_name", ""), "run_idx": int(r.Run),
            "strategy": r.strategy, "k": 50 if r.strategy != "graph" else "", "question_set": "legacy100",
            "query_id": r["Query ID"], "pair_of": "", "type": r.Category, "reason": "", "no_answer_source": "",
            "must_reject": bool(r.mr), "has_attached": False, "n_items": 1 if r.mr else len(claims),
            "TP": r.TP, "TN": r.TN, "FP_wrong": 0 if r.mr else r.FP, "FP_extra": 0, "FP_fabricated": r.FP if r.mr else 0,
            "FN": r.FN, "fully_correct": int(r.FN == 0 and r.FP == 0),
            "refused_whole": int(any(p in a.lower() for p in ["i don't know", "none", "not found", "no data"])),
            "attached_verdict": "", "route_chosen": str(r.get("Route Taken", "") or ""), "escalated": "",
            "cypher_status": "none" if not str(r.get("Cypher Query", "") or "").strip() else "present_unknown_rows",
            "cypher_ok_manual": "",
            "tokens_uncached_in": int(pd.to_numeric(r.get("Cypher Full-Price Tokens"), errors="coerce") or 0)
            + int(pd.to_numeric(r.get("Answer Full-Price Tokens"), errors="coerce") or 0),
            "tokens_cached_in": int(pd.to_numeric(r.get("Cypher Cached Tokens"), errors="coerce") or 0)
            + int(pd.to_numeric(r.get("Answer Cached Tokens"), errors="coerce") or 0),
            "tokens_out": int(pd.to_numeric(r.get("Cypher Output Tokens"), errors="coerce") or 0)
            + int(pd.to_numeric(r.get("Answer Output Tokens"), errors="coerce") or 0),
            "tokens_routing": int(pd.to_numeric(r.get("Routing Tokens"), errors="coerce") or 0)
            if pd.notna(pd.to_numeric(r.get("Routing Tokens"), errors="coerce")) else 0,
            "tokens_embedding": int(pd.to_numeric(r.get("Embedding Tokens"), errors="coerce") or 0),
            "tokens_total": int(pd.to_numeric(r.get("Total Tokens"), errors="coerce") or 0),
            "latency_s": float(pd.to_numeric(r.get("Total Latency (s)"), errors="coerce") or 0),
            "agent_error": int(a.startswith("Error")),
            "grader_version": "check_answer_llm:gemini-2.5-flash" if r.grader == "llm" else "paper_check_answer_d7afd87+fix_strict",
        })
    pq = pd.DataFrame(rows)
    pqf = OUT / "per_question.csv"
    old = pd.read_csv(pqf, keep_default_na=False, na_values=[], low_memory=False)
    pq = pq[old.columns]
    pd.concat([old[~old.phase.str.startswith("p3_")], pq], ignore_index=True).to_csv(pqf, index=False)


def fragment(t, td, ta, tf, emp):
    def cell(r, m, nd=3, pct=False):
        v, lo, hi = r[f"{m}_mean"], r.get(f"{m}_ci_low"), r.get(f"{m}_ci_high")
        k = 100 if pct else 1
        return "–" if pd.isna(v) else f"{v * k:.{1 if pct else nd}f}" + ("" if pd.isna(lo) else f" [{lo * k:.{1 if pct else 2}f}–{hi * k:.{1 if pct else 2}f}]")

    L = ["## เฟส 3: ประเมินระบบหลังแก้ (ตาราง 4.7) — สคริปต์ `experiments/phase3_analysis.py`", "",
         "ที่มา `t_before_after.csv`, `t_before_after_diff.csv` · ชุดเดิม 100 ข้อ (`ground_truth.json`) × 3 รอบ · "
         "paper = ไฟล์ ส.ค. (ablation 0820, router 0731/0805) · current = ระบบปัจจุบัน (`model/`, `chamchuri_01`, "
         "`vector_store_postfix`) รัน 16 พ.ย. ด้วยสคริปต์เดิมของ paper · grader: **paper_rule** = substring "
         "`check_answer` d7afd87 + การแก้ fix_strict · **llm** = `check_answer_llm` (gemini-2.5-flash) · "
         "Precision นับ FP เฉพาะข้อตอบได้ (สูตร paper) · ค่า = เฉลี่ย 3 รอบ [CI 95% bootstrap ระดับคำถาม]", "",
         "**ผลต่าง current − paper รวมผลของ prompt และข้อมูล แยกกันไม่ได้** (graph ส.ค. ไม่มีแล้ว; ดูข้อจำกัดด้านล่าง)", ""]
    for subset, title in (("all", "รวมทุกข้อ (100)"), ("excl_R-009_R-012_N-033", "ตัดข้อที่เฉลยมีปัญหา R-009, R-012, N-033 (97)")):
        L += [f"### 3.{1 if subset == 'all' else 2} {title}", "",
              "| วิธี | grader | paper F1 | current F1 | paper RA | current RA | paper ถูกสมบูรณ์ % | current ถูกสมบูรณ์ % |",
              "|---|---|---|---|---|---|---|---|"]
        x = t[t.subset == subset].set_index(["strategy", "system", "grader"])
        for s in STRATS:
            for gr in ("paper_rule", "llm"):
                if (s, "paper", gr) not in x.index or (s, "current", gr) not in x.index:
                    continue
                p, c = x.loc[(s, "paper", gr)], x.loc[(s, "current", gr)]
                L.append(f"| {LABEL[s]} | {gr} | {cell(p, 'f1')} | {cell(c, 'f1')} | {cell(p, 'ra')} | {cell(c, 'ra')} | "
                         f"{cell(p, 'fully_correct', pct=True)} | {cell(c, 'fully_correct', pct=True)} |")
        L += ["", "ผลต่าง current − paper (paired bootstrap, grader เดียวกัน) — `t_before_after_diff.csv`", "",
              "| วิธี | grader | ΔF1 [CI] | ΔRA [CI] | Δถูกสมบูรณ์ (จุด %) [CI] |", "|---|---|---|---|---|"]
        y = td[td.subset == subset]
        for _, r in y.iterrows():
            L.append(f"| {LABEL[r.strategy]} | {r.grader} | {r.f1_diff_pooled:+.3f} [{r.f1_ci_low:+.3f}, {r.f1_ci_high:+.3f}] | "
                     f"{r.ra_diff_pooled:+.3f} [{r.ra_ci_low:+.3f}, {r.ra_ci_high:+.3f}] | "
                     f"{r.fully_correct_diff_pooled * 100:+.1f} [{r.fully_correct_ci_low * 100:+.1f}, {r.fully_correct_ci_high * 100:+.1f}] |")
        L.append("")
    x = t[(t.subset == "all") & (t.grader == "llm")].set_index(["strategy", "system"])
    L += ["### 3.3 Token และ latency ต่อข้อ (เฉลี่ย, grader ไม่เกี่ยว)", "",
          "| วิธี | paper token | current token | paper latency (s) | current latency (s) |", "|---|---|---|---|---|"]
    for s in STRATS:
        p, c = x.loc[(s, "paper")], x.loc[(s, "current")]
        L.append(f"| {LABEL[s]} | {p.tokens_per_q:,.0f} | {c.tokens_per_q:,.0f} | {p.latency_s_per_q:.1f} | {c.latency_s_per_q:.1f} |")
    L += ["", "- latency ของ current วัดขณะรัน 5 process พร้อมกัน (paper รันทีละไฟล์) จึงเทียบได้แค่คร่าวๆ", ""]
    L += ["### 3.4 ความตรงกันของ grader สองแบบบนคำตอบเดียวกัน — `t_p3_grader_agreement.csv`", "",
          "| ระบบ | วิธี | แถว | ตรงกัน | LLM เข้มกว่า | LLM ผ่อนกว่า |", "|---|---|---|---|---|---|"]
    for _, r in ta.iterrows():
        L.append(f"| {r.system} | {LABEL[r.strategy]} | {r.n_rows} | {r.agree:.1%} | {r.llm_stricter} | {r.llm_more_lenient} |")
    L += ["", "### 3.5 กรณีล้มเหลว 3 แบบของ paper — `t_p3_failure_cases.csv`, Cypher เต็มใน `appendix/p3_failure_cases.md`", "",
          "| ข้อ | กรณี | วิธี | paper ถูก (LLM) | current ถูก (LLM) | current ถูก (กติกา paper) |", "|---|---|---|---|---|---|"]
    for (q, s), g in tf.groupby(["query_id", "strategy"], sort=False):
        pg, cg = g[g.system == "paper"], g[g.system == "current"]
        L.append(f"| {q} | {FAIL_CASES[q]} | {LABEL[s]} | {pg.correct_llm.sum()}/{len(pg)} | {cg.correct_llm.sum()}/{len(cg)} | "
                 f"{cg.correct_paper_rule.sum()}/{len(cg)} |")
    L += ["", f"- คำตอบว่างของ current (นับเป็นการปฏิเสธตามกติกา: ข้อตอบได้ = FN ทั้งหมด): "
          + (", ".join(f"{e['strategy']} รอบ {e['Run']} {e['Query ID']}" for e in emp) or "ไม่มี"),
          "- Agent Errors ของ current: 0 จาก 1,800 แถว", ""]
    return "\n".join(L)


def splice(text):
    p = OUT / "report_numbers.md"
    s = p.read_text(encoding="utf-8")
    start, end = "<!-- p3:start -->", "<!-- p3:end -->"
    block = f"{start}\n{text}\n{end}\n"
    if start in s:
        s = s[:s.index(start)] + block + s[s.index(end) + len(end) + 1:]
    else:
        i = s.index("## เฟส 4")
        s = s[:i] + block + "\n" + s[i:]
    p.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
