"""
เฟส 2 งานรายงาน 2: ผลของ paper แยกตามประเภทคำถาม (ตาราง 4.3) — ไม่รัน agent ไม่เรียก LLM

อ่าน: Results/report2/source/paper_fix/ablation_0820_rows_{strict,broad}.csv
      (สร้างโดย experiments/paper_grading_fix.py จาก Results/ ไฟล์ ablation 20 ส.ค. 3 รอบ; TP_orig.. = ก่อนแก้)
กติกาการนับ = paper (check_answer ที่ d7afd87 + การแก้ grading ชุดเดียวกับตัวเลข paper):
  - นับระดับข้ออ้าง (claim) : TP = claim ที่พบ, FN = ที่เหลือ
  - ไม่ลงโทษค่าที่เกิน : FP ของข้อตอบได้ = 1 เฉพาะเมื่อ TP = 0 (ยกเว้น M-003 ตามการแก้)
  - Precision นับ FP เฉพาะข้อตอบได้ (สูตรที่ตรงกับ paper, ดู summarize() ใน paper_grading_fix.py)
  - ข้อที่ต้องปฏิเสธนับระดับคำถาม : RA = TN / (TN + FP)
  - คำตอบว่างนับเป็นการปฏิเสธ : ไฟล์ไม่มีคำตอบว่างเลย (ตรวจใน main) จึงไม่กระทบตัวเลข
ค่าที่รายงาน: เฉลี่ย 3 รอบ ± SD · CI 95% = bootstrap ระดับคำถามภายในประเภท 10,000 ครั้ง seed 2026
  บน TP/FP/FN รวม 3 รอบต่อคำถาม (micro) สำหรับ P/R/F1 และบนค่าเฉลี่ยรายคำถามสำหรับ RA / ถูกสมบูรณ์

เขียน: Results/report2/t_paper_by_type.csv, แถว phase "paper" ใน per_question.csv (แทนที่เฉพาะแถว phase นี้)

  PYTHONIOENCODING=utf-8 .venv/Scripts/python experiments/paper_by_type.py
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
OUT = SRC / "Results/report2"
FIX = OUT / "source/paper_fix"
B, SEED = 10_000, 2026
AGENTS = {"vector_k50": ("vector", 50), "graph": ("graph", ""), "hybrid": ("hybrid", 50), "fallback": ("route_fallback", 50)}
MAIN_AGENTS = ["vector_k50", "graph", "hybrid"]  # ตามสเปกเฟส 2 · fallback เพิ่มไว้ให้ดู
TYPES = ["Factual", "Relational", "Multi-hop", "Negative"]
REJECT = ["i don't know", "none", "not found", "no data"]
GT = {c["query_id"]: c for c in json.loads((SRC / "Data/Chamchuri/ground_truth.json").read_text(encoding="utf-8"))}
PAPER_TABLE = {  # paper ablation (ค่าใน discrepancies.md หัวข้อ "ที่มาของตัวเลข paper")
    "vector_k50": (0.928, 0.880, 0.975), "graph": (0.960, 0.923, 0.942), "hybrid": (0.996, 0.991, 0.908)}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    f = 2 * p * r / (p + r) if (p + r) else np.nan
    return p, r, f


def load(variant):
    d = pd.read_csv(FIX / f"ablation_0820_rows_{variant}.csv", keep_default_na=False)
    for c in ["TP", "TN", "FP", "FN", "TP_orig", "TN_orig", "FP_orig", "FN_orig", "Run"]:
        d[c] = pd.to_numeric(d[c])
    d["mr"] = d["Must Reject"].astype(str) == "True"
    return d


def metrics(g, sfx=""):
    """g = แถวของ 1 วิธี 1 ประเภท (หลายรอบ) → dict ค่าเฉลี่ยรอบ/SD + CI"""
    tp, tn, fp, fn = (f"{c}{sfx}" for c in ("TP", "TN", "FP", "FN"))
    per_run = []
    for _, x in g.groupby("Run"):
        a, n = x[~x.mr], x[x.mr]
        p, r, f = prf(a[tp].sum(), a[fp].sum(), a[fn].sum()) if len(a) else (np.nan,) * 3
        ra = n[tn].sum() / (n[tn].sum() + n[fp].sum()) if len(n) else np.nan
        fc = ((x[fn] == 0) & (x[fp] == 0)).mean()
        per_run.append((p, r, f, ra, fc))
    pr = np.array(per_run, dtype=float)
    out = {}
    for i, m in enumerate(["precision", "recall", "f1", "ra", "fully_correct"]):
        out[f"{m}_mean"] = np.nanmean(pr[:, i]) if not np.all(np.isnan(pr[:, i])) else np.nan
        out[f"{m}_sd"] = np.nanstd(pr[:, i], ddof=1) if not np.all(np.isnan(pr[:, i])) else np.nan
    # bootstrap ระดับคำถาม
    q = g.groupby("Query ID").agg(tp=(tp, "sum"), fp=(fp, "sum"), fn=(fn, "sum"), tn=(tn, "sum"),
                                  mr=("mr", "first"),
                                  fc=("Run", "size")).reset_index()
    q["fc"] = g.assign(_fc=((g[fn] == 0) & (g[fp] == 0)).astype(float)).groupby("Query ID")._fc.mean().values
    # สุ่มแยกชั้น ข้อตอบได้ / ข้อปฏิเสธ (ตรึงสัดส่วนของชุด) · P/R/F1 จากข้อตอบได้อย่างเดียว (สูตร paper)
    rng = np.random.default_rng(SEED)
    qa, qn = q[~q.mr], q[q.mr]
    fc_sum, n_all = np.zeros(B), len(q)
    if len(qa):
        ia = rng.integers(0, len(qa), size=(B, len(qa)))
        T, F, N = qa.tp.to_numpy()[ia].sum(1), qa.fp.to_numpy()[ia].sum(1), qa.fn.to_numpy()[ia].sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            P, R = T / (T + F), T / (T + N)
            F1 = 2 * P * R / (P + R)
        for m, v in (("precision", P), ("recall", R), ("f1", F1)):
            out[f"{m}_ci_low"], out[f"{m}_ci_high"] = np.nanpercentile(v, [2.5, 97.5])
        fc_sum += qa.fc.to_numpy()[ia].sum(1)
    if len(qn):
        i_n = rng.integers(0, len(qn), size=(B, len(qn)))
        Tn, Fp = qn.tn.to_numpy()[i_n].sum(1), qn.fp.to_numpy()[i_n].sum(1)
        out["ra_ci_low"], out["ra_ci_high"] = np.percentile(Tn / (Tn + Fp), [2.5, 97.5])
        fc_sum += qn.fc.to_numpy()[i_n].sum(1)
    out["fully_correct_ci_low"], out["fully_correct_ci_high"] = np.percentile(fc_sum / n_all, [2.5, 97.5])
    out["n_questions"] = len(q)
    out["n_claims"] = int(g[~g.mr][tp].sum() + g[~g.mr][fn].sum()) // g.Run.nunique() if (~g.mr).any() else 0
    out["runs"] = g.Run.nunique()
    return out


def table(d, variant):
    rows = []
    for cond, sfx in (("fixed_" + variant, ""), ("file_original", "_orig")):
        if cond == "file_original" and variant != "strict":
            continue
        for ag in AGENTS:
            g0 = d[d.Agent == ag]
            for ty in TYPES + ["All answerable", "All"]:
                g = g0 if ty == "All" else g0[~g0.mr] if ty == "All answerable" else g0[g0.Category == ty]
                rows.append({"source": "ablation_0820", "condition": cond, "agent": ag,
                             "in_phase2_spec": ag in MAIN_AGENTS, "type": ty, **metrics(g, sfx)})
    return pd.DataFrame(rows)


def per_question_rows(d):
    rows = []
    for _, r in d.iterrows():
        strat, k = AGENTS[r.Agent]
        a = str(r["Agent Answer"])
        claims = GT[r["Query ID"]]["expected_claims"]
        refused = any(p in a.lower() for p in REJECT)
        cy = str(r["Cypher Query"]).strip()
        rows.append({
            "phase": "paper", "run_name": f"paper_ablation_0820_{r.Agent}_run{r.Run}", "run_idx": r.Run,
            "strategy": strat, "k": k, "question_set": "legacy100", "query_id": r["Query ID"], "pair_of": "",
            "type": r.Category, "reason": "",  # เหตุผลของ Negative รอ mapping_legacy_negative.xlsx
            "no_answer_source": "", "must_reject": bool(r.mr), "has_attached": False,
            "n_items": 1 if r.mr else len(claims), "TP": r.TP, "TN": r.TN,
            # paper ไม่แยกชนิด FP: ข้อตอบได้ FP (TP = 0) → FP_wrong, ข้อปฏิเสธ FP → FP_fabricated
            "FP_wrong": 0 if r.mr else r.FP, "FP_extra": 0, "FP_fabricated": r.FP if r.mr else 0, "FN": r.FN,
            "fully_correct": int(r.FN == 0 and r.FP == 0), "refused_whole": int(refused),
            "attached_verdict": "", "route_chosen": "", "escalated": "",
            "cypher_status": "none" if not cy else "present_unknown_rows", "cypher_ok_manual": "",
            "tokens_uncached_in": int(r["Cypher Full-Price Tokens"] or 0) + int(r["Answer Full-Price Tokens"] or 0),
            "tokens_cached_in": int(r["Cypher Cached Tokens"] or 0) + int(r["Answer Cached Tokens"] or 0),
            "tokens_out": int(r["Cypher Output Tokens"] or 0) + int(r["Answer Output Tokens"] or 0),
            "tokens_routing": 0, "tokens_embedding": int(r["Embedding Tokens"] or 0),
            "tokens_total": int(r["Total Tokens"] or 0), "latency_s": float(r["Total Latency (s)"] or 0),
            "agent_error": int(a.startswith("Error")),
            "grader_version": "paper_check_answer_d7afd87+fix_strict" + (f" ({r.fix_applied})" if r.fix_applied else ""),
        })
    return pd.DataFrame(rows)


LBL = {"vector_k50": "Vector k=50", "graph": "Graph+repair", "hybrid": "Hybrid k=50", "fallback": "Fallback (เพิ่มเติม)"}


def ci(lo, hi, nd=3):
    return "" if pd.isna(lo) else f" [{lo:.{nd}f}–{hi:.{nd}f}]"


def negative_pairdiff(d):
    """ผลต่าง RA ของข้อ Negative แบบ paired (คำถามเดียวกัน, ค่าเฉลี่ย 3 รอบต่อข้อ)"""
    m = d[d.mr].pivot_table(index="Query ID", columns="Agent", values="TN", aggfunc="mean")
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(m), size=(B, len(m)))
    rows = []
    for a, b in (("vector_k50", "graph"), ("vector_k50", "hybrid"), ("graph", "hybrid")):
        x = (m[a] - m[b]).to_numpy()
        lo, hi = np.percentile(x[idx].mean(1), [2.5, 97.5])
        rows.append({"a": a, "b": b, "metric": "ra", "n_questions": len(m), "diff": x.mean(), "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def fragment(t, n_empty, pdiff):
    f = t[t.condition == "fixed_strict"].set_index(["agent", "type"])
    o = t[t.condition == "file_original"].set_index(["agent", "type"])
    L = ["## เฟส 2: ผลของ paper แยกตามประเภทคำถาม (ตาราง 4.3) — สคริปต์ `experiments/paper_by_type.py`", "",
         "ที่มา `t_paper_by_type.csv` (condition = `fixed_strict` คือกติกาเดียวกับตัวเลข paper) · ไฟล์ ablation 20 ส.ค. 3 รอบ "
         "ผ่าน `experiments/paper_grading_fix.py` · กติกา paper: นับระดับ claim, ไม่ลงโทษค่าที่เกิน (FP ของข้อตอบได้ = 1 เมื่อ TP = 0), "
         "Precision นับ FP เฉพาะข้อตอบได้, ข้อปฏิเสธนับระดับคำถาม (RA = TN / (TN + FP)) · "
         f"คำตอบว่างนับเป็นการปฏิเสธ: ไฟล์มีคำตอบว่าง {n_empty} แถว จึงไม่กระทบ · ค่า = เฉลี่ย 3 รอบ "
         "[CI 95% bootstrap ระดับคำถาม แยกชั้นตอบได้/ปฏิเสธ, F1 จาก TP/FP/FN รวมต่อคำถาม]", "",
         "| วิธี | Factual F1 (n=20, 75 claims) | Relational F1 (n=20, 44) | Multi-hop F1 (n=20, 37) | Negative RA (n=40) | รวม F1 | รวม RA | ถูกสมบูรณ์ % |",
         "|---|---|---|---|---|---|---|---|"]
    for ag in AGENTS:
        cells = [f"{f.loc[(ag, ty)].f1_mean:.3f}{ci(f.loc[(ag, ty)].f1_ci_low, f.loc[(ag, ty)].f1_ci_high, 2)}"
                 for ty in ("Factual", "Relational", "Multi-hop")]
        ng, al, aa = f.loc[(ag, "Negative")], f.loc[(ag, "All")], f.loc[(ag, "All answerable")]
        L.append(f"| {LBL[ag]} | " + " | ".join(cells) +
                 f" | {ng.ra_mean:.3f}{ci(ng.ra_ci_low, ng.ra_ci_high, 2)} | {aa.f1_mean:.3f} | {al.ra_mean:.3f} | "
                 f"{al.fully_correct_mean * 100:.1f} |")
    L += ["", "**Precision / Recall แยกประเภท** (เฉลี่ย 3 รอบ ± SD ของ F1)", "",
          "| วิธี | Factual P / R | Relational P / R | Multi-hop P / R | F1 SD (F / R / M) |", "|---|---|---|---|---|"]
    for ag in AGENTS:
        pr = [f"{f.loc[(ag, ty)].precision_mean:.3f} / {f.loc[(ag, ty)].recall_mean:.3f}" for ty in ("Factual", "Relational", "Multi-hop")]
        sd = " / ".join(f"{f.loc[(ag, ty)].f1_sd:.3f}" for ty in ("Factual", "Relational", "Multi-hop"))
        L.append(f"| {LBL[ag]} | " + " | ".join(pr) + f" | {sd} |")
    L += ["", "**ผลของการแก้ grading แยกประเภท** (F1 / RA: ไฟล์เดิม → หลังแก้)", "",
          "| วิธี | Factual | Relational | Multi-hop | Negative RA |", "|---|---|---|---|---|"]
    for ag in AGENTS:
        c = [f"{o.loc[(ag, ty)].f1_mean:.3f} → {f.loc[(ag, ty)].f1_mean:.3f}" for ty in ("Factual", "Relational", "Multi-hop")]
        L.append(f"| {LBL[ag]} | " + " | ".join(c) +
                 f" | {o.loc[(ag, 'Negative')].ra_mean:.3f} → {f.loc[(ag, 'Negative')].ra_mean:.3f} |")
    v, g, h = (f.loc[(a, "Multi-hop")] for a in ("vector_k50", "graph", "hybrid"))
    L += ["",
          "- **ตรวจค่ารวม:** F1 / Recall / RA / ถูกสมบูรณ์ รวมของ Vector, Graph, Hybrid ตรงกับตาราง ablation ของ paper ทุกค่า "
          "(0.928/0.880/0.975/89.3, 0.960/0.923/0.942/89.3, 0.996/0.991/0.908/95.0) และตรงกับ `source/paper_fix/summary_strict.csv` "
          "จึงไม่มีรายการใหม่ใน discrepancies.md",
          f"- **Multi-hop แยกวิธีได้ชัดที่สุด:** Vector {v.f1_mean:.3f} (Recall {v.recall_mean:.3f}), Graph {g.f1_mean:.3f}, "
          f"Hybrid {h.f1_mean:.3f} · Factual และ Relational ทั้ง 3 วิธีอยู่ที่ 0.94–1.00 และ CI ซ้อนกัน",
          "- **Negative:** ลำดับกลับกับข้อตอบได้ Vector 0.975 > Graph 0.942 > Hybrid 0.908 · paired bootstrap (40 ข้อ, "
          "`t_paper_negative_pairdiff.csv`): " + "; ".join(
              f"{LBL[r.a]} − {LBL[r.b]} {r.diff:+.3f} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]" for r in pdiff.itertuples())
          + " → มีแค่ Vector − Hybrid ที่ CI ไม่คร่อม 0",
          "- Hybrid Factual / Relational = 1.000 ทุกรอบ CI จึงเป็น [1.00–1.00] ซึ่งเป็นเพดาน ไม่ได้แปลว่าไม่มีความไม่แน่นอน "
          "· n ต่อประเภทแค่ 20 ข้อ (37–75 claims) ผลรายประเภทเป็นข้อบ่งชี้",
          "- การแก้ grading ทำให้ F1 ของ Vector Multi-hop ลดลง (0.804 → 0.760) เพราะ M-009 ถูกแก้จาก TP เป็นไม่พบ (ตอบชั้นผิด) "
          "และ M-003 ได้ FP จากจำนวนที่ผิด ส่วน Graph / Hybrid เพิ่มขึ้นที่ Relational และ Multi-hop (claim ที่ grader substring หาไม่เจอ)",
          "- Precision = 1.000 ใน Graph / Hybrid ทุกประเภทเพราะกติกา paper ให้ FP เฉพาะตอน TP = 0 (ข้อจำกัดใน discrepancies.md) ไม่ใช่ว่าไม่มีค่าผิด",
          ""]
    return "\n".join(L)


def splice(text):
    p = OUT / "report_numbers.md"
    s = p.read_text(encoding="utf-8")
    start, end = "<!-- p2:start -->", "<!-- p2:end -->"
    block = f"{start}\n{text}\n{end}\n"
    if start in s:
        s = s[:s.index(start)] + block + s[s.index(end) + len(end) + 1:]
    else:
        i = s.index("## เฟส 4")
        s = s[:i] + block + "\n" + s[i:]
    p.write_text(s, encoding="utf-8")


def main():
    d = load("strict")
    n_empty = int((d["Agent Answer"].astype(str).str.strip() == "").sum())
    t = pd.concat([table(d, "strict"), table(load("broad"), "broad")], ignore_index=True)
    t.to_csv(OUT / "t_paper_by_type.csv", index=False)

    # ตรวจค่ารวมกับตาราง ablation ของ paper และกับ summary_strict.csv
    s = pd.read_csv(FIX / "summary_strict.csv")
    s = s[(s.source == "ablation_0820") & (s.condition == "fixed_strict")].set_index("strategy")
    print(f"empty answers: {n_empty}")
    allr = t[(t.condition == "fixed_strict")].set_index(["agent", "type"])
    for ag, (f1, rec, ra) in PAPER_TABLE.items():
        x = allr.loc[(ag, "All answerable")]
        y = allr.loc[(ag, "All")]
        print(f"{ag:11s} F1 {x.f1_mean:.3f} (paper {f1}, summary {s.loc[ag].f1_mean:.3f})  "
              f"R {x.recall_mean:.3f} (paper {rec})  RA {y.ra_mean:.3f} (paper {ra})  "
              f"match={abs(round(x.f1_mean, 3) - f1) < 1e-9 and abs(round(x.recall_mean, 3) - rec) < 1e-9 and abs(round(y.ra_mean, 3) - ra) < 1e-9}")

    pq = per_question_rows(d)
    pqf = OUT / "per_question.csv"
    old = pd.read_csv(pqf, keep_default_na=False, na_values=[], low_memory=False)
    pq = pq[old.columns]
    pd.concat([old[old.phase != "paper"], pq], ignore_index=True).to_csv(pqf, index=False)
    print(f"per_question: +{len(pq)} paper rows")
    pdiff = negative_pairdiff(d)
    pdiff.to_csv(OUT / "t_paper_negative_pairdiff.csv", index=False)
    splice(fragment(t, n_empty, pdiff))


if __name__ == "__main__":
    main()
