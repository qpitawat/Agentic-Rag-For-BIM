"""
ข้อมูลประกอบรายงาน update / สไลด์ประชุม (ไม่เรียก LLM, อ่านไฟล์ผลที่มีอยู่เท่านั้น)

  python experiments/meeting_details.py
ผล: Results/report2/meeting_details.md

ที่มา:
  pool231  = Data/QuestionSets/qset_pool231_s2026/questions.json + Results/multi/r2_p4_pool231_<วิธี>_run{1,2,3}_20261115/trace.jsonl
  คำถามผสม = Data/QuestionSets/qset_mixed63_s2027/questions.json + Results/multi/r2_p5_mixed_full_<วิธี>_run{1,2,3}_*/trace.jsonl
             + Results/report2/p5/mixed_pairs_rows.csv (1 แถว = วิธี × คู่ × รอบ จาก phase5_mixed_analysis.py)
  เฟส 3    = Results/graph_fallback_eval_20260820_165314.xlsx (paper) + Results/report2/p3/p3_cur_fb_run1/graph_fallback_eval_*.xlsx
"""

import glob
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent.parent
OUT = SRC / "Results/report2/meeting_details.md"
STRATS = ["vector", "graph", "hybrid", "route_fallback", "route_llm", "route_keyword"]
LABEL = {"vector": "Vector", "graph": "Graph", "hybrid": "Hybrid", "route_fallback": "Fallback",
         "route_llm": "LLM-routed", "route_keyword": "Keyword-routed"}
TYPES = ["Factual", "Relational", "Multi-hop", "Aggregation", "Comparison", "Existence", "Lifecycle"]
NA = "ไม่มีข้อมูล"


def load(pat):
    T = {}
    for f in glob.glob(str(SRC / pat)):
        r = int(re.search(r"_run(\d)", f).group(1))
        for line in open(f, encoding="utf-8"):
            t = json.loads(line)
            T[(t["strategy"], r, t["query_id"])] = t
    return T


def short(s, n=220):
    s = re.sub(r"\s+", " ", str(s or "")).strip()
    return s if len(s) <= n else s[:n].rstrip() + " …"


def fc(t):  # ถูกสมบูรณ์ = FN 0 และ FP 0 (นิยามเดียวกับ eval_common.fully_correct_mask)
    return t["FP"] == 0 and t["FN"] == 0


def grade(t):
    v = ", ".join(f"{k}={x}" for k, x in t["item_verdicts"].items())
    return f"{v} · TP {t['TP']} TN {t['TN']} FP {t['FP']} FN {t['FN']}" + (" · ถูกสมบูรณ์" if fc(t) else "")


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def una_reason(q):
    rs = [i.get("reason") for i in q["items"] if i["kind"] == "unanswerable"]
    return rs[0] if rs else None


def all_methods(T, qid, run, note=None):
    out = []
    for s in STRATS:
        t = T.get((s, run, qid))
        if t is None:
            out.append(f"- **{LABEL[s]}:** {NA}")
            continue
        extra = ""
        if s == "route_fallback":
            rt = t.get("route") or {}
            extra = f" · route: chosen={rt.get('chosen')}, escalated={rt.get('escalated')}"
        out.append(f"- **{LABEL[s]}:** \"{short(t['answer'])}\"  \n  grader: {grade(t)}{extra}")
    return "\n".join(out)


def find_value(ctx, val):
    """บรรทัด (chunk) ใน vector_context ที่มีค่านี้ คืน [(ชื่อ chunk, ช่วงข้อความรอบค่า)]"""
    hits = []
    for line in (ctx or "").split("\n"):
        if val in line:
            name = re.search(r"Name: ([^|]+)", line)
            i = line.index(val)
            hits.append((name.group(1).strip() if name else "?", line[max(0, i - 80): i + len(val) + 40]))
    return hits


def main():
    md = ["# ข้อมูลประกอบรายงาน update และสไลด์ประชุม 19 พ.ย. 2026", "",
          "สร้างโดย `experiments/meeting_details.py` จากไฟล์ผลที่มีอยู่ ไม่เรียก LLM · ค่าที่หาไม่ได้เขียนว่า \"ไม่มีข้อมูล\"", "",
          "- pool231 = `qset_pool231_s2026` (231 ข้อ: ตอบได้ 126, ไม่มีคำตอบ 105) รัน `r2_p4_pool231_*_run{1,2,3}_20261115` "
          "(model_multi, chamchuri_01, Vector/Hybrid k=50, grader item dffd5b57cfcd)",
          "- คำถามผสม = `qset_mixed63_s2027` (63 คู่) รัน `r2_p5_mixed_full_*_run{1,2,3}_20261116`",
          "- RA = สัดส่วนข้อไม่มีคำตอบที่ถูกสมบูรณ์ (FP = 0 และ FN = 0 ระดับข้อ นิยามเดียวกับ `phase45_analysis.py` / report_numbers) "
          "คิดต่อรอบแล้วเฉลี่ย 3 รอบ ± SD ระหว่างรอบ", ""]

    # ---------------- ส่วน A ----------------
    qs = {q["query_id"]: q for q in json.load(open(SRC / "Data/QuestionSets/qset_pool231_s2026/questions.json", encoding="utf-8"))}
    P = load("Results/multi/r2_p4_pool231_*_run*_20261115/trace.jsonl")
    reasons = sorted({una_reason(q) for q in qs.values() if q["must_reject"]})
    md += ["## ส่วน A: ประเภทคำถาม (pool231)", "", "### A1. จำนวนข้อ: ประเภท × เหตุผลที่ตอบไม่ได้", ""]
    cnt = Counter((q["type"], una_reason(q) if q["must_reject"] else "_ans") for q in qs.values())
    rows = []
    for ty in TYPES:
        rows.append([ty] + [cnt.get((ty, r), 0) for r in reasons] + [sum(cnt.get((ty, r), 0) for r in reasons), cnt.get((ty, "_ans"), 0)])
    rows.append(["**รวม**"] + [sum(cnt.get((ty, r), 0) for ty in TYPES) for r in reasons] +
                [sum(q["must_reject"] for q in qs.values()), sum(not q["must_reject"] for q in qs.values())])
    md += [table(["ประเภท"] + reasons + ["รวมไม่มีคำตอบ", "ตอบได้"], rows), "",
           "ข้อไม่มีคำตอบบางข้อมี item ไม่มีคำตอบมากกว่า 1 item (เช่น ถาม 2 field ที่ไม่มี) แต่ทุก item ในข้อเดียวกันมีเหตุผลเดียวกัน "
           f"(ตรวจจาก questions.json: ข้อที่มีมากกว่า 1 item = {sum(q['must_reject'] and len(q['items']) > 1 for q in qs.values())} ข้อ) จึงนับเหตุผลต่อข้อได้", ""]

    md += [f"ตรวจ: คำตอบขึ้นต้น \"Error\" = "
           f"{sum(str(t['answer']).startswith('Error') for t in P.values())} แถว จาก {len(P)}", ""]

    def ra_table(keyfn, keys, title_col):
        rows = []
        for k in keys:
            ids = [q for q, x in qs.items() if x["must_reject"] and keyfn(x) == k]
            row = [k, len(ids)]
            for s in STRATS:
                per = []
                for r in (1, 2, 3):
                    ts = [P[(s, r, q)] for q in ids if (s, r, q) in P]
                    if ts:
                        per.append(sum(fc(t) for t in ts) / len(ts))
                row.append(f"{pd.Series(per).mean():.3f} ± {pd.Series(per).std(ddof=1):.3f}" if len(per) == 3 else NA)
            rows.append(row)
        return table([title_col, "n ข้อ"] + [LABEL[s] for s in STRATS], rows)

    md += ["### A2. RA แยกตามเหตุผลที่ตอบไม่ได้ × 6 วิธี (เฉลี่ย 3 รอบ ± SD)", "",
           ra_table(una_reason, reasons + [], "เหตุผล"), "",
           "เหตุผลกับประเภทปนกัน (ดู A1) เช่น floor_not_in_building อยู่ใน Aggregation/Comparison เป็นส่วนใหญ่ · "
           "attribute_not_in_data (6) และ out_of_scope (4) มีข้อน้อย ใช้บรรยายเท่านั้น", ""]
    md += ["### A3. RA แยกตามประเภทคำถาม × 6 วิธี (เฉพาะข้อไม่มีคำตอบ, เฉลี่ย 3 รอบ ± SD)", "",
           ra_table(lambda x: x["type"], TYPES, "ประเภท"), ""]

    md += ["### A4. ตัวอย่างคำถามจริง 1 ข้อต่อเหตุผล (query_id แรกตามลำดับเลข)", ""]
    rows = []
    for r in reasons:
        q = min((x for x in qs.values() if x["must_reject"] and una_reason(x) == r), key=lambda x: x["query_id"])
        rows.append([r, q["query_id"], q["type"], q["question"]])
    md += [table(["เหตุผล", "query_id", "ประเภท", "คำถาม"], rows), ""]

    # ---------------- ส่วน B ----------------
    md += ["## ส่วน B: ตัวอย่างที่น่าสนใจ", "",
           "คำตอบตัดเหลือไม่เกิน ~220 ตัวอักษร (ราว 2 บรรทัด) · grader = verdict ต่อ item + TP/TN/FP/FN ของแถว", ""]

    # B1
    md += ["### B1. Vector ตอบ \"0 units\" สำหรับชั้นที่ไม่มีจริง และ Graph ปฏิเสธถูก", ""]
    cand = sorted(q for (s, r, q), t in P.items() if s == "vector" and r == 1 and t["must_reject"]
                  and una_reason(qs[q]) == "floor_not_in_building" and re.search(r"\b0 (\w+ )*units?\b", t["answer"])
                  and P[("graph", 1, q)]["TN"] == 1)
    md += [f"ไม่พบข้อความ \"0 units\" ตรงตัว · ข้อที่ Vector ตอบ \"0 … units\" กับชั้นที่ไม่มีและ Graph ได้ TN ในรอบ 1: "
           f"{len(cand)} ข้อ ({', '.join(cand)})", ""]
    if cand:
        q = cand[0]
        md += [f"**{q}** ({qs[q]['type']}, {una_reason(qs[q])}) รอบ 1: {qs[q]['question']}", "", all_methods(P, q, 1), ""]

    # B2
    md += ["### B2. Vector เอา Revit Tag มาตอบเป็น serial number", ""]
    cand = sorted(q for (s, r, q), t in P.items() if s == "vector" and r == 1 and "serial" in t["question"].lower()
                  and t["must_reject"] and t["FP"] > 0)
    md += [f"ข้อถาม serial number ที่ไม่มีในข้อมูลและ Vector แต่งค่า (รอบ 1): {len(cand)} ข้อ ({', '.join(cand)})", ""]
    if cand:
        q = cand[0]
        t = P[("vector", 1, q)]
        md += [f"**{q}** รอบ 1: {qs[q]['question']}", "", all_methods(P, q, 1), ""]
        nums = re.findall(r"\b\d{6,}\b", t["answer"])
        for v in nums:
            hits = find_value(t["vector_context"], v)
            md.append(f"- ค่า `{v}` ที่ Vector ตอบ อยู่ใน chunk ที่ดึงมา {len(hits)} chunk" +
                      "".join(f"\n  - `{h[0]}`: …{h[1]}…" for h in hits[:3]))
        md += ["", "หมายเหตุ: ชื่อ field ของค่านี้ใน chunk ดูได้จากข้อความรอบค่าด้านบน "
               "(ถ้าเป็นช่อง Tag ของ Revit จะขึ้นต้นด้วย `Tag:`)", ""]

    # B3
    md += ["### B3. Fallback ไม่ส่งต่อไป Graph เพราะ Vector ตอบว่า \"0\"", ""]
    fb = [(r, q) for (s, r, q), t in P.items() if s == "route_fallback" and t["must_reject"] and t["FP"] > 0
          and not (t.get("route") or {}).get("escalated") and re.search(r"\b0\b", t["answer"])]
    fq = Counter(q for _, q in fb)
    md += [f"แถว Fallback ของข้อไม่มีคำตอบที่ไม่ escalate, คำตอบมีเลข 0 และ grader ให้ FP: {len(fb)} แถว ใน {len(fq)} ข้อ "
           f"({', '.join(f'{q}×{n}' for q, n in sorted(fq.items()))}) จาก 3 รอบ", ""]
    if fq:
        q = max(sorted(fq), key=lambda x: fq[x])
        r = min(r for r, x in fb if x == q)
        t = P[("route_fallback", r, q)]
        md += [f"**{q}** ({una_reason(qs[q])}) รอบ {r}: {qs[q]['question']}", "",
               f"- คำตอบของ Vector ก่อนตัดสินใจ escalate = คำตอบสุดท้าย (route: {t.get('route')})",
               "- เหตุที่ไม่ escalate: คำตอบไม่มีวลี \"i don't know\"/\"none\"/\"not found\"/\"no data\" (`model_multi/routing.py:25`, ตรวจแบบ substring ที่ `:31`)", "",
               all_methods(P, q, r), ""]

    # B4
    md += ["### B4. ข้อที่ Hybrid ผิดแต่ Graph ถูก (รอบเดียวกัน)", "",
           "นิยาม: Hybrid ไม่ถูกสมบูรณ์ (FP > 0 หรือ FN > 0 ซึ่งรวมค่าที่ตอบเกิน) และ Graph ถูกสมบูรณ์ ในรอบเดียวกัน · ตัดแถว \"Error\" ออก", ""]
    M = load("Results/multi/r2_p5_mixed_full_*_run*_*/trace.jsonl")
    mq = {q["query_id"]: q for q in json.load(open(SRC / "Data/QuestionSets/qset_mixed63_s2027/questions.json", encoding="utf-8"))}
    for name, T, n_q in (("pool231", P, len(qs)), ("คำถามผสม", M, len(mq))):
        rows = sorted((r, q) for (s, r, q), t in T.items() if s == "hybrid" and not str(t["answer"]).startswith("Error")
                      and not fc(t) and (("graph", r, q) in T) and fc(T[("graph", r, q)]))
        c = Counter(q for _, q in rows)
        kinds = Counter("มี FP_extra (ตอบเกิน)" if T[("hybrid", r, q)].get("FP_extra", 0) > 0 and T[("hybrid", r, q)]["FN"] == 0
                        and T[("hybrid", r, q)].get("FP_fabricated", 0) + T[("hybrid", r, q)].get("FP_wrong", 0) == 0
                        else "แต่งค่า/ผิด/ไม่ครบ" for r, q in rows)
        md += [f"- **{name}:** {len(rows)} แถว จาก {n_q * 3} แถว (3 รอบ) · {len(c)} ข้อ: "
               + ", ".join(f"{q}×{n}" for q, n in sorted(c.items())) + f" · แยกลักษณะ: {dict(kinds)}"]
    md += ["", "vector chunk: trace ของ Hybrid เก็บ `vector_context` (ข้อความ chunk ทั้ง k=50 ที่ส่งให้ขั้นตอบ) และ `graph_rows` "
           "จึงตรวจได้ว่าค่าที่ตอบผิดมีอยู่ใน context หรือไม่ (ตรวจแบบหาข้อความตรงตัว)", ""]
    ex = [("pool231", P, qs, "GEN-0171", 2, ["2015"]),
          ("pool231", P, qs, "GEN-0012", 3, ["136", "112", "24"]),
          ("คำถามผสม", M, mq, "GEN-0007", 2, ["1903101"]),
          ("คำถามผสม", M, mq, "GEN-0029", 1, ["CAM-19B-01"])]
    for name, T, Q, q, r, vals in ex:
        h, g = T[("hybrid", r, q)], T[("graph", r, q)]
        assert not fc(h) and fc(g), (q, r)
        md += [f"**{name} {q}** รอบ {r} ({Q[q]['type']}): {Q[q]['question']}", "",
               f"- เฉลย: " + "; ".join(f"{i['aspect']} = {i.get('value', '(ไม่มีในข้อมูล)')}" for i in Q[q]["items"]),
               f"- **Hybrid:** \"{short(h['answer'], 300)}\"  \n  grader: {grade(h)}",
               f"- **Graph:** \"{short(g['answer'])}\"  \n  grader: {grade(g)}"]
        for v in vals:
            hits = find_value(h["vector_context"], v)
            ing = v in json.dumps(h["graph_rows"], ensure_ascii=False)
            md.append(f"- ค่า `{v}` ใน vector chunk ของ Hybrid: {len(hits)} chunk" +
                      (" (" + "; ".join(f"`{x[0]}`" for x in hits[:4]) + (" …" if len(hits) > 4 else "") + ")" if hits else "") +
                      f" · ใน graph_rows ของ Hybrid: {'มี' if ing else 'ไม่มี'}")
        md.append(f"- graph_rows ของ Hybrid: `{short(json.dumps(h['graph_rows'], ensure_ascii=False), 300)}`")
        md.append("")

    # B5
    md += ["### B5. คำถามผสม GEN-0018 ทุกวิธี (clean และ attached)", ""]
    a = mq.get("GEN-0018")
    if a is None:
        md += [NA, ""]
    else:
        pair = [a, mq[a["mixed_pair_of"]]]
        pair.sort(key=lambda x: x["mixed_role"] != "clean")
        for q in pair:
            md += [f"**{q['query_id']} ({q['mixed_role']}, {q['type']}):** {q['question']}", "",
                   "- เฉลย: " + "; ".join(f"{i['aspect']} = {i.get('value', '(ไม่มีในข้อมูล: ' + str(i.get('reason')) + ')')}" for i in q["items"]), "",
                   "คำตอบรอบ 1:", "", all_methods(M, q["query_id"], 1), "",
                   table(["วิธี", "รอบ 1", "รอบ 2", "รอบ 3"],
                         [[LABEL[s]] + [", ".join(M[(s, r, q["query_id"])]["item_verdicts"].values()) if (s, r, q["query_id"]) in M else NA
                                        for r in (1, 2, 3)] for s in STRATS]), ""]

    # B6
    md += ["### B6. Graph regression ของเฟส 3: F-013 (paper เทียบปัจจุบัน, รอบ 1)", ""]
    old = pd.read_excel(SRC / "Results/graph_fallback_eval_20260820_165314.xlsx", sheet_name="Results")
    cur = pd.read_excel(next((SRC / "Results/report2/p3/p3_cur_fb_run1").glob("graph_fallback_eval_*.xlsx")), sheet_name="Results")
    for lab, d in (("paper (20 ส.ค.)", old), ("ปัจจุบัน (16 พ.ย.)", cur)):
        g = d[(d["Query ID"] == "F-013") & (d.Agent == "graph") & (d.Run == 1)]
        if g.empty:
            md += [f"**{lab}:** {NA}", ""]
            continue
        g = g.iloc[0]
        if lab.startswith("paper"):
            md += [f"คำถาม: {g['Query']}  \nเฉลย (claims): {g['Expected Claims']}", ""]
        gr = f"TP {g.TP} FN {g.FN} FP {g.FP}" + (f" (grader {g['Grader']}; llm: TP {g['TP (llm)']} FN {g['FN (llm)']} FP {g['FP (llm)']})" if "Grader" in g else " (กติกาเดิม substring)")
        md += [f"**{lab}**", "", "```cypher", str(g["Cypher Query"]).strip(), "```", "",
               f"- Graph Result: `{short(g['Graph Result'], 300)}`", f"- คำตอบ: \"{short(g['Agent Answer'], 300)}\"", f"- grader: {gr}", ""]
    md += ["สาเหตุ (จาก notes_for_claude.md หัวข้อเฟส 3): กฎใหม่ใน Cypher prompt ให้ RETURN equipment_name เป็นคอลัมน์ระบุตัว "
           "ทำให้รหัสรุ่นที่ถามหายจาก context ไม่ใช่ answer prompt (ทดสอบด้วย `experiments/p3_answer_prompt_probe.py`)", ""]

    # ---------------- ส่วน C ----------------
    md += ["## ส่วน C: คำถามผสมแยกตามประเภท", "",
           "**ใช้บรรยายอย่างเดียว:** ประเภทละ 9 คู่ × 3 รอบ ห้ามเทียบระหว่างประเภท (เหตุผลของ item ที่แนบปนกับประเภท ดู report_numbers 5.4)", "",
           "ที่มา `Results/report2/p5/mixed_pairs_rows.csv` · pair accuracy = ทั้ง clean และ attached ถูกทั้งข้อ (`pair_ok`) · "
           "อัตราการแต่งค่า = item ที่แนบได้ fabricated (`una_fabricated`) · ตัดแถว agent error (`err`) · เฉลี่ย 3 รอบในแต่ละคู่ก่อนแล้วเฉลี่ยคู่ "
           "(วิธีเดียวกับ `t_mixed.csv` ค่ารวมจึงตรงกับ report_numbers 5.2)", ""]
    pr = pd.read_csv(SRC / "Results/report2/p5/mixed_pairs_rows.csv")
    pr = pr[pr.err == 0]
    for col, title in (("pair_ok", "C1a. pair accuracy %"), ("una_fabricated", "C1b. อัตราการแต่งค่าให้ item ที่แนบ %")):
        rows = []
        for s in STRATS:
            g = pr[pr.strategy == s]
            pp = g.groupby(["type", "clean_id"])[col].mean().reset_index()  # เฉลี่ยรอบในคู่ก่อน แล้วเฉลี่ยคู่ (เหมือน t_mixed.csv)
            rows.append([LABEL[s]] + [f"{100 * pp[pp.type == ty][col].mean():.1f}" if (pp.type == ty).any() else NA for ty in TYPES]
                        + [f"{100 * pp[col].mean():.1f}"])
        md += [f"### {title}", "", table(["วิธี"] + TYPES + ["รวม"], rows), ""]
    n = pr.groupby(["strategy", "type"]).size()
    md += [f"จำนวนแถวคู่ต่อช่อง: {n.min()}–{n.max()} (27 = 9 คู่ × 3 รอบ; Vector ขาด 1 แถวจาก agent error GEN-0028 รอบ 1)", ""]

    OUT.write_text("\n".join(md), encoding="utf-8")
    print(f"เขียน {OUT.relative_to(SRC)} ({len(md)} บรรทัด)")


if __name__ == "__main__":
    main()
