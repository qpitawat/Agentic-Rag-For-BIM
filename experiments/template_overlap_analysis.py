"""
แยกผลตาม template ที่อยู่ / ไม่อยู่ในชุดที่ใช้ปรับ prompt (qset_n300_s3) — ไม่เรียก LLM

  python experiments/template_overlap_analysis.py
ผล: Results/report2/template_overlap.md, t_template_group.csv, t_template_prompt_check.csv

กลุ่ม = คอลัมน์ in_qset_n300_s3 ของ t_template_prompt_overlap.csv (True 22 template, False 8 template)
pool231: Results/multi/r2_p4_pool231_<วิธี>_run{1,2,3}_20261115/trace.jsonl
คำถามผสม: Results/report2/p5/mixed_pairs_rows.csv (template ของคู่ = template ของข้อ clean)
ถูกสมบูรณ์ = FP 0 และ FN 0 (eval_common.fully_correct_mask) · RA = ถูกสมบูรณ์ของข้อไม่มีคำตอบ (เหมือน phase45_analysis.py)
ค่าต่อข้อ = เฉลี่ย 3 รอบก่อน · CI: bootstrap 10,000 รอบ seed 2026 สุ่มข้อแยกในแต่ละกลุ่ม
(สองกลุ่มเป็นคนละข้อ จับคู่ระดับข้อไม่ได้; สำหรับ "ถูกสมบูรณ์" สุ่มแยกชั้นตอบได้/ไม่มีคำตอบภายในกลุ่ม)
"""

import glob
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
R2 = SRC / "Results/report2"
STRATS = ["vector", "graph", "hybrid", "route_fallback", "route_llm", "route_keyword"]
LABEL = {"vector": "Vector", "graph": "Graph", "hybrid": "Hybrid", "route_fallback": "Fallback",
         "route_llm": "LLM-routed", "route_keyword": "Keyword-routed"}
B, SEED = 10_000, 2026
MIN_N = 10  # เกณฑ์ที่ใช้บอกว่า "ข้อน้อยเกินจะสรุป" (ต่อกลุ่ม ต่อเมตริก) — ตั้งไว้ก่อนดูผล
PROMPT = SRC / "model_multi/GraphAgent.py"
SEGMENTS = [(138, 296, "few-shot ของ Cypher prompt (_FEW_SHOT_EXAMPLES)"), (299, 458, "กฎของ Cypher prompt (_build_cypher_prompt)"),
            (478, 532, "answer prompt (_build_answer_prompt)")]


def boot_mean(x, rng, strata=None):
    """คืน (B,) ค่าเฉลี่ยจากการสุ่มซ้ำ; strata = array ของชั้น (สุ่มแยกชั้นแล้วถ่วงตามขนาดชั้นเดิม)"""
    x = np.asarray(x, float)
    if strata is None:
        return x[rng.integers(0, len(x), (B, len(x)))].mean(1)
    tot = np.zeros(B)
    for s in np.unique(strata):
        xs = x[strata == s]
        tot += xs[rng.integers(0, len(xs), (B, len(xs)))].sum(1)
    return tot / len(x)


def ci(a):
    return np.percentile(a, 2.5), np.percentile(a, 97.5)


def compare(df, val, group, rng, strata=None):
    """df: 1 แถวต่อข้อ; คืน dict ของทั้งสองกลุ่ม + ผลต่าง (ใน − นอก)"""
    a, b = df[df[group]], df[~df[group]]
    if len(a) == 0 or len(b) == 0:
        return None
    ba = boot_mean(a[val], rng, a[strata].values if strata else None)
    bb = boot_mean(b[val], rng, b[strata].values if strata else None)
    d = ba - bb
    return {"n_in": len(a), "n_out": len(b), "in": a[val].mean(), "out": b[val].mean(), "diff": a[val].mean() - b[val].mean(),
            "diff_ci_low": ci(d)[0], "diff_ci_high": ci(d)[1], "in_ci": ci(ba), "out_ci": ci(bb)}


def pool231_frame(tpl):
    qs = {q["query_id"]: q for q in json.load(open(SRC / "Data/QuestionSets/qset_pool231_s2026/questions.json", encoding="utf-8"))}
    rows = []
    for f in glob.glob(str(SRC / "Results/multi/r2_p4_pool231_*_run*_20261115/trace.jsonl")):
        for line in open(f, encoding="utf-8"):
            t = json.loads(line)
            rows.append({"strategy": t["strategy"], "qid": t["query_id"], "run": int(re.search(r"_run(\d)", f).group(1)),
                         "fc": float(t["FP"] == 0 and t["FN"] == 0), "err": str(t["answer"]).startswith("Error")})
    d = pd.DataFrame(rows)
    assert not d.err.any()
    q = d.groupby(["strategy", "qid"]).agg(fc=("fc", "mean"), runs=("run", "nunique")).reset_index()
    q["template"] = q.qid.map(lambda x: qs[x]["provenance"]["template"])
    q["type"] = q.qid.map(lambda x: qs[x]["type"])
    q["reject"] = q.qid.map(lambda x: qs[x]["must_reject"])
    q["in_set"] = q.template.map(tpl)
    assert q.in_set.notna().all() and (q.runs == 3).all()
    return q


def mixed_frame(tpl):
    pr = pd.read_csv(R2 / "p5/mixed_pairs_rows.csv")
    pr = pr[pr.err == 0]
    p = pr.groupby(["strategy", "clean_id", "template", "type"])[["fc_clean", "fc_attached", "una_ra", "pair_ok"]].mean().reset_index()
    p["in_set"] = p.template.map(tpl)
    assert p.in_set.notna().all()
    return p


def fmt(x, pct=True):
    return f"{100 * x:.1f}" if pct else f"{x:.3f}"


def main():
    ov = pd.read_csv(R2 / "t_template_prompt_overlap.csv")
    tpl = dict(zip(ov.template, ov.in_qset_n300_s3))
    rng = np.random.default_rng(SEED)
    out, md = [], []
    md += ["# ผลแยกตาม template ที่อยู่ / ไม่อยู่ในชุดที่ใช้ปรับ prompt", "",
           "สร้างโดย `experiments/template_overlap_analysis.py` ไม่เรียก LLM · กลุ่มจาก `t_template_prompt_overlap.csv` คอลัมน์ "
           "`in_qset_n300_s3` (ชุดที่ใช้เขียนกฎ prompt 5 ต.ค.): **อยู่ 22 template · ไม่อยู่ 8 template**", "",
           "- ถูกสมบูรณ์ = FP 0 และ FN 0 ระดับข้อ · RA = ถูกสมบูรณ์ของข้อไม่มีคำตอบ (นิยามเดียวกับ report_numbers เฟส 4 / P45)",
           "- ค่าต่อข้อเฉลี่ย 3 รอบก่อน แล้วเฉลี่ยข้อ · Δ = กลุ่มอยู่ − กลุ่มไม่อยู่",
           f"- CI 95%: bootstrap {B:,} รอบ seed {SEED} สุ่มข้อแยกในแต่ละกลุ่ม (ถูกสมบูรณ์: แยกชั้นตอบได้/ไม่มีคำตอบ)",
           "- **ไม่ใช่ paired bootstrap:** สองกลุ่มเป็นคนละข้อ จึงจับคู่ระดับข้อไม่ได้ จึงใช้ bootstrap สองกลุ่มอิสระแทน "
           "(paired ใช้ได้เฉพาะการเทียบวิธีบนข้อเดียวกัน)",
           f"- เกณฑ์ \"ข้อน้อยเกินจะสรุป\": กลุ่มใดมีน้อยกว่า {MIN_N} ข้อ (หรือคู่) ในเมตริกนั้น ตั้งไว้ก่อนดูผล", ""]

    # ---------- pool231 ----------
    q = pool231_frame(tpl)
    g1 = q[q.strategy == "graph"]
    out_types = sorted(g1[~g1.in_set].type.unique())
    md += ["## 1. pool231 (เฟส 4, 231 ข้อ × 3 รอบ)", "",
           f"จำนวนข้อ: กลุ่มอยู่ {int(g1.in_set.sum())} ข้อ (ตอบได้ {int((g1.in_set & ~g1.reject).sum())} · ไม่มีคำตอบ {int((g1.in_set & g1.reject).sum())}) · "
           f"กลุ่มไม่อยู่ {int((~g1.in_set).sum())} ข้อ (ตอบได้ {int((~g1.in_set & ~g1.reject).sum())} · ไม่มีคำตอบ {int((~g1.in_set & g1.reject).sum())})", "",
           f"**ข้อควรระวัง: template ที่ไม่อยู่ทั้ง 8 ตัวเป็นประเภท {', '.join(out_types)} ทั้งหมด** ผลต่างของการเทียบรวมจึงปนผลของประเภทคำถาม "
           "จึงเทียบซ้ำเฉพาะ Multi-hop ในตาราง 1b", ""]

    def block(df, title, setname, scope):
        rows = []
        for s in STRATS:
            d = df[df.strategy == s]
            fc_ = compare(d, "fc", "in_set", rng, strata="reject")
            ra_ = compare(d[d.reject], "fc", "in_set", rng)
            for met, r in (("ถูกสมบูรณ์", fc_), ("RA", ra_)):
                if r is None:
                    continue
                few = min(r["n_in"], r["n_out"]) < MIN_N
                out.append({"question_set": setname, "scope": scope, "strategy": s, "metric": met, **{k: v for k, v in r.items() if not k.endswith("_ci")},
                            "in_ci_low": r["in_ci"][0], "in_ci_high": r["in_ci"][1], "out_ci_low": r["out_ci"][0], "out_ci_high": r["out_ci"][1],
                            "too_few": few})
            rows.append((s, fc_, ra_))
        md.extend([f"### {title}", "",
                   "| วิธี | ถูกสมบูรณ์ % อยู่ (n) | ไม่อยู่ (n) | Δ จุด % [95% CI] | RA อยู่ (n) | RA ไม่อยู่ (n) | ΔRA [95% CI] |",
                   "|---|---|---|---|---|---|---|"])
        for s, f_, r_ in rows:
            fl = lambda r: " ⚠ ข้อน้อย" if min(r["n_in"], r["n_out"]) < MIN_N else ""
            md.append(f"| {LABEL[s]} | {fmt(f_['in'])} ({f_['n_in']}) | {fmt(f_['out'])} ({f_['n_out']}) | "
                      f"{100 * f_['diff']:+.1f} [{100 * f_['diff_ci_low']:+.1f}, {100 * f_['diff_ci_high']:+.1f}]{fl(f_)} | "
                      f"{fmt(r_['in'], False)} ({r_['n_in']}) | {fmt(r_['out'], False)} ({r_['n_out']}) | "
                      f"{r_['diff']:+.3f} [{r_['diff_ci_low']:+.3f}, {r_['diff_ci_high']:+.3f}]{fl(r_)} |")
        md.append("")

    block(q, "1a. ทุกประเภท", "pool231", "all")
    block(q[q.type == "Multi-hop"], "1b. เฉพาะ Multi-hop (ตัดผลของประเภทออก)", "pool231", "multihop")
    mh = g1[g1.type == "Multi-hop"]
    md += [f"Multi-hop: template ที่อยู่ = {', '.join(sorted(mh[mh.in_set].template.unique()))} · "
           f"ที่ไม่อยู่ = {', '.join(sorted(mh[~mh.in_set].template.unique()))}", ""]

    # ---------- mixed ----------
    p = mixed_frame(tpl)
    g5 = p[p.strategy == "graph"]
    md += ["## 2. คำถามผสม (เฉพาะผล 63 คู่ × 3 รอบ)", "",
           f"จำนวนคู่: กลุ่มอยู่ {int(g5.in_set.sum())} คู่ · กลุ่มไม่อยู่ {int((~g5.in_set).sum())} คู่ "
           f"(template ที่ไม่อยู่: {', '.join(f'{k}×{v}' for k, v in g5[~g5.in_set].template.value_counts().sort_index().items())}) · "
           f"ประเภทของกลุ่มไม่อยู่: {', '.join(sorted(g5[~g5.in_set].type.unique()))}", "",
           "ไม่มีข้อปฏิเสธทั้งข้อในชุดนี้ จึงใช้ RA ของ item ที่แนบ (declined หรือ missing = ผ่าน, เหมือน report_numbers 5.2) แทน RA", "",
           "| วิธี | ถูกสมบูรณ์ clean % อยู่ / ไม่อยู่ | Δ [CI] | ถูกสมบูรณ์ attached % อยู่ / ไม่อยู่ | Δ [CI] | RA item ที่แนบ อยู่ / ไม่อยู่ | ΔRA [CI] |",
           "|---|---|---|---|---|---|---|"]
    for s in STRATS:
        d = p[p.strategy == s]
        cells = []
        for val in ("fc_clean", "fc_attached", "una_ra"):
            r = compare(d, val, "in_set", rng)
            out.append({"question_set": "mixed63", "scope": "all", "strategy": s, "metric": val,
                        **{k: v for k, v in r.items() if not k.endswith("_ci")}, "in_ci_low": r["in_ci"][0], "in_ci_high": r["in_ci"][1],
                        "out_ci_low": r["out_ci"][0], "out_ci_high": r["out_ci"][1], "too_few": min(r["n_in"], r["n_out"]) < MIN_N})
            pc = val != "una_ra"
            k = 100 if pc else 1
            cells.append(f"{fmt(r['in'], pc)} / {fmt(r['out'], pc)} | {k * r['diff']:+.{1 if pc else 3}f} "
                         f"[{k * r['diff_ci_low']:+.{1 if pc else 3}f}, {k * r['diff_ci_high']:+.{1 if pc else 3}f}] ⚠")
        md.append(f"| {LABEL[s]} | " + " | ".join(cells) + " |")
    md += ["", f"⚠ ทุกช่อง: กลุ่มไม่อยู่มี {int((~g5.in_set).sum())} คู่ (< {MIN_N}) และเป็น Multi-hop ทั้งหมด · Multi-hop ในกลุ่มอยู่มี "
           f"{int((g5.in_set & (g5.type == 'Multi-hop')).sum())} คู่ จึงเทียบเฉพาะ Multi-hop ไม่ได้", ""]

    t = pd.DataFrame(out)
    t.to_csv(R2 / "t_template_group.csv", index=False, encoding="utf-8-sig")

    # ---------- สรุปตามข้อมูล ----------
    a = t[(t.question_set == "pool231") & (t.scope == "all")]
    m = t[(t.question_set == "pool231") & (t.scope == "multihop")]
    sig = lambda x: x[(x.diff_ci_low > 0) | (x.diff_ci_high < 0)]
    md += ["## 3. อ่านผลอย่างไร (จากตารางข้างบนเท่านั้น)", ""]
    for lab, x in (("1a ทุกประเภท", a), ("1b เฉพาะ Multi-hop", m)):
        s_ = sig(x)
        md.append(f"- **{lab}:** วิธี × เมตริกที่ CI ของ Δ ไม่คร่อม 0: " +
                  (", ".join(f"{LABEL[r.strategy]} {r.metric} {('%+.1f จุด' % (100 * r['diff'])) if r.metric == 'ถูกสมบูรณ์' else ('%+.3f' % r['diff'])}"
                             + (" (ข้อน้อย)" if r.too_few else "") for _, r in s_.iterrows()) if len(s_) else "ไม่มี"))
    md += [f"- RA ใน 1a: กลุ่มไม่อยู่มีข้อไม่มีคำตอบ {int(a[a.metric == 'RA'].n_out.iloc[0])} ข้อ (ถึงเกณฑ์ {MIN_N} พอดี) และเป็น Multi-hop ทั้งหมด "
           "ซึ่ง RA ของ Multi-hop สูงในทุกวิธีอยู่แล้ว (meeting_details.md A3: 0.978–1.000) ΔRA ที่ติดลบใน 1a จึงแยกไม่ออกจากผลของประเภท "
           "**ไม่ควรสรุปว่าเป็นผลของ template ที่ใช้ปรับ prompt**",
           f"- RA ใน 1b: กลุ่มอยู่มีข้อไม่มีคำตอบ {int(m[m.metric == 'RA'].n_in.iloc[0])} ข้อ — **ข้อน้อยเกินจะสรุป**",
           "- ถูกสมบูรณ์ใน 1b (10 vs 23 ข้อ): มีแค่ Vector ที่ CI ไม่คร่อม 0 และเป็นทิศที่กลุ่มไม่อยู่ได้ดีกว่า (−32.6 จุด) "
           "วิธีอื่นคร่อม 0 · กลุ่มอยู่มี 3 template จึงขึ้นกับ template ไม่กี่ตัว",
           "- คำถามผสม: กลุ่มไม่อยู่มี 8 คู่ — **ข้อน้อยเกินจะสรุป** ใช้เป็นข้อมูลประกอบเท่านั้น",
           "- การเทียบนี้ตอบได้แค่ว่า \"ผลของ template ที่ไม่ได้ใช้ปรับ prompt ต่างจากที่ใช้หรือไม่\" ไม่ได้แยกผลของการปรับ prompt ออกจากความยากของ template "
           "เพราะกลุ่มไม่ได้สุ่ม (template ที่ไม่อยู่ใน qset_n300_s3 เป็น Multi-hop ทั้งหมด)", ""]

    # ---------- ตรวจ prompt_match ----------
    lines = PROMPT.read_text(encoding="utf-8").splitlines()
    md += ["## 4. ตรวจคอลัมน์ prompt_match เทียบบรรทัดใน prompt", "",
           f"อ่านบรรทัดที่ `prompt_reference` อ้างจาก `{PROMPT.relative_to(SRC).as_posix()}` ปัจจุบัน (ไม่มีการแก้ใน working tree; "
           "`git diff 15b1505 HEAD` ของ model_multi/GraphAgent, HybridAgent, VectorAgent, routing ว่าง = ไฟล์เดียวกับ 5 พ.ย. "
           "ก่อนรันเฟส 4 (15 พ.ย.) และเฟส 5 (16 พ.ย.)) · prompt_match: same_shape = มีตัวอย่าง few-shot รูปเดียวกัน, related = ตัวอย่างใช้ขั้นตอนคล้ายกัน, "
           "rule_only = มีแค่กฎข้อความ · การจัดกลุ่มเดิมตัดสินด้วยการอ่าน ไม่ใช่การจับคู่อัตโนมัติ", "",
           "| template | ใน n300 | prompt_match | บรรทัดที่อ้าง | ส่วนของ prompt | ข้อความในบรรทัดนั้น (ตัด) | ผลตรวจ |", "|---|---|---|---|---|---|---|"]
    NOTES = {  # ผลตรวจที่ต้องอ่านเนื้อความ (ตรวจด้วยการอ่านไฟล์ 19 พ.ย.)
        "m_lift_top_floor_ac": "อ้างไม่ตรง: L326-328 คือกฎคืนรหัสระบุตัว (lift_id) ไม่ใช่เรื่องชั้นที่ลิฟต์ให้บริการ · กฎช่วงชั้นของลิฟต์อยู่ใน answer prompt L527-528 (\"Elevator floor ranges\") · prompt_match rule_only ยังถูก",
        "e_lift_serves": "L326-328 ตรง (lift_id) · ควรอ้าง L527-528 (ช่วงชั้นของลิฟต์ใน answer prompt) เพิ่ม",
        "a_count_brand": "L151 ตรง (นับ indoor AC ต่อชั้น) · L287 เป็นตัวอย่าง existence ของยี่ห้อบนชั้น ไม่ใช่การนับตามยี่ห้อ → related ถูก",
        "m_floors_cam_and_link": "L225 ตรง (ชั้นที่มีทั้ง X และ Y) แต่ไม่มีส่วน linked unit ในตัวอย่างนี้ → related ถูก",
    }
    chk = []
    for _, r in ov.iterrows():
        nums = []
        for a_, b_ in re.findall(r"L(\d+)(?:-(\d+))?", r.prompt_reference):
            nums += list(range(int(a_), int(b_ or a_) + 1))
        seg = sorted({next((lab for lo, hi, lab in SEGMENTS if lo <= n <= hi), "นอก prompt") for n in nums})
        txt = " / ".join(f"L{n}: {lines[n - 1].strip()[:70]}" for n in nums[:2]) + (" …" if len(nums) > 2 else "")
        note = NOTES.get(r.template, "ตรงกับที่อ้าง")
        chk.append({"template": r.template, "in_qset_n300_s3": r.in_qset_n300_s3, "prompt_match": r.prompt_match,
                    "lines": ",".join(map(str, nums)), "segment": "; ".join(seg), "line_text": txt, "check": note})
        md.append(f"| {r.template} | {'✓' if r.in_qset_n300_s3 else '✗'} | {r.prompt_match} | {','.join(map(str, nums))} | {'; '.join(seg)} | "
                  f"{txt.replace('|', '¦')} | {note} |")
    pd.DataFrame(chk).to_csv(R2 / "t_template_prompt_check.csv", index=False, encoding="utf-8-sig")
    cnt = ov.groupby(["in_qset_n300_s3", "prompt_match"]).size().unstack(fill_value=0)
    md += ["", "**prompt_match แยกตามกลุ่ม**", "", "| กลุ่ม | " + " | ".join(cnt.columns) + " |", "|---" * (len(cnt.columns) + 1) + "|"]
    for k, row in cnt.iterrows():
        md.append(f"| {'อยู่ใน n300' if k else 'ไม่อยู่'} | " + " | ".join(str(v) for v in row) + " |")
    md += ["", "- template ที่ไม่อยู่ใน n300 ก็ยังมีตัวอย่างหรือกฎใน prompt ครอบอยู่ทุกตัว (prompt_match ไม่มีค่า \"none\") "
           "การแบ่งสองกลุ่มนี้จึงไม่ใช่ \"prompt เคยเห็น / ไม่เคยเห็น\" แบบสะอาด", ""]

    (R2 / "template_overlap.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
