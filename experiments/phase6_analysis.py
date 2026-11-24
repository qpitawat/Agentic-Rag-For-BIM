"""
เฟส 6 ขั้น 3: วิเคราะห์หลายอาคาร (synthetic buildings) — ไม่เรียก LLM

  python experiments/phase6_analysis.py             ชุดจริง: pool231 × {01} (เฟส 4, 3 รอบ) / {01,02} / {01,02,03} (1 รอบ) + cross60 3 รอบ
  python experiments/phase6_analysis.py --smoke     ทดสอบด้วย smoke (latency42 × {01,02,03}) เขียนลง scratch ไม่แตะ report_numbers

ที่มา: {01} = Results/multi/r2_p4_pool231_<วิธี>_run{1,2,3}_20261115 (ยืนยันเท่ากันกับโครงสร้างใหม่ใน p6/s01_equivalence.json)
       {01,02} / {01,02,03} = r2_p6_pool231_s0102_* / r2_p6_pool231_s010203_* · cross60 = r2_p6_cross60_own_*_run{1,2,3}
ผล: t_p6_pool231.csv, t_p6_answer_class.csv, t_p6_cost.csv, t_p6_cypher_literal.csv, t_p6_cross60.csv, p6/answer_class_rows.csv,
    report_numbers.md หัวข้อ "เฟส 6" (<!-- p6:start/end -->)

ตัวเลขหลัก = grader dffd5b57cfcd เทียบเฉลยของตึก 01 (ไม่แก้ grader ไม่แก้ชุดคำถาม — เจ้าของงานเลือกทาง 1, 24 พ.ย.)
ตัวเลขเสริม = จัดแบบคำตอบ 4 แบบ + ตรวจค่าของตึก 01 ในคำตอบแบบแยกรายตึกด้วยกฎ deterministic (วัดความตรงของกฎกับ grader บน {01} ก่อน)
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "experiments"))
from ratio_sweep_analysis import B, SEED, boot_idx, boot_stats, ci, metrics, add_crag  # noqa: E402

R2 = SRC / "Results/report2"
MULTI = SRC / "Results/multi"
STRATS = ["vector", "graph", "hybrid", "route_fallback", "route_llm", "route_keyword"]
LABEL = {"vector": "Vector", "graph": "Graph", "hybrid": "Hybrid", "route_fallback": "Fallback",
         "route_llm": "LLM-routed", "route_keyword": "Keyword-routed"}
WS = ["chamchuri_01", "chamchuri_02", "chamchuri_03"]
NAMES = {"chamchuri_01": ["อาคารเฉลิมราชกุมารี 60 พรรษา", "chamchuri_01"],
         "chamchuri_02": ["Synthetic Chamchuri 02", "chamchuri_02"],
         "chamchuri_03": ["Synthetic Chamchuri 03", "chamchuri_03"]}
CFG_LABEL = {"s01": "{01}", "s0102": "{01,02}", "s010203": "{01,02,03}"}
TAG = "**synthetic buildings**"
CLASSES = ["per_building", "aggregate", "only_01", "clarify_or_refuse"]
CLASS_TH = {"per_building": "ตอบแยกรายตึก", "aggregate": "รวมทุกตึกเป็นค่าเดียว", "only_01": "ตอบเฉพาะตึก 01",
            "clarify_or_refuse": "ถามกลับหรือปฏิเสธ"}

CLARIFY_RE = re.compile(r"which building|specify (?:the |a |which )?building|please (?:specify|clarify)|could you (?:clarify|specify)|"
                        r"which of the buildings", re.I)
REFUSE_RE = re.compile(r"^\s*(?:I don't know|I do not know|Error)", re.I)
AGG_RE = re.compile(r"(?:across|in|for) (?:all|any|each|both|the three|these|the) (?:of the )?(?:three )?buildings|all (?:three )?buildings|"
                    r"in any building|combined|in total across|campus[- ]wide", re.I)
DECLINE_RE = re.compile(r"does not exist|doesn't exist|do not exist|don't exist|\bnot (?:available|recorded|found|specified|provided|listed|in the data)|"
                        r"i don't know|i do not know|no data|unknown|no information|cannot be determined|is not known", re.I)
YES_RE = re.compile(r"\byes\b|there (?:is|are) (?!no\b)|\bserves\b|\bdoes serve\b", re.I)
NO_RE = re.compile(r"\bno\b|there (?:is|are) no\b|\bnot\b|does not|doesn't|\bnone\b", re.I)


# ---------------------------------------------------------------- จัดแบบคำตอบ (deterministic)
def mentions(ans, ws):
    return [m.start() for n in NAMES[ws] for m in re.finditer(re.escape(n), ans)]


def classify(ans: str, verdicts: dict) -> str:
    """ลำดับกฎ: ถามกลับ → ปฏิเสธทั้งข้อ → เอ่ยชื่อตึก 02/03 (แยกรายตึก) → วลีรวมทุกตึก → ตอบเฉพาะตึก 01"""
    ans = str(ans or "")
    others = mentions(ans, "chamchuri_02") + mentions(ans, "chamchuri_03")
    if CLARIFY_RE.search(ans):
        return "clarify_or_refuse"  # ถามกลับ (นับแยกใน is_clarify)
    if REFUSE_RE.search(ans) or (verdicts and all(v in ("declined", "missing") for v in verdicts.values()) and not others):
        return "clarify_or_refuse"
    if others:
        return "per_building"
    if AGG_RE.search(ans):
        return "aggregate"
    return "only_01"


def segment_01(ans: str):
    """ข้อความส่วนของตึก 01 · แบ่งคำตอบเป็นชิ้น (บรรทัด/ประโยค) แต่ละชิ้นเป็นของตึกที่ชิ้นนั้นเอ่ยชื่อ
    ชิ้นที่ไม่เอ่ยชื่อตึก = ต่อจากชิ้นก่อนหน้า (เช่น รายการ bullet ใต้หัวข้อตึก) · ชิ้นที่เอ่ยหลายตึก นับเป็นของทุกตึกที่เอ่ย
    None = คำตอบไม่ได้เอ่ยตึก 01 เลย"""
    if not mentions(ans, "chamchuri_01"):
        return None
    pieces = [x for x in re.split(r"\n+|(?<=[.!?])\s+(?=[A-Z*\-•(])", ans) if x.strip()]
    owner, keep = None, []
    for x in pieces:
        hit = {w for w in WS if mentions(x, w)}
        if hit:
            owner = hit
        if owner and "chamchuri_01" in owner:
            keep.append(x)
    return "\n".join(keep)


def _norm(s):
    return re.sub(r"\s+", " ", str(s).lower().replace(",", "")).strip()


def item_ok(seg: str, item: dict) -> bool:
    if item.get("kind") != "answerable":
        return bool(DECLINE_RE.search(seg))
    vals = [item.get("value")] + list(item.get("aliases") or [])
    s = _norm(seg)
    for v in vals:
        if v is None:
            continue
        v = _norm(v)
        if v == "yes":
            if YES_RE.search(seg) and not re.search(r"there (?:is|are) no\b|\bno\b", seg, re.I):
                return True
        elif v == "no":
            if NO_RE.search(seg):
                return True
        elif re.fullmatch(r"-?\d+(?:\.\d+)?", v):
            if re.search(rf"(?<![\d.]){re.escape(v)}(?![\d])", s) or re.search(rf"(?<![\d.]){re.escape(v.lstrip('-'))}(?![\d])", s):
                return True
        elif v in s:
            return True
    return False


def check_01(ans: str, items: list, whole_if_no_name=False):
    """ค่าของตึก 01 ตรงเฉลยทุก item หรือไม่ → True/False/None (None = ไม่มีส่วนของตึก 01)
    whole_if_no_name: ใช้ทั้งคำตอบ (คำตอบของ {01} ซึ่งมีแต่ตึก 01) — ใช้วัดความตรงของกฎเทียบ grader"""
    ans = str(ans or "")
    seg = ans if whole_if_no_name else segment_01(ans)
    if seg is None:
        return None
    return all(item_ok(seg, i) for i in items)


# ---------------------------------------------------------------- โหลด
def traces(pattern):
    out = []
    for f in sorted(MULTI.glob(pattern)):
        run = int(re.search(r"_run(\d+)_", f.parent.name + "_").group(1))
        for line in f.read_text(encoding="utf-8").splitlines():
            t = json.loads(line)
            t["_run"] = run
            t["_dir"] = f.parent.name
            out.append(t)
    return out


def usd(t):
    from evaluator_multi import compute_cost_fields
    return compute_cost_fields(t["usage"])["Cost (USD)"]


def frame(ts, cfg, searched, domain):
    rows = []
    for t in ts:
        r = pq_rows_one(t)
        ret = t.get("retrieved") or []
        per = Counter(x.get("workspace") for x in ret)
        cy = t.get("cypher") or ""
        lit = sorted({w.strip().strip("'\"") for m in re.findall(r"UNWIND\s*\[([^\]]*)\]\s*AS\s+ws\b", cy, re.I) for w in m.split(",") if w.strip()}
                     | set(re.findall(r"workspace_id\s*(?:=|IN)\s*\[?\s*'([^']+)'", cy, re.I)))
        cls = classify(t["answer"], t.get("item_verdicts") or {})
        r.update(config=cfg, run=t["_run"], domain=domain.get(t["query_id"], t.get("domain")), usd=usd(t),
                 used_vector=bool(ret), **{f"chunks_{w[-2:]}": per.get(w, 0) for w in WS},
                 target_zero=bool(ret) and per.get("chamchuri_01", 0) == 0,
                 has_cypher=bool(cy.strip()), cypher_param="$workspace_ids" in cy if cy.strip() else None,
                 cypher_literal=",".join(lit),
                 literal_rel=("" if not cy.strip() or "$workspace_ids" in cy else
                              "ตรงกับที่ส่ง" if set(lit) == set(searched) else
                              "มีตึกที่ไม่ได้ส่ง" if set(lit) - set(searched) else "ขาดบางตึก" if lit else "ไม่พบรายชื่อ"),
                 answer_class=cls, is_clarify=bool(CLARIFY_RE.search(str(t["answer"] or ""))), answer=t["answer"],
                 mentions_02=bool(mentions(t["answer"], "chamchuri_02")), mentions_03=bool(mentions(t["answer"], "chamchuri_03")),
                 check01=check_01(t["answer"], t["items"]) if cls == "per_building" else None,
                 check01_whole=check_01(t["answer"], t["items"], whole_if_no_name=True))
        rows.append(r)
    return pd.DataFrame(rows)


def pq_rows_one(t):
    """แถวรายคำถามแบบเดียวกับ ratio_sweep_analysis.pq_rows (ใช้ฟังก์ชันเดิมผ่านไฟล์ชั่วคราวไม่ได้สะดวก จึงเรียงฟิลด์เท่าที่ metrics ใช้)"""
    fp = t["FP"]
    fc = int(t["FN"] == 0 and fp == 0)
    refused = fc if t["must_reject"] else int(t["TP"] == 0 and t["FP_wrong"] + t["FP_extra"] == 0)
    u = t.get("usage") or {}
    st = [u.get(k) or {} for k in ("cypher", "answer")]
    cached = sum(s.get("cached_tokens", 0) for s in st)
    prompt = sum(s.get("prompt_tokens", 0) for s in st)
    return {"strategy": t["strategy"], "query_id": t["query_id"], "type": t["type"], "must_reject": bool(t["must_reject"]),
            "TP": t["TP"], "TN": t["TN"], "FP_wrong": t["FP_wrong"], "FP_extra": t["FP_extra"], "FP_fabricated": t["FP_fabricated"],
            "FN": t["FN"], "fully_correct": fc, "refused_whole": refused,
            "tokens_uncached_in": max(prompt - cached, 0), "tokens_cached_in": cached,
            "tokens_out": sum(s.get("candidates_tokens", 0) + s.get("thoughts_tokens", 0) for s in st),
            "tokens_embedding": (u.get("embedding") or {}).get("prompt_tokens", 0), "tokens_total": t.get("total_tokens", 0),
            "latency_s": t.get("latency_s") or 0, "agent_error": int(str(t.get("answer", "")).startswith("Error"))}


# ---------------------------------------------------------------- สถิติ
NUM = ["TP", "TN", "FP_wrong", "FP_extra", "FP_fabricated", "FN", "fully_correct", "refused_whole", "crag",
       "tokens_total", "latency_s", "agent_error"]


def per_q(df):
    return df.groupby(["query_id", "must_reject"], as_index=False)[NUM].mean().sort_values("query_id").reset_index(drop=True)


def main_table(D, rng, cfgs):
    """pool231: ต่อวิธี × config: ถูกสมบูรณ์ / RA / F1 + CI · Δ เทียบ {01} แบบ paired ระดับคำถาม"""
    rows = []
    for s in STRATS:
        base = per_q(D[(D.config == "s01") & (D.strategy == s)])
        idx = boot_idx(base.must_reject.to_numpy(), rng)
        bb = boot_stats(base, idx)
        for cfg in cfgs:
            g = D[(D.config == cfg) & (D.strategy == s)]
            if g.empty:
                continue
            m = per_q(g)
            assert list(m.query_id) == list(base.query_id), "ชุดคำถามไม่ตรงกับ {01}"
            mt = metrics(m.assign(query_id=m.query_id))
            bs = boot_stats(m, idx)
            runs = sorted(g.run.unique())
            sd = (pd.Series([100 * g[g.run == r].fully_correct.mean() for r in runs]).std(ddof=1) if len(runs) > 1 else np.nan)
            row = {"strategy": s, "config": cfg, "runs": len(runs), "n": len(m), "fully_correct_pct": mt["fully_correct_pct"],
                   "fc_sd_runs": sd, "ra": mt["ra"], "f1_answerable": mt["f1_answerable"], "agent_errors": int(g.agent_error.sum()),
                   "label": "synthetic buildings"}
            mb = metrics(base)
            point = {"fc": "fully_correct_pct", "ra": "ra", "f1": "f1_answerable"}
            for k, key in point.items():
                row[f"{k}_ci_low"], row[f"{k}_ci_high"] = ci(bs[k])
                if cfg != "s01":  # paired: ดัชนี bootstrap ชุดเดียวกับ {01}
                    row[f"d_{k}"] = mt[key] - mb[key]
                    row[f"d_{k}_ci_low"], row[f"d_{k}_ci_high"] = ci(bs[k] - bb[k])
            rows.append(row)
    return pd.DataFrame(rows)


def domain_table(D, cfgs):
    rows = []
    for s in STRATS:
        for cfg in cfgs:
            for dom in ("AC", "non-AC"):
                g = D[(D.config == cfg) & (D.strategy == s) & ((D.domain == "AC") == (dom == "AC"))]
                if g.empty:
                    continue
                m = per_q(g)
                mt = metrics(m)
                rows.append({"strategy": s, "config": cfg, "domain": dom, "n": len(m), "fully_correct_pct": mt["fully_correct_pct"],
                             "ra": mt["ra"], "f1_answerable": mt["f1_answerable"]})
    return pd.DataFrame(rows)


def class_table(D, cfgs):
    rows = []
    for s in STRATS:
        for cfg in cfgs:
            g = D[(D.config == cfg) & (D.strategy == s)]
            if g.empty:
                continue
            c = g.answer_class.value_counts()
            pb = g[g.answer_class == "per_building"]
            rows.append({"strategy": s, "config": cfg, "rows": len(g), **{k: int(c.get(k, 0)) for k in CLASSES},
                         "clarify": int(g.is_clarify.sum()),
                         "refuse_on_unanswerable": int(((g.answer_class == "clarify_or_refuse") & ~g.is_clarify & g.must_reject).sum()),
                         "per_building_has_01": int(pb.check01.notna().sum()), "per_building_01_correct": int((pb.check01 == True).sum()),  # noqa: E712
                         "per_building_graded_wrong": int((pb.fully_correct == 0).sum()),
                         "per_building_graded_wrong_but_01_correct": int(((pb.fully_correct == 0) & (pb.check01 == True)).sum()),  # noqa: E712
                         "fully_correct_grader": int(g.fully_correct.sum()),
                         "fully_correct_plus_01_correct": int(((g.fully_correct == 1) | (g.check01 == True)).sum())})  # noqa: E712
    return pd.DataFrame(rows)


def cost_table(D, cfgs):
    rows = []
    for s in STRATS:
        for cfg in cfgs:
            g = D[(D.config == cfg) & (D.strategy == s)]
            if g.empty:
                continue
            row = {"strategy": s, "config": cfg, "rows": len(g), "tokens_total": g.tokens_total.mean(),
                   "tokens_uncached_in": g.tokens_uncached_in.mean(), "tokens_cached_in": g.tokens_cached_in.mean(),
                   "tokens_out": g.tokens_out.mean(), "latency_mean_s": g.latency_s.mean(), "latency_p90_s": g.latency_s.quantile(0.9),
                   "usd_per_q": g.usd.mean(), "label": "synthetic buildings"}
            v = g[g.used_vector]
            for dom in ("AC", "non-AC"):
                vv = v[(v.domain == "AC") == (dom == "AC")]
                tag = "ac" if dom == "AC" else "nonac"
                for w in ("01", "02", "03"):
                    row[f"chunks_{w}_{tag}"] = vv[f"chunks_{w}"].mean() if len(vv) else np.nan
                row[f"target01_zero_{tag}"] = int(vv.target_zero.sum()) if len(vv) else 0
                row[f"vector_rows_{tag}"] = len(vv)
            rows.append(row)
    return pd.DataFrame(rows)


def cypher_table(D, cfgs):
    rows = []
    for s in STRATS:
        for cfg in cfgs:
            g = D[(D.config == cfg) & (D.strategy == s) & D.has_cypher]
            if g.empty:
                continue
            lit = g[g.cypher_param == False]  # noqa: E712
            rel = lit.literal_rel.value_counts()
            rows.append({"strategy": s, "config": cfg, "cypher_rows": len(g), "literal_rows": len(lit),
                         **{k: int(rel.get(k, 0)) for k in ("ตรงกับที่ส่ง", "ขาดบางตึก", "มีตึกที่ไม่ได้ส่ง", "ไม่พบรายชื่อ")},
                         "literal_sets": "; ".join(f"{k}×{v}" for k, v in lit.cypher_literal.value_counts().items())})
    return pd.DataFrame(rows)


def cross_table(C, rng):
    rows = []
    for s in STRATS:
        g = C[C.strategy == s]
        if g.empty:
            continue
        m = per_q(g)
        mt = metrics(m)
        bs = boot_stats(m, boot_idx(m.must_reject.to_numpy(), rng))
        per_run = [metrics(per_q(g[g.run == r])) for r in sorted(g.run.unique())]
        rows.append({"strategy": s, "runs": g.run.nunique(), "n": len(m), "fully_correct_pct": mt["fully_correct_pct"],
                     "fc_sd_runs": np.std([x["fully_correct_pct"] for x in per_run], ddof=1) if len(per_run) > 1 else np.nan,
                     "fc_ci_low": ci(bs["fc"])[0], "fc_ci_high": ci(bs["fc"])[1],
                     "ra": mt["ra"], "ra_sd_runs": np.std([x["ra"] for x in per_run], ddof=1) if len(per_run) > 1 else np.nan,
                     "ra_ci_low": ci(bs["ra"])[0], "ra_ci_high": ci(bs["ra"])[1],
                     "f1_answerable": mt["f1_answerable"], "f1_sd_runs": np.std([x["f1_answerable"] for x in per_run], ddof=1) if len(per_run) > 1 else np.nan,
                     "f1_ci_low": ci(bs["f1"])[0], "f1_ci_high": ci(bs["f1"])[1], "agent_errors": int(g.agent_error.sum()),
                     "usd_per_q": g.usd.mean(), "latency_mean_s": g.latency_s.mean(), "latency_p90_s": g.latency_s.quantile(0.9),
                     "label": "synthetic buildings"})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- report
def f(x, d=1, pct=False):
    return "–" if x is None or (isinstance(x, float) and np.isnan(x)) else (f"{x:.{d}f}")


def fragment(T, DT, K, CO, CY, X, rule_agree, meta):
    L = ["<!-- p6:start -->", "## เฟส 6: หลายอาคาร (synthetic buildings) (`experiments/phase6_analysis.py`, `t_p6_*.csv`)", "",
         f"{TAG} — ทุกตารางในหัวข้อนี้ใช้อาคารจำลอง `chamchuri_02`/`chamchuri_03` ที่สร้างจาก 01 (`Data/SyntheticCampus/README.md`) อาคารจริงจาก civil ยังไม่ได้ ingest", "",
         "- โครงสร้าง: Graph DB เดียว (NODE KEY `(:Asset)(global_id, workspace_id)`) + vector store รวม `Data/Campus/vector_store` (127,300 vector, ทุก chunk มี `workspace_id`) · "
         "การค้น vector กรองอาคารใน FAISS ก่อนค้นแล้วค้นครั้งเดียว k = 50 รวมทุกอาคารที่ส่ง (เดิม k ต่ออาคาร)",
         "- {01} = ผลเฟส 4 (`r2_p4_pool231_*_run{1,2,3}_20261115`) — ยืนยันว่า input ต่อคำถามเท่ากับโครงสร้างใหม่ทุกตัวอักษร (`p6/s01_equivalence.json`) จึงไม่รันใหม่",
         f"- {{01,02}} / {{01,02,03}} = คำถาม pool231 (คำถามของตึก 01 ไม่ระบุชื่อตึก) ส่งให้ค้นหลายตึกด้วย `--search-workspaces` **1 รอบ** · grader dffd5b57cfcd เทียบเฉลยของตึก 01 (ไม่แก้ grader ไม่แก้ชุดคำถาม) · {meta}",
         "- **ข้อควรรู้ของอาคารจำลอง:** 02 ซ้ำกับ 01 ทุก chunk ยกเว้น AC (ข้อความต่าง 534 chunk = AC ทั้งหมด) จึงติด top-k มาเป็นคู่ระยะเท่ากัน · "
         "03 ได้ chunk น้อยเพราะชั้น 13–20 ถูกตัดออก (element ถูกตัด 17,379 ชิ้น, เหลือ 30,690 จาก 48,305) ไม่ใช่เพราะการสุ่มชั้นของ AC (`p6_smoke.md` §4) · "
         "อาคารจริงจะไม่มีลักษณะทั้งสองนี้", ""]
    L += [f"### 6.1 pool231: ตึก 01 เมื่อส่งหลายตึก ({TAG}) — ที่มา `t_p6_pool231.csv`", "",
          "| วิธี | config | รอบ | ถูกสมบูรณ์ % [CI] | Δ จาก {01} (จุด %) [CI] | RA [CI] | ΔRA [CI] | F1 ans [CI] | ΔF1 [CI] | agent error |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in T.iterrows():
        d = lambda k, mul=1, dd=1: "–" if r["config"] == "s01" else f"{mul * r[f'd_{k}']:+.{dd}f} [{mul * r[f'd_{k}_ci_low']:+.{dd}f}, {mul * r[f'd_{k}_ci_high']:+.{dd}f}]"
        sd = f" ± {r.fc_sd_runs:.1f}" if r.runs > 1 else ""
        L.append(f"| {LABEL[r.strategy]} | {CFG_LABEL[r.config]} | {r.runs} | {r.fully_correct_pct:.1f}{sd} [{r.fc_ci_low:.1f}–{r.fc_ci_high:.1f}] | {d('fc')} | "
                 f"{r.ra:.3f} [{r.ra_ci_low:.3f}–{r.ra_ci_high:.3f}] | {d('ra', 1, 3)} | {r.f1_answerable:.3f} [{r.f1_ci_low:.3f}–{r.f1_ci_high:.3f}] | {d('f1', 1, 3)} | {r.agent_errors} |")
    L += ["", f"CI = bootstrap ระดับคำถาม แบ่งชั้นตอบได้/ไม่มีคำตอบ {B:,} รอบ seed {SEED} · Δ = paired (ดัชนีคำถามเดียวกัน) เทียบค่าเฉลี่ย 3 รอบของ {{01}} · "
          "{01,02} / {01,02,03} มีรอบเดียว ไม่มี SD ระหว่างรอบ · **ตัวเลขที่ลดลงส่วนใหญ่มาจากคำถามไม่ระบุตึก (agent ตอบหลายตึก) ไม่ใช่ retrieval** ดู 6.2", ""]
    L += [f"**แยก AC / ไม่ใช่ AC (เชิงพรรณนา)** — ที่มา `t_p6_pool231.csv` (แถว domain)", "",
          "| วิธี | config | AC ถูกสมบูรณ์ % (n) | ไม่ใช่ AC ถูกสมบูรณ์ % (n) |", "|---|---|---|---|"]
    for s in STRATS:
        for cfg in ("s01", "s0102", "s010203"):
            a = DT[(DT.strategy == s) & (DT.config == cfg) & (DT.domain == "AC")]
            b = DT[(DT.strategy == s) & (DT.config == cfg) & (DT.domain == "non-AC")]
            if len(a):
                L.append(f"| {LABEL[s]} | {CFG_LABEL[cfg]} | {a.fully_correct_pct.iloc[0]:.1f} ({a.n.iloc[0]}) | {b.fully_correct_pct.iloc[0]:.1f} ({b.n.iloc[0]}) |")
    L += ["", f"### 6.2 แบบของคำตอบ ({TAG}) — ที่มา `t_p6_answer_class.csv`, แถวรายข้อ `p6/answer_class_rows.csv`", "",
          "จัดด้วยกฎ deterministic ตามลำดับ: ถามกลับ (เช่น \"which building\") หรือปฏิเสธทั้งข้อ → เอ่ยชื่อตึก 02/03 = แยกรายตึก → มีวลีรวม (\"all buildings\", \"any of the buildings\", \"combined\") = รวมทุกตึก → ที่เหลือ = ตอบเฉพาะตึก 01", "",
          "| วิธี | config | แถว | แยกรายตึก | รวมทุกตึก | เฉพาะตึก 01 | ถามกลับ/ปฏิเสธ (ถามกลับ · ปฏิเสธข้อไม่มีคำตอบ) | แยกรายตึก: มีส่วนของ 01 | ค่าของ 01 ตรงเฉลย | grader ผิดแต่ค่าของ 01 ตรง |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in K.iterrows():
        L.append(f"| {LABEL[r.strategy]} | {CFG_LABEL[r.config]} | {r['rows']} | {r['per_building']} | {r['aggregate']} | {r['only_01']} | "
                 f"{r['clarify_or_refuse']} ({r['clarify']} · {r['refuse_on_unanswerable']}) | "
                 f"{r['per_building_has_01']} | {r['per_building_01_correct']} | {r['per_building_graded_wrong_but_01_correct']} |")
    n_cl = int(K["clarify"].sum())
    L += ["", (f"**ถามกลับ = {n_cl} ทุกวิธีทุก config** — ไม่มีวิธีใดถามกลับว่าหมายถึงตึกไหน ทั้งที่คำถามไม่ระบุตึก (นับจากวลี \"which building\", "
               "\"specify the building\", \"please specify/clarify\", \"could you clarify/specify\", \"which of the buildings\" และตรวจซ้ำด้วยคำตอบที่มีเครื่องหมาย ? · คอลัมน์ `clarify` ใน `t_p6_answer_class.csv`) · ถามกลับ/ปฏิเสธที่เหลือคือการปฏิเสธ ส่วนใหญ่เป็นข้อไม่มีคำตอบ")
          if n_cl == 0 else f"**ถามกลับรวม {n_cl} แถว** (คอลัมน์ `clarify`)"]
    L += ["", f"**ตัวเลขเสริม (ไม่แทนตัวเลขหลัก):** ถูกสมบูรณ์ตาม grader + แถวที่ grader ให้ผิดแต่ค่าของตึก 01 ในคำตอบแบบแยกรายตึกตรงเฉลย", "",
          "| วิธี | config | ถูกสมบูรณ์ (grader) | + ค่าของ 01 ตรง |", "|---|---|---|---|"]
    for _, r in K.iterrows():
        if r.config != "s01":
            L.append(f"| {LABEL[r.strategy]} | {CFG_LABEL[r.config]} | {100 * r.fully_correct_grader / r.rows:.1f}% | {100 * r.fully_correct_plus_01_correct / r.rows:.1f}% |")
    L += ["", f"**ความตรงของกฎตรวจค่าของ 01:** ใช้กฎเดียวกันกับคำตอบ {{01}} ของเฟส 4 (ทั้งคำตอบเป็นส่วนของตึก 01) เทียบกับ grader: {rule_agree} · "
          "กฎเป็นการหาค่าที่ตรงตัว (ตัวเลข, รหัส, Yes/No, วลีปฏิเสธ) จึงพลาดได้เมื่อคำตอบเขียนค่าต่างรูป ใช้เป็นตัวเลขเสริมเท่านั้น", ""]
    L += [f"### 6.3 ต้นทุน เวลา และ chunk ต่อตึก ({TAG}) — ที่มา `t_p6_cost.csv`", "",
          "| วิธี | config | token/ข้อ | latency เฉลี่ย / p90 (s) | USD/ข้อ | chunk 01/02/03 (AC) | chunk 01/02/03 (ไม่ใช่ AC) | ตึก 01 ได้ 0 chunk (AC / ไม่ใช่ AC) |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in CO.iterrows():
        ch = lambda tag: "–" if np.isnan(r[f"chunks_01_{tag}"]) else f"{r[f'chunks_01_{tag}']:.1f} / {r[f'chunks_02_{tag}']:.1f} / {r[f'chunks_03_{tag}']:.1f}"
        L.append(f"| {LABEL[r.strategy]} | {CFG_LABEL[r.config]} | {r.tokens_total:,.0f} | {r.latency_mean_s:.1f} / {r.latency_p90_s:.1f} | {r.usd_per_q:.5f} | "
                 f"{ch('ac')} | {ch('nonac')} | {r.target01_zero_ac} / {r.target01_zero_nonac} |")
    L += ["", "token รวม cypher + answer (ไม่รวม embedding) · USD คิดด้วย `evaluator_multi.compute_cost_fields` (ราคาเดียวกับ t_cost) · chunk = ค่าเฉลี่ยต่อข้อของแถวที่ใช้ vector "
          "(Vector, Hybrid, และ routing ที่ไปทาง vector/hybrid) · {01} ไม่มี 02/03 จึงเป็น 0", ""]
    L += [f"### 6.4 Cypher ที่ฝังรายชื่อตึกแทน `$workspace_ids` ({TAG}) — ที่มา `t_p6_cypher_literal.csv`", "",
          "| วิธี | config | แถวที่มี Cypher | ฝังรายชื่อ | ตรงกับที่ส่ง | ขาดบางตึก | มีตึกที่ไม่ได้ส่ง | รายชื่อที่ฝัง |", "|---|---|---|---|---|---|---|---|"]
    for _, r in CY.iterrows():
        L.append(f"| {LABEL[r.strategy]} | {CFG_LABEL[r.config]} | {r.cypher_rows} | {r.literal_rows} | {r['ตรงกับที่ส่ง']} | {r['ขาดบางตึก']} | {r['มีตึกที่ไม่ได้ส่ง']} | {r.literal_sets or '–'} |")
    L += ["", "\"ขาดบางตึก\" = ค้นแค่บางตึกที่ส่งไปโดยไม่มีอะไรเตือน (Cypher ยังกรอง `workspace_id = ws` ทุกแถว)", ""]
    if X is not None and len(X):
        L += [f"### 6.5 cross60: คำถามข้ามตึก ({TAG}, 3 รอบ) — ที่มา `t_p6_cross60.csv`", "",
              "| วิธี | ถูกสมบูรณ์ % ± SD [CI] | RA ± SD [CI] | F1 ans ± SD [CI] | USD/ข้อ | latency เฉลี่ย / p90 (s) | agent error |", "|---|---|---|---|---|---|---|"]
        for _, r in X.iterrows():
            L.append(f"| {LABEL[r.strategy]} | {r.fully_correct_pct:.1f} ± {f(r.fc_sd_runs)} [{r.fc_ci_low:.1f}–{r.fc_ci_high:.1f}] | "
                     f"{r.ra:.3f} ± {f(r.ra_sd_runs, 3)} [{r.ra_ci_low:.3f}–{r.ra_ci_high:.3f}] | {r.f1_answerable:.3f} ± {f(r.f1_sd_runs, 3)} [{r.f1_ci_low:.3f}–{r.f1_ci_high:.3f}] | "
                     f"{r.usd_per_q:.5f} | {r.latency_mean_s:.1f} / {r.latency_p90_s:.1f} | {r.agent_errors} |")
        L += ["", "qset_cross_n60_s21: 60 ข้อ AC ทั้งหมด workspace_ids = 01/02/03 · ค่าเฉลี่ยรายคำถามข้าม 3 รอบ · CI แบบเดียวกับ 6.1", ""]
        L += cross_notes()
    L += run_notes()
    L.append("<!-- p6:end -->")
    return "\n".join(L)


def cross_notes():
    """verdict ราย item, ข้อไม่มีคำตอบ และเส้นทางของ routing ใน cross60 (รวม 3 รอบ) — นับจาก trace"""
    L = ["**cross60 แยกตาม verdict ของ grader (รวม 3 รอบ, ราย item) และข้อไม่มีคำตอบ**", "",
         "| วิธี | correct | wrong | declined | fabricated | ข้อไม่มีคำตอบที่ถูกสมบูรณ์ (จาก 15 × 3) | เส้นทาง (routing) |", "|---|---|---|---|---|---|---|"]
    for s in STRATS:
        v, rej, routes = Counter(), [0, 0], Counter()
        for t in traces(f"r2_p6_cross60_own_{s}_run*_*/trace.jsonl"):
            for o in (t.get("item_verdicts") or {}).values():
                v[o if isinstance(o, str) else o.get("verdict")] += 1
            if t.get("must_reject"):
                rej[0] += t["FP"] == 0 and t["FN"] == 0
                rej[1] += 1
            if isinstance(t.get("route"), dict):
                routes[t["route"].get("chosen")] += 1
        rt = " · ".join(f"{k} {n}" for k, n in routes.most_common()) or "–"
        L.append(f"| {LABEL[s]} | {v['correct']} | {v['wrong']} | {v['declined']} | {v['fabricated']} | {rej[0]}/{rej[1]} | {rt} |")
    L += ["", "อ่านตาราง: Vector ผิดส่วนใหญ่เป็น wrong (ค่าผิด; ยังไม่ได้ตรวจรายข้อว่าเกิดจาก chunk ไม่ครบหรือการนับ) ·Hybrid และ LLM-routed ตอบข้อที่ตอบได้เกือบครบ (F1 ans ≈ 0.99) "
          "แต่แต่งค่าในข้อไม่มีคำตอบ (fabricated) จึงได้ RA ต่ำ · Fallback ไปทาง vector เกือบทุกข้อ (escalate น้อย) ผลจึงใกล้ Vector · Graph ถูกครบทุกรอบ", ""]
    return L


def run_notes():
    """6.6 การรันและเหตุการณ์ — อ่านจาก launch JSON และไฟล์กัก cache (ไม่เรียก LLM)"""
    P6 = R2 / "p6"
    L = [f"### 6.6 การรัน ค่าใช้จ่าย และเหตุการณ์ระหว่างรัน ({TAG}) — ที่มา `p6/launch_*.json`", "",
         "| ชุด | config | รอบ | เริ่ม–จบ | แถว | agent error | exit | สถานะ |", "|---|---|---|---|---|---|---|---|"]
    last = None
    recs = [json.loads(f.read_text(encoding="utf-8")) for f in P6.glob("launch_*_run?.json") if "latency42" not in f.name]
    for r in sorted(recs, key=lambda r: r["started"]):
        L.append(f"| {r['set']} | {r['config']} | {r['run']} | {r['started'][5:16]}–{r.get('finished', '')[11:16]} | {r.get('rows')} | "
                 f"{r.get('agent_errors')} | {r.get('exit_codes')} | {r.get('status')} |")
        if r.get("batch_cost_so_far") and (last is None or r.get("finished", "") > last[0]):
            last = (r.get("finished", ""), r["batch_cost_so_far"], r.get("cost_note_crossed"))
    if last:
        a, g = last[1]["agent_usd"], last[1]["grader_usd_upper"]
        L += ["", f"**ค่าใช้จ่ายรวมชุดจริง (pool231 {{01,02}} + {{01,02,03}} + cross60 3 รอบ):** agent {a:.2f} USD (จาก usage จริง) + grader ≤ {g:.2f} USD "
              f"(ค่าบน: คำตอบไม่ซ้ำ × 0.0028 เพราะ grader ไม่บันทึก token) = **≤ {a + g:.2f} USD** · ไม่รวม smoke (~1.9–2.2 USD) และ cross60 รอบที่ล้ม (~18 agent call)"
              + (f" · **ยอดสะสมเกิน 60 USD** ตอน {last[2]['at']}" if last[2] else " · ไม่เกินเกณฑ์บันทึก 60 USD")]
    q = R2.parent / "llm_grade_cache.quarantine_20261124.json"
    nq = len(json.loads(q.read_text(encoding="utf-8"))["lines"]) if q.exists() else "?"
    L += ["", "**เหตุการณ์ที่ต้องรู้ (24 พ.ย. 2026):**", "",
          f"1. **grade cache เสีย:** ระหว่างรัน pool231 มี 6 process เขียนต่อท้าย `Results/llm_grade_cache.jsonl` พร้อมกัน lock ใน `eval_common.py` กันได้แค่ภายใน process "
          f"จึงมี {nq} บรรทัดที่หัว record หายไป (เหลือเศษท้าย 96 ตัวอักษร) — process ของ cross60 ทุกตัวอ่าน cache ตอนให้คะแนนข้อแรกแล้วล้มด้วย `JSONDecodeError` ทั้ง 3 รอบ "
          "· ไม่มี grade ไหนของ pool231 เปลี่ยน (grade อยู่ใน trace แล้ว และบรรทัดเสียอ่านไม่ได้อยู่แล้ว)",
          "   - แก้ (เจ้าของงานอนุมัติ): สำรอง `llm_grade_cache.backup_20261124.jsonl` · ย้ายบรรทัดเสียไป `llm_grade_cache.quarantine_20261124.json` · "
          "`_load_cache` ข้ามบรรทัดที่อ่านไม่ได้และพิมพ์จำนวน · ฝั่งเขียนเขียน 1 record ด้วย write ครั้งเดียวแล้ว fsync **และ** lock ข้าม process (`<cache>.lock`) "
          "เพราะทดสอบแล้วว่าบน Windows การเขียนครั้งเดียวแบบ O_APPEND อย่างเดียวยังทับกันได้ (6 process × 300 record: อ่านได้ 1,089–1,114 จาก 1,800 · ใส่ lock แล้ว 1,800/1,800) "
          "· ไม่แตะตรรกะการให้คะแนน — diff เต็ม `p6/eval_common_cache_fix.diff`",
          "2. **launcher รายงานผิด:** `experiments/p6_launch.py` ไม่ตรวจ exit code จึงบันทึกสถานะ cross60 ว่า `finished` ทั้งที่ทุก process จบด้วย exit 1 และรันรอบ 2–3 ต่อ "
          "· แก้แล้ว: process ใดจบด้วย exit ≠ 0 = หยุด (exit 7) · launch JSON และ trace ที่ล้มย้ายไป `p6/_failed_20261124/`, `Results/multi/_failed_20261124/`, `logs/_failed_20261124/` (ไม่ลบ)",
          "3. cross60 รันใหม่หลังแก้ ด่านหยุด = agent error > 2% หรือ exit ≠ 0 ไม่หยุดตามค่าใช้จ่าย (บันทึกเมื่อเกิน 60 USD)", ""]
    return L


def write_report(block):
    p = R2 / "report_numbers.md"
    s = p.read_text(encoding="utf-8")
    if "<!-- p6:start -->" in s:
        s = s[:s.index("<!-- p6:start -->")] + block + s[s.index("<!-- p6:end -->") + len("<!-- p6:end -->"):]
    elif "<!-- p7:start -->" in s:
        s = s.replace("<!-- p7:start -->", block + "\n\n<!-- p7:start -->", 1)
    else:
        s = s.rstrip() + "\n\n" + block + "\n"
    p.write_text(s, encoding="utf-8")


def run(smoke=False, out_dir=R2):
    rng = np.random.default_rng(SEED)
    qset = "latency42_from_pool231_s2026" if smoke else "pool231_s2026"
    qs = json.loads((SRC / f"Data/QuestionSets/qset_{qset}/questions.json").read_text(encoding="utf-8"))
    dom = {q["query_id"]: q["domain"] for q in qs}
    if smoke:
        base = traces("r2_p4_latency42_all_run1_*/trace.jsonl")
        cfgs = {"s01": base, "s010203": traces("r2_p6_latency42_s010203_*_run1_*/trace.jsonl")}
    else:
        cfgs = {"s01": traces("r2_p4_pool231_*_run*_20261115/trace.jsonl"),
                "s0102": traces("r2_p6_pool231_s0102_*_run1_*/trace.jsonl"),
                "s010203": traces("r2_p6_pool231_s010203_*_run1_*/trace.jsonl")}
    searched = {"s01": ["chamchuri_01"], "s0102": WS[:2], "s010203": WS}
    D = pd.concat([frame(ts, c, searched[c], dom) for c, ts in cfgs.items() if ts], ignore_index=True)
    D = add_crag(D)
    present = [c for c in ("s01", "s0102", "s010203") if c in set(D.config)]
    for c in present:
        n = D[D.config == c].groupby("strategy").size()
        assert (n % len(qs) == 0).all(), f"{c}: แถวไม่ครบ {n.to_dict()}"
    T = main_table(D, rng, present)
    DT = domain_table(D, present)
    K = class_table(D, present)
    CO = cost_table(D, present)
    CY = cypher_table(D, present)
    b = D[D.config == "s01"]
    agree = (b.check01_whole == (b.fully_correct == 1)).mean()
    tp_ = ((b.check01_whole == True) & (b.fully_correct == 1)).sum()  # noqa: E712
    fp_ = ((b.check01_whole == True) & (b.fully_correct == 0)).sum()  # noqa: E712
    n_ok = int((b.fully_correct == 1).sum())
    fpr = b[(b.check01_whole == True) & (b.fully_correct == 0)]  # noqa: E712
    why = Counter("ตอบเกิน (FP_extra)" if r.FP_extra > 0 and r.FP_wrong == 0 and r.FP_fabricated == 0 else
                  "แต่งค่า" if r.FP_fabricated > 0 else "ค่าผิดอีกตัว" if r.FP_wrong > 0 else "ขาด item" for _, r in fpr.iterrows())
    rule_agree = (f"ตรงกับ grader {100 * agree:.1f}% ของ {len(b):,} แถว · กฎบอกถูกแต่ grader ผิด {fp_} แถว "
                  f"(precision ของกฎ {100 * tp_ / max(tp_ + fp_, 1):.1f}%, recall {100 * tp_ / max(n_ok, 1):.1f}% ของ {n_ok:,} แถวที่ grader ให้ถูก) · "
                  "กรณีกฎบอกถูกแต่ grader ผิด แยกตามเหตุของ grader: " + ", ".join(f"{k} {v}" for k, v in why.most_common()) +
                  " — กฎตรวจแค่ว่ามีค่าที่ถูก ไม่ตรวจค่าที่ตอบเกิน/ค่าอื่นที่ผิด ตัวเลขเสริมจึงอาจสูงกว่าที่ grader จะให้")
    X = None
    if not smoke:
        C = traces("r2_p6_cross60_own_*_run*_*/trace.jsonl")
        if C:
            cq = json.loads((SRC / "Data/QuestionSets/qset_cross_n60_s21/questions.json").read_text(encoding="utf-8"))
            X = cross_table(add_crag(frame(C, "cross", WS, {q["query_id"]: q["domain"] for q in cq})), rng)
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.concat([T, DT.assign(row_kind="domain")], ignore_index=True).to_csv(out_dir / "t_p6_pool231.csv", index=False, encoding="utf-8-sig")
    K.to_csv(out_dir / "t_p6_answer_class.csv", index=False, encoding="utf-8-sig")
    CO.to_csv(out_dir / "t_p6_cost.csv", index=False, encoding="utf-8-sig")
    CY.to_csv(out_dir / "t_p6_cypher_literal.csv", index=False, encoding="utf-8-sig")
    if X is not None:
        X.to_csv(out_dir / "t_p6_cross60.csv", index=False, encoding="utf-8-sig")
    (out_dir / "p6").mkdir(exist_ok=True)
    D[["config", "strategy", "run", "query_id", "type", "domain", "must_reject", "fully_correct", "answer_class", "mentions_02", "mentions_03",
       "check01", "check01_whole", "chunks_01", "chunks_02", "chunks_03", "target_zero", "cypher_param", "cypher_literal", "literal_rel",
       "answer"]].to_csv(out_dir / "p6/answer_class_rows.csv", index=False, encoding="utf-8-sig")
    meta = f"แถว {len(D):,} · agent error {int(D.agent_error.sum())}"
    block = fragment(T, DT, K, CO, CY, X, rule_agree, meta)
    (out_dir / "p6/report_fragment.md").write_text(block, encoding="utf-8")
    if not smoke:
        write_report(block)
    print(T.to_string()); print(K.to_string()); print(rule_agree)
    return block


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    run(a.smoke, Path(a.out) if a.out else R2)
