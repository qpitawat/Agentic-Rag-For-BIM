"""
เฟส 7 งานรายงาน 2: ต้นทุน USD ต่อคำถามและต่อ 1,000 คำถาม (ตาราง 4.9) ไม่เรียก LLM

แหล่ง token (ชุด legacy 100 ข้อ x 3 รอบ):
  paper: graph_fallback_eval_20260820_165314 (vector_k50/graph/hybrid/fallback),
         router_eval_20260731_132538 (Strategy 'routed' = keyword), router_eval_20260805_233341 (llm-routed)
  r2:    p3_cur_fb_run{1,2,3}, p3_cur_router_{keyword,llm}/router_eval.xlsx (เฟส 3)

สูตร (ราคา Standard tier ต่อ 1M token, หน้า PRICE_URL วันที่ PRICE_DATE):
  usd = uncached_in*0.30 + cached_in*0.03 + out*2.50 + embedding*0.20 + routing_usd
  out รวม thinking token แล้ว (evaluator.compute_cost_fields: candidates + thoughts)
  routing_usd = คอลัมน์ 'Routing Cost (USD)' ที่บันทึกไว้ (ราคา LLM ไม่เปลี่ยน ไฟล์ไม่เก็บ in/out ของ routing แยก)
  ไม่รวมค่าเก็บแคช explicit (1.00 USD / 1M token / ชั่วโมง) ซึ่งแยกไว้ใน cache_storage_usd_per_1000q
    = sum(จำนวนแคชที่สร้างตาม Logs x ขนาดแคช) x TTL 0.5 ชม. x 1.00 / 1e6 / จำนวนแถว x 1000 (ขอบบน: คิดเต็ม TTL)
  usd_per_1000q_no_cache: คิด input ทุก token ราคาเต็ม ใช้เทียบ paper กับ r2 โดยไม่ขึ้นกับ cache hit
    (implicit caching ของ Gemini เกิดเองตามจังหวะการยิง request ไม่ใช่คุณสมบัติของระบบ)
ค่า Cost (USD) ที่โค้ดบันทึกใช้ embedding 0.15 (ราคา gemini-embedding-001) จึงต่ำกว่าจริงเล็กน้อย
เก็บไว้ในคอลัมน์ usd_per_q_recorded เพื่อเทียบ

  python experiments/phase7_cost.py
"""

import glob
from pathlib import Path

import pandas as pd

SRC = Path(__file__).resolve().parent.parent
R2 = SRC / "Results/report2"
P3 = R2 / "p3"

PRICE_URL = "https://aistudio.google.com/docs/pricing (redirect from https://ai.google.dev/gemini-api/docs/pricing)"
PRICE_DATE = "2026-11-16"
P_IN, P_CACHED, P_OUT, P_EMB, P_STORAGE_H = 0.30, 0.03, 2.50, 0.20, 1.00  # USD / 1M tokens (storage: / hour)
P_EMB_CODE = 0.15
CACHE_TTL_H = 1800 / 3600  # GraphAgent CACHE_TTL_SECONDS default

NAME = {"vector_k50": "Vector (k=50)", "graph": "Graph", "hybrid": "Hybrid", "fallback": "Graph->Vector fallback",
        "routed": "Keyword router", "keyword-routed": "Keyword router", "llm-routed": "LLM router"}


def load():
    parts = []
    pf = pd.read_excel(P3 / "paper_regraded/graph_fallback_eval_20260820_165314.xlsx", "Results")
    parts.append(pf.assign(source="paper", strategy=pf.Agent))
    kw = pd.read_excel(P3 / "paper_regraded/router_eval_20260731_132538.xlsx", "Results")
    kw = kw[kw.Strategy == "routed"]
    parts.append(kw.assign(source="paper", strategy=kw.Strategy))
    lr = pd.read_excel(P3 / "paper_regraded/router_eval_20260805_233341.xlsx", "Results")
    parts.append(lr.assign(source="paper", strategy=lr.Strategy))
    for i, f in enumerate(sorted(glob.glob(str(P3 / "p3_cur_fb_run*/graph_fallback_eval_*.xlsx"))), 1):
        d = pd.read_excel(f, "Results")
        parts.append(d.assign(source="r2", strategy=d.Agent, Run=i))  # แต่ละไฟล์คือ 1 รอบ (Run=1 ในไฟล์)
    for s in ["keyword", "llm"]:
        d = pd.read_excel(P3 / f"p3_cur_router_{s}/router_eval.xlsx", "Results")
        parts.append(d.assign(source="r2", strategy=d.Strategy))
    d = pd.concat(parts, ignore_index=True)
    for c in ["Routing Tokens", "Routing Cost (USD)"]:
        d[c] = d[c].fillna(0) if c in d else 0
    d["strategy"] = d.strategy.map(NAME)
    d["unc"] = d["Cypher Full-Price Tokens"] + d["Answer Full-Price Tokens"]
    d["cac"] = d["Cypher Cached Tokens"] + d["Answer Cached Tokens"]
    d["out"] = d["Cypher Output Tokens"] + d["Answer Output Tokens"]
    d["emb"] = d["Embedding Tokens"]
    d["ncache"] = d.Logs.astype(str).str.count(r"Gemini cache (?:CREATED|REBUILT)")
    d["csize"] = d.Logs.astype(str).str.extract(r"Gemini cache (?:CREATED|REBUILT)[^|]*\| cached_tokens=(\d+)")[0].astype(float).fillna(0)
    d["usd_nocache"] = ((d.unc + d.cac) * P_IN + d.out * P_OUT + d.emb * P_EMB) / 1e6 + d["Routing Cost (USD)"]
    d["usd"] = (d.unc * P_IN + d.cac * P_CACHED + d.out * P_OUT + d.emb * P_EMB) / 1e6 + d["Routing Cost (USD)"]
    return d


def main():
    d = load()
    rows = []
    order = list(dict.fromkeys(NAME.values()))
    for (src, st), g in sorted(d.groupby(["source", "strategy"]), key=lambda x: (x[0][0], order.index(x[0][1]))):
        per_run = g.groupby("Run").usd.mean()
        storage = (g.ncache * g.csize).sum() * P_STORAGE_H / 1e6 * CACHE_TTL_H  # คิดเต็ม TTL ต่อแคชที่สร้าง (ขอบบน)
        rows.append({
            "source": src, "strategy": st, "n_rows": len(g), "runs": g.Run.nunique(),
            "tokens_uncached_in": round(g.unc.mean(), 1), "tokens_cached_in": round(g.cac.mean(), 1),
            "tokens_out": round(g.out.mean(), 1), "tokens_routing": round(g["Routing Tokens"].mean(), 1),
            "tokens_embedding": round(g.emb.mean(), 1),
            "usd_per_q": round(g.usd.mean(), 6), "usd_per_q_sd_runs": round(per_run.std(ddof=1), 6),
            "usd_per_1000q": round(g.usd.mean() * 1000, 3),
            "usd_per_q_recorded": round(g["Cost (USD)"].mean(), 6),
            "share_output_pct": round(100 * (g.out * P_OUT).sum() / 1e6 / g.usd.sum(), 1),
            "usd_per_1000q_no_cache": round(g.usd_nocache.mean() * 1000, 3),
            "explicit_caches_created": int(g.ncache.sum()),
            "cache_storage_usd_per_1000q": round(storage / len(g) * 1000, 4),
            "price_date": PRICE_DATE, "price_url": PRICE_URL,
        })
    t = pd.DataFrame(rows)
    t.to_csv(R2 / "t_cost.csv", index=False, encoding="utf-8-sig")
    print(t.drop(columns=["price_url", "price_date"]).to_string())
    # ส่วนต่าง r2 − paper ต่อ 1,000 คำถาม
    ix = t.set_index(["strategy", "source"])
    p = ix.usd_per_1000q.unstack()
    p["diff_r2_minus_paper"] = p.r2 - p.paper
    p["ratio_r2_over_paper"] = p.r2 / p.paper
    nc = ix.usd_per_1000q_no_cache.unstack()
    p["ratio_no_cache"] = nc.r2 / nc.paper
    print(p.round(3).to_string())
    frag(t, p)


def frag(t, p):
    L = ["<!-- p7:start -->", "## เฟส 7: ต้นทุน USD (ตาราง 4.9, `experiments/phase7_cost.py`, `t_cost.csv`)", "",
         f"ราคา gemini-2.5-flash Standard tier ต่อ 1M token: input {P_IN}, cached input {P_CACHED}, output (รวม thinking) {P_OUT}, "
         f"ค่าเก็บแคช {P_STORAGE_H}/ชม. · gemini-embedding-2 (text) {P_EMB} · ที่มา {PRICE_URL} ดูเมื่อ {PRICE_DATE}", "",
         "ชุด legacy 100 ข้อ × 3 รอบ ค่าเป็นค่าเฉลี่ยต่อคำถาม (token) และ USD ต่อ 1,000 คำถาม (± SD ระหว่างรอบ × 1000)", "",
         "| ที่มา | วิธี | uncached in | cached in | out | routing | embedding | USD/1,000 คำถาม | ± SD | ไม่มีแคช | ค่าเก็บแคช/1,000 | บันทึกในไฟล์ (emb 0.15) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in t.itertuples():
        L.append(f"| {r.source} | {r.strategy} | {r.tokens_uncached_in:,.0f} | {r.tokens_cached_in:,.0f} | {r.tokens_out:,.0f} | "
                 f"{r.tokens_routing:,.0f} | {r.tokens_embedding:,.0f} | {r.usd_per_1000q:.3f} | {r.usd_per_q_sd_runs*1000:.3f} | "
                 f"{r.usd_per_1000q_no_cache:.3f} | {r.cache_storage_usd_per_1000q:.3f} | {r.usd_per_q_recorded*1000:.3f} |")
    L += ["", "| วิธี | paper USD/1,000 | r2 USD/1,000 | r2 − paper | r2 / paper | r2 / paper (ไม่มีแคช) |", "|---|---|---|---|---|---|"]
    for s, r in p.iterrows():
        L.append(f"| {s} | {r.paper:.3f} | {r.r2:.3f} | {r.diff_r2_minus_paper:+.3f} | {r.ratio_r2_over_paper:.2f} | {r.ratio_no_cache:.2f} |")
    L += ["", "<!-- p7:end -->"]
    f = R2 / "report_numbers.md"
    s = f.read_text(encoding="utf-8")
    block = "\n".join(L)
    if "<!-- p7:start -->" in s:
        s = s[:s.index("<!-- p7:start -->")] + block + s[s.index("<!-- p7:end -->") + len("<!-- p7:end -->"):]
    else:
        s = s.rstrip() + "\n\n" + block + "\n"
    f.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    main()
