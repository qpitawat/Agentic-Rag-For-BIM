"""
เฟส 4 งานรายงาน 2: วิเคราะห์ sweep สัดส่วนคำถามที่ไม่มีคำตอบ จาก trace อย่างเดียว (ไม่เรียก LLM)

  python experiments/ratio_sweep_analysis.py            # ค่าเริ่มต้น: รอบวันที่ 20261115

อ่าน
  Results/multi/r2_p4_pool231_<วิธี>_run<1-3>_<date>/trace.jsonl   (6 วิธี × 3 รอบ, k=50)
  Results/multi/r2_p45_pool231_vector_k25_run1_<date>/trace.jsonl  (ใช้ในเฟส 4.5 ใส่ per_question อย่างเดียว)
  Results/multi/r2_p4_latency42_all_run1_<date>/trace.jsonl        (latency ไม่มีโหลด)
  Data/QuestionSets/qset_pool231_s2026/{questions,subsets}.json
เขียน (Results/report2/)
  t_sweep.csv, t_sweep_curve.csv, t_crossover.csv, t_sweep_pairdiff.csv, t_ra_f1_flat.csv,
  t_pair_accuracy.csv, t_latency42.csv, fig_sweep.png, fig_ra_f1_flat.png,
  per_question.csv (แทนที่เฉพาะแถว phase p4 / p45_k25 / p4_latency42), source/p4_analysis.json

นิยาม (ตรงกับ eval_common.answer_metrics)
  fully_correct = FN == 0 และ FP == 0 (FP รวม wrong + extra + fabricated)
  RA            = ข้อปฏิเสธที่ fully_correct / ข้อปฏิเสธ
  P/R/F1        = เฉพาะข้อตอบได้ · FP = FP_wrong + FP_extra
  FRR           = ข้อตอบได้ที่ TP = 0 และไม่มี FP_wrong/FP_extra / ข้อตอบได้
  CRAG          = +1 fully_correct · −1 มี FP ใดๆ · 0 อื่นๆ (ปฏิเสธ หรือตอบไม่ครบแต่ไม่มี FP)
  FC_ans        = fully_correct ของข้อตอบได้
สถิติ
  ค่าหลัก = ค่าเฉลี่ยของ 3 รอบ ± SD ข้ามรอบ
  CI 95% = bootstrap ระดับคำถาม 10,000 ครั้ง seed 2026 บนค่าเฉลี่ยรายคำถามข้ามรอบ
           สุ่มแยกชั้นตาม must_reject (ตรึงสัดส่วนของชุดไว้)
  ผลต่างระหว่างวิธี = paired bootstrap (ใช้ดัชนีคำถามเดียวกันทุกวิธี)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
OUT = SRC / "Results" / "report2"
POOL = SRC / "Data/QuestionSets/qset_pool231_s2026"
STRATS = ["vector", "graph", "hybrid", "route_fallback", "route_llm", "route_keyword"]
LABEL = {"vector": "Vector", "graph": "Graph", "hybrid": "Hybrid", "route_fallback": "Fallback",
         "route_llm": "LLM-routed", "route_keyword": "Keyword-routed"}
SUBSETS = {"fr10": 0.10, "fr25": 0.25, "fr50": 0.50, "fr75": 0.75}
B, SEED = 10_000, 2026
NO10 = json.loads((OUT / "no10_query_ids.json").read_text(encoding="utf-8"))
NO10 = set(NO10 if isinstance(NO10, list) else NO10.get("query_ids", []))


# ---------------------------------------------------------------- per-question rows
def cypher_status(t):
    if not t.get("cypher"):
        return "none"
    if t.get("graph_rows"):
        return "rows"
    log = t.get("log") or []
    if any("Rows:" in x for x in log):
        return "empty"
    return "error" if any("failed" in x.lower() or "error" in x.lower() for x in log) else "empty"


def tokens(t):
    u = t.get("usage") or {}
    st = [u.get(k) or {} for k in ("cypher", "answer")]
    cached = sum(s.get("cached_tokens", 0) for s in st)
    prompt = sum(s.get("prompt_tokens", 0) for s in st)
    out = sum(s.get("candidates_tokens", 0) + s.get("thoughts_tokens", 0) for s in st)
    return {"tokens_uncached_in": max(prompt - cached, 0), "tokens_cached_in": cached, "tokens_out": out,
            # route_llm: token ของตัว router ถูกรวมไว้ใน stage answer (model_multi/routing.py) แยกรายข้อไม่ได้
            "tokens_routing": "" if t["strategy"] == "route_llm" else 0,
            "tokens_embedding": (u.get("embedding") or {}).get("prompt_tokens", 0),
            "tokens_total": t.get("total_tokens", 0)}


def pq_rows(trace_path, phase, run_name, run_idx, qset, qmeta):
    rows = []
    for line in trace_path.read_text(encoding="utf-8").splitlines():
        t = json.loads(line)
        items = t.get("items") or []
        attached = [i for i in items if i.get("kind") != "answerable"] if not t["must_reject"] else []
        verd = t.get("item_verdicts") or {}
        fp = t["FP"]
        fc = int(t["FN"] == 0 and fp == 0)
        refused = fc if t["must_reject"] else int(t["TP"] == 0 and t["FP_wrong"] + t["FP_extra"] == 0)
        route = t.get("route") or {}
        rows.append({
            "phase": phase, "run_name": run_name, "run_idx": run_idx, "strategy": t["strategy"],
            "k": t.get("top_k_effective") if t.get("top_k_effective") is not None else "",
            "question_set": qset, "query_id": t["query_id"], "pair_of": t.get("pair_of") or "",
            "type": t["type"], "reason": "|".join(i.get("reason", "") for i in items if i.get("kind") != "answerable"),
            "no_answer_source": t.get("no_answer_source") or "", "must_reject": bool(t["must_reject"]),
            "has_attached": bool(attached), "n_items": len(items),
            "TP": t["TP"], "TN": t["TN"], "FP_wrong": t["FP_wrong"], "FP_extra": t["FP_extra"],
            "FP_fabricated": t["FP_fabricated"], "FN": t["FN"], "fully_correct": fc, "refused_whole": refused,
            "attached_verdict": "|".join(verd.get(i["id"], "") for i in attached),
            "route_chosen": route.get("chosen", ""), "escalated": route.get("escalated", ""),
            "cypher_status": cypher_status(t), "cypher_ok_manual": "",
            **tokens(t), "latency_s": round(t.get("latency_s") or 0, 3),
            "agent_error": int(str(t.get("answer", "")).startswith("Error")), "grader_version": t.get("grader_version", ""),
            "_template": qmeta.get(t["query_id"], {}).get("template", ""),
        })
    return rows


# ---------------------------------------------------------------- metrics
def metrics(g):
    """g: DataFrame แถวรายคำถาม (ค่าอาจเป็นค่าเฉลี่ยข้ามรอบ) → dict"""
    rej, ans = g[g.must_reject], g[~g.must_reject]
    tp, fn = ans.TP.sum(), ans.FN.sum()
    fp = (ans.FP_wrong + ans.FP_extra).sum()
    p = tp / (tp + fp) if tp + fp else np.nan
    r = tp / (tp + fn) if tp + fn else np.nan
    return {"n": len(g), "fully_correct_pct": 100 * g.fully_correct.mean(),
            "ra": rej.fully_correct.mean() if len(rej) else np.nan,
            "ra_excl_no10": rej[~rej.query_id.isin(NO10)].fully_correct.mean() if len(rej) else np.nan,
            "fc_ans": ans.fully_correct.mean() if len(ans) else np.nan,
            "f1_answerable": 2 * p * r / (p + r) if p + r else np.nan, "precision": p, "recall": r,
            "false_refusal_rate": ans.refused_whole.mean() if len(ans) else np.nan,
            "crag_score": g.crag.mean(), "tokens_per_q": g.tokens_total.mean(), "latency_s": g.latency_s.mean(),
            "agent_errors": g.agent_error.sum()}


def add_crag(df):
    anyfp = (df.FP_wrong + df.FP_extra + df.FP_fabricated) > 0
    df["crag"] = np.where(df.fully_correct == 1, 1, np.where(anyfp, -1, 0))
    return df


def per_q_mean(df):
    """ค่าเฉลี่ยรายคำถามข้ามรอบ (ต่อวิธี)"""
    num = ["TP", "TN", "FP_wrong", "FP_extra", "FP_fabricated", "FN", "fully_correct", "refused_whole", "crag",
           "tokens_total", "latency_s", "agent_error"]
    return df.groupby(["strategy", "query_id", "must_reject"], as_index=False)[num].mean()


def boot_idx(mask_reject, rng):
    """ดัชนี bootstrap แยกชั้นตาม must_reject: shape (B, n)"""
    rej, ans = np.flatnonzero(mask_reject), np.flatnonzero(~mask_reject)
    parts = []
    if len(ans):
        parts.append(ans[rng.integers(0, len(ans), (B, len(ans)))])
    if len(rej):
        parts.append(rej[rng.integers(0, len(rej), (B, len(rej)))])
    return np.concatenate(parts, axis=1)


def boot_stats(m, idx):
    """m: per-question-mean frame (เรียงลำดับคงที่) · คืน dict ของ array ยาว B"""
    rej = m.must_reject.to_numpy()
    fc, tp, fn = m.fully_correct.to_numpy(), m.TP.to_numpy(), m.FN.to_numpy()
    fp = (m.FP_wrong + m.FP_extra).to_numpy()
    R = rej[idx]
    fc_b = fc[idx]
    with np.errstate(invalid="ignore", divide="ignore"):
        ra = (fc_b * R).sum(1) / R.sum(1)
        fca = (fc_b * ~R).sum(1) / (~R).sum(1)
        TP, FP, FN = (tp[idx] * ~R).sum(1), (fp[idx] * ~R).sum(1), (fn[idx] * ~R).sum(1)
        P, Rc = TP / (TP + FP), TP / (TP + FN)
        f1 = 2 * P * Rc / (P + Rc)
    return {"fc": 100 * fc_b.mean(1), "ra": ra, "fc_ans": fca, "f1": f1}


def ci(a):
    a = a[~np.isnan(a)]
    return (np.percentile(a, 2.5), np.percentile(a, 97.5)) if len(a) else (np.nan, np.nan)


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20261115")
    args = ap.parse_args()
    D = args.date
    multi = SRC / "Results" / "multi"

    questions = json.loads((POOL / "questions.json").read_text(encoding="utf-8"))
    qmeta = {q["query_id"]: {"template": q["provenance"]["template"]} for q in questions}
    subsets = json.loads((POOL / "subsets.json").read_text(encoding="utf-8"))
    subsets = {k: set(v if isinstance(v, list) else v["query_ids"]) for k, v in subsets.items()}

    rows, runs_used = [], []
    for s in STRATS:
        for r in (1, 2, 3):
            name = f"r2_p4_pool231_{s}_run{r}_{D}"
            tp = multi / name / "trace.jsonl"
            if not tp.exists():
                continue
            ug = multi / name / "ungraded.jsonl"
            runs_used.append({"run": name, "ungraded": len(ug.read_text(encoding="utf-8").splitlines()) if ug.exists() else 0,
                              "git_commit": json.loads((multi / name / "manifest.json").read_text(encoding="utf-8")).get("git_commit")})
            rows += pq_rows(tp, "p4", name, r, "pool231", qmeta)
    extra = []
    k25 = multi / f"r2_p45_pool231_vector_k25_run1_{D}"
    if (k25 / "trace.jsonl").exists():
        extra += pq_rows(k25 / "trace.jsonl", "p45_k25", k25.name, 1, "pool231", qmeta)
    lat = multi / f"r2_p4_latency42_all_run1_{D}"
    lat_ok = (lat / "trace.jsonl").exists() and (lat / "results.xlsx").exists()
    if (lat / "trace.jsonl").exists():
        extra += pq_rows(lat / "trace.jsonl", "p4_latency42", lat.name, 1, "latency42_from_pool231", qmeta)

    df = add_crag(pd.DataFrame(rows))
    m_all = per_q_mean(df).sort_values(["strategy", "must_reject", "query_id"]).reset_index(drop=True)
    rng = np.random.default_rng(SEED)

    # ---- t_sweep (subset จริง)
    sweep, flat, boots = [], [], {}
    for sub, ratio in list(SUBSETS.items()) + [("pool", None)]:
        ids = subsets[sub] if sub != "pool" else set(df.query_id)
        base = m_all[(m_all.strategy == STRATS[0]) & m_all.query_id.isin(ids)].reset_index(drop=True)
        idx = boot_idx(base.must_reject.to_numpy(), rng)
        for s in STRATS:
            m = m_all[(m_all.strategy == s) & m_all.query_id.isin(ids)].reset_index(drop=True)
            assert list(m.query_id) == list(base.query_id)
            per_run = pd.DataFrame([metrics(g[g.query_id.isin(ids)]) for _, g in df[df.strategy == s].groupby("run_idx")])
            mean = metrics(m)
            bs = boot_stats(m, idx)
            boots[(sub, s)] = bs
            row = {"strategy": s, "ratio": ratio if ratio is not None else "pool", "n": mean["n"],
                   "n_reject": int(m.must_reject.sum()), "n_runs": len(per_run)}
            for k in ["fully_correct_pct", "ra", "ra_excl_no10", "f1_answerable", "precision", "recall",
                      "false_refusal_rate", "crag_score", "tokens_per_q", "latency_s"]:
                row[k] = per_run[k].mean()
                row[k + "_sd"] = per_run[k].std(ddof=1) if len(per_run) > 1 else np.nan
            row["ci_low"], row["ci_high"] = ci(bs["fc"])
            row["ra_ci_low"], row["ra_ci_high"] = ci(bs["ra"])
            row["f1_ci_low"], row["f1_ci_high"] = ci(bs["f1"])
            row["fc_ans"] = per_run["fc_ans"].mean()
            row["agent_errors_total"] = int(per_run["agent_errors"].sum())
            if ratio is not None:
                sweep.append(row)
            flat.append({**row, "subset": sub})
    t_sweep = pd.DataFrame(sweep)
    t_sweep["latency_note"] = "measured under load (6–7 parallel processes); unloaded latency in t_latency42.csv"
    t_sweep["stress_test"] = t_sweep.ratio.eq(0.75)

    # ---- เส้นต่อเนื่องจากคลังทั้งหมด: FC(r) = r·RA + (1−r)·FC_ans
    pool = pd.DataFrame([f for f in flat if f["subset"] == "pool"]).set_index("strategy")
    rs = np.round(np.arange(0, 0.7501, 0.01), 2)
    curve = []
    for s in STRATS:
        bs = boots[("pool", s)]
        for r in rs:
            v = r * pool.loc[s, "ra"] + (1 - r) * pool.loc[s, "fc_ans"]
            lo, hi = ci(100 * (r * bs["ra"] + (1 - r) * bs["fc_ans"]))
            curve.append({"strategy": s, "r": r, "fully_correct_pct_model": 100 * v, "ci_low": lo, "ci_high": hi})
    t_curve = pd.DataFrame(curve)

    # ---- จุดตัด
    cross = []
    for i, a in enumerate(STRATS):
        for b in STRATS[i + 1:]:
            da = pool.loc[a, "ra"] - pool.loc[b, "ra"]
            dc = pool.loc[a, "fc_ans"] - pool.loc[b, "fc_ans"]
            # d(r) = r·da + (1−r)·dc = 0  →  r = dc / (dc − da)
            r_x = dc / (dc - da) if dc != da else np.nan
            ba, bb = boots[("pool", a)], boots[("pool", b)]
            DA, DC = ba["ra"] - bb["ra"], ba["fc_ans"] - bb["fc_ans"]
            with np.errstate(invalid="ignore", divide="ignore"):
                RX = DC / (DC - DA)
            inr = (RX >= 0) & (RX <= 0.75)
            if 0 <= r_x <= 0.75:
                lead0 = a if dc > 0 else b
                lead1 = b if lead0 == a else a
                desc = (f"{LABEL[lead0]} ahead below r={r_x:.2f}, {LABEL[lead1]} ahead above "
                        f"(model FC at r=0: {100*pool.loc[a,'fc_ans']:.1f} vs {100*pool.loc[b,'fc_ans']:.1f})")
                cross.append({"strategy_a": a, "strategy_b": b, "r_cross": r_x,
                              "r_cross_ci_low": ci(RX[inr])[0], "r_cross_ci_high": ci(RX[inr])[1],
                              "p_cross_in_range": inr.mean(), "description": desc})
    t_cross = pd.DataFrame(cross, columns=["strategy_a", "strategy_b", "r_cross", "r_cross_ci_low", "r_cross_ci_high",
                                           "p_cross_in_range", "description"])

    # ---- paired bootstrap: ผลต่าง FC ระหว่างวิธี ต่อชุดย่อย และที่ r=0.33 (โมเดลจากคลัง)
    pdiff = []
    for sub, ratio in list(SUBSETS.items()) + [("model_r0.33", 0.33)]:
        for i, a in enumerate(STRATS):
            for b in STRATS[i + 1:]:
                if sub.startswith("model"):
                    fa = 100 * (0.33 * boots[("pool", a)]["ra"] + 0.67 * boots[("pool", a)]["fc_ans"])
                    fb = 100 * (0.33 * boots[("pool", b)]["ra"] + 0.67 * boots[("pool", b)]["fc_ans"])
                    point = 100 * (0.33 * (pool.loc[a, "ra"] - pool.loc[b, "ra"]) + 0.67 * (pool.loc[a, "fc_ans"] - pool.loc[b, "fc_ans"]))
                else:
                    fa, fb = boots[(sub, a)]["fc"], boots[(sub, b)]["fc"]
                    ta = t_sweep[(t_sweep.strategy == a) & (t_sweep.ratio == ratio)].fully_correct_pct.iloc[0]
                    tb = t_sweep[(t_sweep.strategy == b) & (t_sweep.ratio == ratio)].fully_correct_pct.iloc[0]
                    point = ta - tb
                lo, hi = ci(fa - fb)
                pdiff.append({"set": sub, "strategy_a": a, "strategy_b": b, "diff_fc_pct": point,
                              "ci_low": lo, "ci_high": hi, "ci_excludes_0": bool(lo > 0 or hi < 0)})
    t_pdiff = pd.DataFrame(pdiff)

    # ---- ตรวจ RA/F1 คงที่: ค่าของคลังอยู่ใน CI ของทุกชุดย่อยไหม
    t_flat = pd.DataFrame(flat)[["strategy", "subset", "n", "n_reject", "ra", "ra_sd", "ra_ci_low", "ra_ci_high",
                                 "f1_answerable", "f1_answerable_sd", "f1_ci_low", "f1_ci_high"]]
    t_flat["pool_ra_in_ci"] = [(r.ra_ci_low <= pool.loc[r.strategy, "ra"] <= r.ra_ci_high) for r in t_flat.itertuples()]
    t_flat["pool_f1_in_ci"] = [(r.f1_ci_low <= pool.loc[r.strategy, "f1_answerable"] <= r.f1_ci_high) for r in t_flat.itertuples()]

    # ---- pair accuracy 105 คู่ในคลัง
    pa = []
    for s in STRATS:
        d = df[df.strategy == s]
        per_run = []
        for _, g in d.groupby("run_idx"):
            ok = dict(zip(g.query_id, g.fully_correct))
            pairs = [(q, p) for q, p, mr in zip(g.query_id, g.pair_of, g.must_reject) if mr and p in ok]
            per_run.append(np.mean([ok[q] and ok[p] for q, p in pairs]))
        # CI: สุ่มคู่ ใช้ค่าเฉลี่ยข้ามรอบของ "ทั้งคู่ถูก" ต่อคู่
        both = d.assign(pk=d.apply(lambda x: x.query_id if x.must_reject else x.pair_of, axis=1))
        both = both[both.pk.isin(set(d[d.must_reject].query_id))]
        per_pair = both.groupby(["pk", "run_idx"]).fully_correct.min().groupby("pk").mean().to_numpy()
        bi = rng.integers(0, len(per_pair), (B, len(per_pair)))
        lo, hi = ci(per_pair[bi].mean(1))
        pa.append({"strategy": s, "n_pairs": len(per_pair), "pair_accuracy": np.mean(per_run),
                   "pair_accuracy_sd": np.std(per_run, ddof=1) if len(per_run) > 1 else np.nan,
                   "ci_low": lo, "ci_high": hi, "n_runs": len(per_run)})
    t_pair = pd.DataFrame(pa)

    # ---- latency42 (ไม่มีโหลด)
    t_lat = pd.DataFrame()
    if extra:
        ex = pd.DataFrame([r for r in extra if r["phase"] == "p4_latency42"])
        if len(ex):
            t_lat = ex.groupby("strategy").agg(n=("query_id", "size"), latency_mean_s=("latency_s", "mean"),
                                                latency_median_s=("latency_s", "median"),
                                                latency_p90_s=("latency_s", lambda x: np.percentile(x, 90)),
                                                latency_mean_answerable_s=("latency_s", lambda x: x[~ex.loc[x.index, "must_reject"]].mean()),
                                                latency_mean_reject_s=("latency_s", lambda x: x[ex.loc[x.index, "must_reject"]].mean()),
                                                tokens_per_q=("tokens_total", "mean"), agent_errors=("agent_error", "sum")
                                                ).reindex(STRATS).reset_index()
            t_lat["complete"] = lat_ok
            t_sweep = t_sweep.merge(t_lat[["strategy", "latency_mean_s"]].rename(columns={"latency_mean_s": "latency_s_unloaded_latency42"}),
                                    on="strategy", how="left")

    # ---- เขียนไฟล์
    t_sweep.rename(columns={"latency_s": "latency_s_under_load", "latency_s_sd": "latency_s_under_load_sd"}).to_csv(OUT / "t_sweep.csv", index=False)
    t_curve.to_csv(OUT / "t_sweep_curve.csv", index=False)
    t_cross.to_csv(OUT / "t_crossover.csv", index=False)
    t_pdiff.to_csv(OUT / "t_sweep_pairdiff.csv", index=False)
    t_flat.to_csv(OUT / "t_ra_f1_flat.csv", index=False)
    t_pair.to_csv(OUT / "t_pair_accuracy.csv", index=False)
    if len(t_lat):
        t_lat.to_csv(OUT / "t_latency42.csv", index=False)

    allrows = pd.DataFrame(rows + extra).drop(columns=["_template"])
    pqf = OUT / "per_question.csv"
    mine = set(allrows.phase)
    if pqf.exists():
        old = pd.read_csv(pqf, keep_default_na=False, na_values=[])
        allrows = pd.concat([old[~old.phase.isin(mine)], allrows], ignore_index=True)
    allrows.to_csv(pqf, index=False)

    (OUT / "source").mkdir(exist_ok=True)
    (OUT / "source" / "p4_analysis.json").write_text(json.dumps({
        "runs": runs_used, "k25_run": k25.name if (k25 / "trace.jsonl").exists() else None,
        "latency_run": lat.name if (lat / "trace.jsonl").exists() else None, "latency_run_complete": lat_ok,
        "bootstrap": {"B": B, "seed": SEED, "stratified_by": "must_reject", "unit": "question (mean over runs)"},
        "no10": sorted(NO10), "script": "experiments/ratio_sweep_analysis.py"}, ensure_ascii=False, indent=1), encoding="utf-8")

    figures(t_sweep, t_curve, t_cross, t_flat)
    pd.set_option("display.width", 250)
    print(t_sweep[["strategy", "ratio", "n", "fully_correct_pct", "fully_correct_pct_sd", "ci_low", "ci_high", "ra", "ra_excl_no10",
                   "f1_answerable", "false_refusal_rate", "crag_score"]].round(3).to_string(index=False))
    print(pool[["ra", "ra_excl_no10", "fc_ans", "f1_answerable"]].round(3))
    print(t_curve[t_curve.r == 0.33].round(2).to_string(index=False))
    print(t_cross.round(3).to_string(index=False))
    print(t_pair.round(3).to_string(index=False))
    print(t_flat[~(t_flat.pool_ra_in_ci & t_flat.pool_f1_in_ci)].round(3).to_string(index=False))
    if len(t_lat):
        print(t_lat.round(2).to_string(index=False))


# ---------------------------------------------------------------- figures
COLORS = dict(zip(STRATS, ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]))
MARKERS = dict(zip(STRATS, ["o", "s", "D", "^", "v", "P"]))
INK, MUTED, GRID = "#1f1f1e", "#6b6a63", "#e4e3dd"


def _style(ax):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"):
        ax.spines[sp].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def figures(t_sweep, t_curve, t_cross, t_flat):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8.5, 5.4))
    _style(ax)
    ax.axvspan(0.5, 0.75, color="#f1f0eb", zorder=0)
    ax.text(0.625, 0.985, "stress test (beyond benchmark range)", transform=ax.get_xaxis_transform(),
            ha="center", va="top", fontsize=8, color=MUTED)
    ax.axvline(0.33, color=MUTED, lw=0.8, ls=":")
    ax.text(0.335, 0.02, "r = 0.33", transform=ax.get_xaxis_transform(), fontsize=8, color=MUTED)
    for s in STRATS:
        c = t_curve[t_curve.strategy == s]
        ax.plot(c.r, c.fully_correct_pct_model, color=COLORS[s], lw=2)
        p = t_sweep[t_sweep.strategy == s]
        ax.errorbar(p.ratio, p.fully_correct_pct, yerr=[p.fully_correct_pct - p.ci_low, p.ci_high - p.fully_correct_pct],
                    fmt=MARKERS[s], color=COLORS[s], ms=7, mec="white", mew=1.2, elinewidth=1.2, capsize=3, label=LABEL[s])
    # ป้ายท้ายเส้น: ดันให้ห่างกันอย่างน้อย 1.6 จุด % กันซ้อน
    ends = sorted(((t_curve[t_curve.strategy == s].iloc[-1].fully_correct_pct_model, s) for s in STRATS), reverse=True)
    placed = []
    for y, s in ends:
        if placed and placed[-1] - y < 1.6:
            y = placed[-1] - 1.6
        placed.append(y)
        ax.annotate(LABEL[s], (0.75, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=8.5,
                    color=INK, annotation_clip=False)
    for x in t_cross.itertuples():
        ca = t_curve[(t_curve.strategy == x.strategy_a)]
        y = np.interp(x.r_cross, ca.r, ca.fully_correct_pct_model)
        ax.plot(x.r_cross, y, "x", color=INK, ms=7, mew=1.6, zorder=5)
    if len(t_cross):
        ax.plot([], [], "x", color=INK, ms=7, mew=1.6, label="crossover")
    else:
        ax.text(0.36, 0.06, "no crossover between any two methods for r in 0–0.75",
                transform=ax.transAxes, fontsize=8, color=MUTED)
    ax.set_xlim(0, 0.75)
    ax.set_xlabel("Share of unanswerable questions (r)", color=INK)
    ax.set_ylabel("Fully correct (%)", color=INK)
    ax.set_title("Fully correct vs. share of unanswerable questions\nlines: r·RA + (1−r)·FC(answerable) from the 231-question pool; "
                 "points: real 140-question subsets, 95% CI", fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=7)
    fig.tight_layout()
    fig.savefig(OUT / "fig_sweep.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True)
    xs = list(SUBSETS.values())
    for ax, (col, lo, hi, title) in zip(axes, [("ra", "ra_ci_low", "ra_ci_high", "Refusal accuracy (RA)"),
                                              ("f1_answerable", "f1_ci_low", "f1_ci_high", "F1 (answerable questions)")]):
        _style(ax)
        for j, s in enumerate(STRATS):
            f = t_flat[(t_flat.strategy == s) & (t_flat.subset != "pool")]
            x = np.array(xs) + (j - 2.5) * 0.012
            ax.errorbar(x, f[col], yerr=[f[col] - f[lo], f[hi] - f[col]], fmt=MARKERS[s] + "-", color=COLORS[s], ms=6,
                        mec="white", mew=1, lw=1.4, elinewidth=1, capsize=2, label=LABEL[s])
        ax.set_title(title, fontsize=10, color=INK, loc="left")
        ax.set_xticks(xs, ["10%", "25%", "50%", "75%\n(stress)"])
        ax.set_xlabel("Share of unanswerable questions", color=INK)
        ax.set_ylim(None, 1.02)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, fontsize=8.5, loc="lower center", ncol=6)
    fig.suptitle("RA and F1 should stay flat across shares (each agent answers questions independently); 95% CI",
                 fontsize=10, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "fig_ra_f1_flat.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
