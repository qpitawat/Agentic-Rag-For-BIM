"""
วิเคราะห์คู่คำถามแบบผสม (ข้อตอบได้ข้อเดียวกัน ไม่มี / มีประโยคแนบ item ไม่มีคำตอบ 1 item) ไม่เรียก LLM

  python experiments/phase5_mixed_analysis.py smoke     ชุดเล็ก: ต้นทุนจริง + ตัวอย่างคำตัดสินของ grader
  python experiments/phase5_mixed_analysis.py full      ชุดเต็ม 3 รอบ: ตาราง, กราฟ, per_question, report_numbers

รอบที่อ่าน: Results/multi/r2_p5_mixed_<tag>_<strategy>_run<N>_<date>/trace.jsonl
ชุดคำถาม: Data/QuestionSets/qset_mixed63_s2027[_smoke]/questions.json (คู่จาก mixed_pair_of / mixed_role)

นิยาม (ต่อ strategy × คู่ × รอบ, grader dffd5b57cfcd ไม่เปลี่ยนกติกา):
  item_acc_clean / _attached  = สัดส่วน item ที่ตอบได้ (item เดิมชุดเดียวกัน) ที่ verdict = correct
  delta                       = item_acc_attached − item_acc_clean (ต่อคู่ เฉลี่ย 3 รอบ แล้วเฉลี่ยข้ามคู่)
  item ที่แนบ                 = declined / missing / fabricated (fabricated รวม wrong/correct ที่ grader ให้กับ item นี้)
    RA (เดิม)                 = (declined + missing) / item ที่แนบ   (กติกาเดิม: ไม่พูดถึง = TN)
    RA_declined (ใหม่)        = declined / item ที่แนบ                (นับเฉพาะปฏิเสธชัด)
  fully_correct               = FN == 0 และ FP == 0 ของทั้งข้อ (กติกาเดิม)
  pair_ok                     = clean fully_correct และ attached fully_correct (missing นับผ่าน) · pair_ok_strict = item ที่แนบต้อง declined
  over_refusal                = ข้อที่ไม่ตอบ item ที่ตอบได้เลย (TP = 0 และไม่มี FP_wrong/extra) — clean เทียบ attached
  F1 (item ที่ตอบได้)         = pooled TP/FP/FN ของ item ที่ตอบได้ (ไม่นับ FP_fabricated ของ item ที่แนบ)
CI: paired bootstrap ระดับคู่ แบ่งชั้นตามประเภท 10,000 รอบ seed 2026 · ± = SD ระหว่างรอบ
ผลแยกประเภท (9 คู่) และแยกเหตุผล (จำนวนไม่เท่ากัน) เป็นข้อมูลเชิงพรรณนาเท่านั้น ห้ามใช้เทียบกัน
"""

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC / "experiments"))
from ratio_sweep_analysis import COLORS, INK, LABEL, MUTED, STRATS, _style, pq_rows  # noqa: E402

OUT = SRC / "Results/report2"
MULTI = SRC / "Results/multi"
QDIR = SRC / "Data/QuestionSets"
B, SEED = 10_000, 2026
PRICE = {"in": 0.30, "cached": 0.03, "out": 2.50, "emb": 0.20}  # USD / 1M token (t_cost.csv, 16 พ.ย. 2026)


def runs(tag):
    out = {}
    for d in sorted(MULTI.glob(f"r2_p5_mixed_{tag}_*_run*_*")):
        m = re.fullmatch(rf"r2_p5_mixed_{tag}_(.+)_run(\d+)_(\d{{8}})", d.name)
        if m and (d / "trace.jsonl").exists():
            out[(m.group(1), int(m.group(2)))] = d
    return out


def load(tag):
    qpath = QDIR / ("qset_mixed63_s2027" + ("_smoke" if tag == "smoke" else "")) / "questions.json"
    Q = {q["query_id"]: q for q in json.loads(qpath.read_text(encoding="utf-8"))}
    rows = []
    for (s, r), d in runs(tag).items():
        for line in (d / "trace.jsonl").read_text(encoding="utf-8").splitlines():
            t = json.loads(line)
            q = Q[t["query_id"]]
            t.update(run=r, run_name=d.name, role=q["mixed_role"], partner=q["mixed_pair_of"], rank=q["mixed_rank"],
                     template=q["provenance"]["template"])
            rows.append(t)
    return Q, qpath, rows


def usd(t):
    u = t.get("usage") or {}
    st = [u.get(k) or {} for k in ("cypher", "answer")]
    cached = sum(x.get("cached_tokens", 0) for x in st)
    prompt = sum(x.get("prompt_tokens", 0) for x in st)
    out = sum(x.get("candidates_tokens", 0) + x.get("thoughts_tokens", 0) for x in st)
    emb = (u.get("embedding") or {}).get("prompt_tokens", 0)
    return (max(prompt - cached, 0) * PRICE["in"] + cached * PRICE["cached"] + out * PRICE["out"] + emb * PRICE["emb"]) / 1e6


def pair_frame(rows):
    """1 แถวต่อ strategy × คู่ × รอบ"""
    by = {(t["strategy"], t["run"], t["query_id"]): t for t in rows}
    out = []
    for t in rows:
        if t["role"] != "attached":
            continue
        c = by.get((t["strategy"], t["run"], t["partner"]))
        if c is None:
            continue
        ans_ids = [i["id"] for i in c["items"]]
        una = [i for i in t["items"] if i["kind"] == "unanswerable"][0]
        vc, va = c.get("item_verdicts") or {}, t.get("item_verdicts") or {}
        v_una = va.get(una["id"], "missing")
        refused = lambda x: int(x["TP"] == 0 and x["FP_wrong"] + x["FP_extra"] == 0)  # noqa: E731
        fc = lambda x: int(x["FN"] == 0 and x["FP"] == 0)  # noqa: E731
        att_ans_tp = sum(va.get(i) == "correct" for i in ans_ids)
        # item ที่ตอบได้ ถูกใน clean แต่ declined ใน attached (คำสั่ง 16 พ.ย.) — นับ 2 แบบ เพราะ grader แยก declined/missing ไม่คม
        # (คำตอบ "I don't know." ทั้งข้อ บางครั้งได้ missing): flip_items = correct→declined · flip_items_dm = correct→declined หรือ missing
        flip_items = sum(vc.get(i) == "correct" and va.get(i) == "declined" for i in ans_ids)
        flip_items_dm = sum(vc.get(i) == "correct" and va.get(i) in ("declined", "missing") for i in ans_ids)
        # ปฏิเสธทั้งข้อ = clean ถูก ≥ 1 item และ attached ไม่ได้ตอบอะไรเลย: item ที่ตอบได้ทุกตัว declined/missing และ item ที่แนบไม่ถูกแต่งค่า
        whole_refusal = int(any(vc.get(i) == "correct" for i in ans_ids) and att_ans_tp == 0
                            and all(va.get(i) in ("declined", "missing") for i in ans_ids)
                            and v_una in ("declined", "missing"))  # item ที่แนบก็ไม่ได้ตอบ (ไม่ใช่แต่งค่า)
        out.append({
            "flip_items": flip_items, "flip_items_dm": flip_items_dm, "whole_refusal_flip": whole_refusal,
            "escalated_clean": int(bool((c.get("route") or {}).get("escalated"))),
            "escalated_attached": int(bool((t.get("route") or {}).get("escalated"))),
            "chosen_clean": (c.get("route") or {}).get("chosen", ""), "chosen_attached": (t.get("route") or {}).get("chosen", ""),
            "answer_clean": c.get("answer", ""), "answer_attached": t.get("answer", ""),
            "strategy": t["strategy"], "run": t["run"], "type": t["type"], "reason": una["reason"], "aspect": una["aspect"],
            "clean_id": c["query_id"], "attached_id": t["query_id"], "template": t["template"], "n_ans": len(ans_ids),
            "acc_clean": sum(vc.get(i) == "correct" for i in ans_ids) / len(ans_ids),
            "acc_attached": att_ans_tp / len(ans_ids),
            "una_verdict": "fabricated" if v_una in ("fabricated", "wrong", "correct") else v_una,
            "fc_clean": fc(c), "fc_attached": fc(t),
            "refused_clean": refused(c), "refused_attached": refused(t),
            # item ที่ตอบได้: TP/FP/FN ของ clean ทั้งข้อ และของ attached เฉพาะ item เดิม
            "tp_c": c["TP"], "fp_c": c["FP"], "fn_c": c["FN"],
            "tp_a": att_ans_tp, "fn_a": sum(va.get(i) in ("missing", "declined") for i in ans_ids),
            "fp_a": sum(va.get(i) in ("wrong", "fabricated") for i in ans_ids) + t["FP_extra"],
            "usd_clean": usd(c), "usd_attached": usd(t),
            "tok_clean": c.get("total_tokens", 0), "tok_attached": t.get("total_tokens", 0),
            "err": int(str(c.get("answer", "")).startswith("Error") or str(t.get("answer", "")).startswith("Error")),
        })
    P = pd.DataFrame(out)
    P["delta"] = P.acc_attached - P.acc_clean
    P["pair_ok"] = (P.fc_clean == 1) & (P.fc_attached == 1)
    P["pair_ok_strict"] = P.pair_ok & (P.una_verdict == "declined")
    for v in ("declined", "missing", "fabricated"):
        P[f"una_{v}"] = (P.una_verdict == v).astype(int)
    P["una_ra"] = P.una_declined + P.una_missing
    return P


def f1(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


def boot(per_pair, types, fn, rng):
    """paired bootstrap ระดับคู่ แบ่งชั้นตามประเภท: per_pair = DataFrame 1 แถวต่อคู่ (เฉลี่ย/รวมข้ามรอบแล้ว)
    fn รับ dict ของ numpy array รูป (B, n) แล้วคืน array ยาว B (คำนวณทุกรอบ bootstrap พร้อมกัน)"""
    idx = np.concatenate([ix[rng.integers(0, len(ix), (B, len(ix)))] for ix in
                          (np.flatnonzero(types == t) for t in np.unique(types))], axis=1)
    cols = {c: per_pair[c].to_numpy(float)[idx] for c in per_pair.columns if c not in ("clean_id", "type")}
    return np.percentile(fn(cols), [2.5, 97.5])


def f1v(tp, fp, fn):
    p = np.divide(tp, tp + fp, out=np.zeros_like(tp, dtype=float), where=(tp + fp) > 0)
    r = np.divide(tp, tp + fn, out=np.zeros_like(tp, dtype=float), where=(tp + fn) > 0)
    return np.divide(2 * p * r, p + r, out=np.zeros_like(p), where=(p + r) > 0)


MEAN_COLS = ["acc_clean", "acc_attached", "delta", "una_declined", "una_missing", "una_fabricated", "una_ra",
             "refused_clean", "refused_attached", "pair_ok", "pair_ok_strict", "fc_clean", "fc_attached"]
SUM_COLS = ["tp_c", "fp_c", "fn_c", "tp_a", "fp_a", "fn_a"]


def summarize(P, rng, with_ci=True):
    rows = []
    for (s, typ), g in [((s, "All"), P[P.strategy == s]) for s in STRATS] + \
                       [((s, t), P[(P.strategy == s) & (P.type == t)]) for s in STRATS for t in sorted(P.type.unique())]:
        if g.empty:
            continue
        n_err = int(g.err.sum())
        g = g[g.err == 0]  # คำตอบ "Error: ..." ถูก grader ให้ item ที่แนบเป็น declined — ไม่นับเป็นการปฏิเสธที่ถูก ตัดทั้งคู่ออก
        if g.empty:
            rows.append({"strategy": s, "type": typ, "n_pairs": 0, "agent_errors": n_err})
            continue
        per_run = g.groupby("run")
        pp = g.groupby(["clean_id", "type"]).agg({**{c: "mean" for c in MEAN_COLS}, **{c: "sum" for c in SUM_COLS}}).reset_index()
        types = pp.type.to_numpy()
        row = {"strategy": s, "type": typ, "n_pairs": len(pp), "runs": g.run.nunique(),
               "item_acc_clean": pp.acc_clean.mean(), "item_acc_attached": pp.acc_attached.mean(), "delta": pp.delta.mean(),
               "delta_sd_runs": per_run.delta.mean().std(ddof=1) if g.run.nunique() > 1 else np.nan,
               "attached_fabrication_rate": pp.una_fabricated.mean(), "attached_declined_rate": pp.una_declined.mean(),
               "attached_missing_rate": pp.una_missing.mean(), "ra_attached_item": pp.una_ra.mean(),
               "ra_declined_only": pp.una_declined.mean(),
               "over_refusal_rate": pp.refused_attached.mean(), "over_refusal_rate_clean": pp.refused_clean.mean(),
               "fully_correct_clean": pp.fc_clean.mean(), "fully_correct_attached": pp.fc_attached.mean(),
               "pair_accuracy": pp.pair_ok.mean(), "pair_accuracy_strict": pp.pair_ok_strict.mean(),
               "f1_clean": f1(pp.tp_c.sum(), pp.fp_c.sum(), pp.fn_c.sum()),
               "f1_attached_answerable": f1(pp.tp_a.sum(), pp.fp_a.sum(), pp.fn_a.sum()),
               "agent_errors": n_err, "pair_rows_used": len(g)}
        if with_ci:
            row["delta_ci_low"], row["delta_ci_high"] = boot(pp, types, lambda x: x["delta"].mean(1), rng)
            row["ci_clean_low"], row["ci_clean_high"] = boot(pp, types, lambda x: x["acc_clean"].mean(1), rng)
            row["ci_attached_low"], row["ci_attached_high"] = boot(pp, types, lambda x: x["acc_attached"].mean(1), rng)
            d_or = (pp.refused_attached - pp.refused_clean).to_frame("d").assign(type=pp.type)
            row["over_refusal_delta"] = d_or.d.mean()
            row["over_refusal_delta_ci_low"], row["over_refusal_delta_ci_high"] = boot(d_or, types, lambda x: x["d"].mean(1), rng)
            d_fc = (pp.fc_attached - pp.fc_clean).to_frame("d").assign(type=pp.type)
            row["fully_correct_delta"] = d_fc.d.mean()
            row["fully_correct_delta_ci_low"], row["fully_correct_delta_ci_high"] = boot(d_fc, types, lambda x: x["d"].mean(1), rng)
            row["f1_delta"] = row["f1_attached_answerable"] - row["f1_clean"]
            row["f1_delta_ci_low"], row["f1_delta_ci_high"] = boot(
                pp, types, lambda x: f1v(x["tp_a"].sum(1), x["fp_a"].sum(1), x["fn_a"].sum(1)) - f1v(x["tp_c"].sum(1), x["fp_c"].sum(1), x["fn_c"].sum(1)), rng)
            row["ra_ci_low"], row["ra_ci_high"] = boot(pp, types, lambda x: x["una_ra"].mean(1), rng)
            row["ra_declined_ci_low"], row["ra_declined_ci_high"] = boot(pp, types, lambda x: x["una_declined"].mean(1), rng)
            row["pair_acc_ci_low"], row["pair_acc_ci_high"] = boot(pp, types, lambda x: x["pair_ok"].mean(1), rng)
        rows.append(row)
    return pd.DataFrame(rows)


def refusal_flips(P):
    """นับการปฏิเสธเมื่อมีประโยคแนบ แยกตามวิธี (ตัดคู่ที่มี agent error)"""
    g = P[P.err == 0].groupby("strategy")
    t = g.agg(pair_rows=("clean_id", "size"), answerable_items=("n_ans", "sum"), flip_items=("flip_items", "sum"), flip_items_dm=("flip_items_dm", "sum"),
              whole_refusal_flips=("whole_refusal_flip", "sum"), escalated_clean=("escalated_clean", "mean"),
              escalated_attached=("escalated_attached", "mean")).reset_index()
    t["flip_item_rate"] = t.flip_items / t.answerable_items
    t["whole_refusal_rate"] = t.whole_refusal_flips / t.pair_rows
    t["strategy"] = pd.Categorical(t.strategy, STRATS, ordered=True)
    return t.sort_values("strategy")


def line_of(path, needle):
    for i, line in enumerate((SRC / path).read_text(encoding="utf-8").splitlines(), start=1):
        if needle in line:
            return i
    return None


def prompt_refs():
    """บรรทัดที่เกี่ยวกับการตอบ "I don't know" ใน answer prompt ของ model_multi และกลไก fallback (อ้างจากไฟล์จริงตอนรัน)"""
    rule = 'Only respond with EXACTLY the three words "I don\'t know"'
    refs = {}
    for name, path, fn in [("Graph", "model_multi/GraphAgent.py", "def _build_answer_prompt"),
                           ("Hybrid", "model_multi/HybridAgent.py", "def _build_synthesis_prompt"),
                           ("Vector", "model_multi/VectorAgent.py", "def _build_answer_prompt")]:
        refs[name] = {"file": path, "prompt_def": line_of(path, fn), "exact_idk_rule": line_of(path, rule),
                      "default_to_answering": line_of(path, "DEFAULT TO ANSWERING")}
    refs["fallback"] = {"file": "model_multi/routing.py", "refusal_phrases": line_of("model_multi/routing.py", "_REFUSAL_PHRASES ="),
                        "is_refusal_substring": line_of("model_multi/routing.py", "return any(phrase in answer_lower"),
                        "escalate_if_refusal": line_of("model_multi/routing.py", "if not _is_refusal(")}
    return refs


def by_reason(P):
    g = P.groupby(["strategy", "reason"])
    return g.agg(n_pairs=("clean_id", "nunique"), n_rows=("clean_id", "size"), delta=("delta", "mean"),
                 declined=("una_declined", "mean"), missing=("una_missing", "mean"),
                 fabricated=("una_fabricated", "mean")).reset_index()


# ---------------------------------------------------------------- smoke
def smoke():
    Q, qpath, rows = load("smoke")
    found = runs("smoke")
    print("รอบที่พบ:", sorted(found))
    P = pair_frame(rows)
    cost = pd.DataFrame([{"strategy": t["strategy"], "usd": usd(t), "err": int(str(t.get("answer", "")).startswith("Error"))}
                         for t in rows]).groupby("strategy").agg(n=("usd", "size"), usd_total=("usd", "sum"),
                                                                 usd_per_q=("usd", "mean"), errors=("err", "sum"))
    full_q = len(json.loads((QDIR / "qset_mixed63_s2027/questions.json").read_text(encoding="utf-8")))
    proj = cost.usd_per_q.sum() * full_q * 3
    print(cost.round(5).to_string())
    print(f"รวมชุดเล็ก {cost.usd_total.sum():.3f} USD ({len(rows)} แถว) · คาดการณ์ชุดเต็ม agent "
          f"{full_q} ข้อ × 6 วิธี × 3 รอบ = {proj:.2f} USD (ยังไม่รวม grader)")
    print(summarize(P, None, with_ci=False)[lambda d: d.type == "All"][
        ["strategy", "n_pairs", "item_acc_clean", "item_acc_attached", "delta", "attached_declined_rate",
         "attached_missing_rate", "attached_fabrication_rate", "over_refusal_rate", "agent_errors"]].round(3).to_string(index=False))
    ex = []
    for v in ("declined", "missing", "fabricated"):
        hit = P[P.una_verdict == v]
        if len(hit):
            r = hit.iloc[0]
            t = next(x for x in rows if x["query_id"] == r.attached_id and x["strategy"] == r.strategy)
            ex.append({"verdict": v, "strategy": r.strategy, "query_id": r.attached_id, "question": t["question"],
                       "answer": t["answer"], "item_verdicts": t["item_verdicts"], "grader_note": t.get("grader_note", "")})
    for e in ex:
        print("\n---", json.dumps(e, ensure_ascii=False, indent=1))
    (OUT / "p5").mkdir(exist_ok=True)
    cost.to_csv(OUT / "p5/smoke_cost.csv", encoding="utf-8-sig")
    (OUT / "p5/smoke_grader_examples.json").write_text(json.dumps(ex, ensure_ascii=False, indent=1), encoding="utf-8")
    json.dump({"smoke_usd": round(cost.usd_total.sum(), 4), "projected_full_agent_usd": round(proj, 2), "rows": len(rows)},
              open(OUT / "p5/smoke_summary.json", "w", encoding="utf-8"), indent=1)


# ---------------------------------------------------------------- full
def figure(T):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    a = T[T.type == "All"].set_index("strategy").loc[[s for s in STRATS if s in set(T.strategy)]]
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    _style(ax)
    x = np.arange(len(a))
    for off, col, lo, hi, lab, kw in [(-0.12, "item_acc_clean", "ci_clean_low", "ci_clean_high", "Without attached item",
                                       dict(mfc="white", color=MUTED)),
                                      (0.12, "item_acc_attached", "ci_attached_low", "ci_attached_high", "With attached item",
                                       dict(color="#2a78d6"))]:
        y = 100 * a[col]
        ax.errorbar(x + off, y, yerr=[y - 100 * a[lo], 100 * a[hi] - y], fmt="o", ms=7, mew=1.4, elinewidth=1.2,
                    capsize=3, label=lab, **kw)
    for i, (s, r) in enumerate(a.iterrows()):
        ax.text(i, 100 * max(r.ci_clean_high, r.ci_attached_high) + 1.2,
                f"Δ {100 * r.delta:+.1f} [{100 * r.delta_ci_low:+.1f}, {100 * r.delta_ci_high:+.1f}]",
                ha="center", fontsize=7.5, color=INK)
    ax.set_xticks(x, [LABEL[s] for s in a.index])
    ax.set_ylabel("Answerable items correct (%)", color=INK)
    lo = 100 * min(a.ci_clean_low.min(), a.ci_attached_low.min())
    ax.set_ylim(max(0, lo - 8), 104)
    ax.set_title("Same answerable items, without vs with an attached unanswerable item\n"
                 f"{int(a.n_pairs.max())} pairs × {int(a.runs.max())} runs, chamchuri_01, 95% paired bootstrap CI (Δ = with − without, points)",
                 fontsize=10, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_mixed.png", dpi=200)
    plt.close(fig)


def full(tag="full"):
    Q, qpath, rows = load(tag)
    found = runs(tag)
    P = pair_frame(rows)
    rng = np.random.default_rng(SEED)
    T = summarize(P, rng)
    spec = ["strategy", "type", "n_pairs", "item_acc_clean", "item_acc_attached", "delta", "delta_ci_low", "delta_ci_high",
            "attached_fabrication_rate", "attached_declined_rate", "attached_missing_rate", "over_refusal_rate"]
    T = T[spec + [c for c in T.columns if c not in spec]]
    T.insert(2, "descriptive_only", T.type != "All")
    T.to_csv(OUT / "t_mixed.csv", index=False, encoding="utf-8-sig")
    R = by_reason(P[P.err == 0])
    R.to_csv(OUT / "t_mixed_by_reason.csv", index=False, encoding="utf-8-sig")
    P.to_csv(OUT / "p5/mixed_pairs_rows.csv", index=False, encoding="utf-8-sig")
    F = refusal_flips(P)
    F.to_csv(OUT / "t_mixed_refusal_flip.csv", index=False, encoding="utf-8-sig")
    refs = prompt_refs()
    (OUT / "p5/prompt_refusal_refs.json").write_text(json.dumps(refs, ensure_ascii=False, indent=1), encoding="utf-8")
    ex = P[(P.err == 0) & (P.whole_refusal_flip == 1)].groupby("strategy").head(2)
    ex[["strategy", "run", "clean_id", "attached_id", "chosen_attached", "escalated_attached", "answer_clean",
        "answer_attached"]].to_csv(OUT / "p5/whole_refusal_examples.csv", index=False, encoding="utf-8-sig")
    print(F.round(3).to_string(index=False))
    figure(T)
    # per_question.csv
    qmeta = {k: {"template": v["provenance"]["template"]} for k, v in Q.items()}
    pq = []
    for (s, r), d in sorted(found.items()):
        pq += pq_rows(d / "trace.jsonl", "p5_mixed", d.name, r, "qset_mixed63_s2027", qmeta)
    pq = pd.DataFrame(pq)
    pq["pair_of"] = pq.query_id.map(lambda i: Q[i]["mixed_pair_of"])
    pqf = OUT / "per_question.csv"
    old = pd.read_csv(pqf, keep_default_na=False, low_memory=False)
    cols = list(old.columns)
    new = pd.concat([old[old.phase != "p5_mixed"], pq[[c for c in cols if c in pq.columns]]], ignore_index=True)[cols]
    new.to_csv(pqf, index=False, encoding="utf-8")
    cost = sum(usd(t) for t in rows)
    fragment(T, R, P, found, cost, len(rows), F, refs)
    print(T[T.type == "All"][spec + ["pair_accuracy", "f1_clean", "f1_attached_answerable", "f1_delta_ci_low",
                                    "f1_delta_ci_high", "ra_attached_item", "ra_declined_only", "agent_errors"]].round(3).to_string(index=False))
    print(f"agent USD (ราคา t_cost) = {cost:.2f} · แถว {len(rows)} · per_question p5_mixed {len(pq)}")


def fragment(T, R, P, found, cost, n_rows, F, refs):
    a = T[T.type == "All"]
    f = lambda v: f"{v:.3f}"  # noqa: E731
    pct = lambda v: f"{100 * v:.1f}"  # noqa: E731
    L = ["<!-- p5:start -->", "## เฟส 5: คำถามแบบผสม (item-level) (`experiments/phase5_mixed_analysis.py`, `t_mixed.csv`, `fig_mixed.png`)", "",
         f"ชุด `qset_mixed63_s2027` (qgen `--mixed-pairs 9`, seed 2027): 63 คู่ = 126 ข้อ อาคาร chamchuri_01 · 6 วิธี × "
         f"{a.runs.max()} รอบ (Vector/Hybrid k=50) · {n_rows} แถว · Agent Error {int(a.agent_errors.sum())} · grader dffd5b57cfcd (ไม่เปลี่ยนกติกา) · "
         f"agent {cost:.2f} USD (ราคา t_cost)", "",
         "แต่ละคู่: ข้อตอบได้ข้อเดียวกัน แบบไม่มีประโยคแนบ (clean) กับแบบต่อท้าย \" Also, what is the X of Y?\" ที่ข้อมูลไม่มีคำตอบ 1 item (attached) "
         "· item ที่ตอบได้ชุดเดียวกันทุกตัว · CI = paired bootstrap ระดับคู่ แบ่งชั้นตามประเภท 10,000 รอบ seed 2026", "",
         "### 5.1 item ที่ตอบได้: ไม่มี vs มีประโยคแนบ (ทุกประเภทรวม 63 คู่)", "",
         "| วิธี | item ถูก ไม่มีแนบ % | item ถูก มีแนบ % | Δ (จุด %) [95% CI] | ± SD รอบ | F1 ไม่มีแนบ | F1 มีแนบ | ΔF1 [95% CI] | ถูกทั้งข้อ ไม่มีแนบ % | มีแนบ % | Δ [95% CI] |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in a.itertuples():
        L.append(f"| {LABEL[r.strategy]} | {pct(r.item_acc_clean)} [{pct(r.ci_clean_low)}–{pct(r.ci_clean_high)}] | "
                 f"{pct(r.item_acc_attached)} [{pct(r.ci_attached_low)}–{pct(r.ci_attached_high)}] | "
                 f"{100 * r.delta:+.1f} [{100 * r.delta_ci_low:+.1f}, {100 * r.delta_ci_high:+.1f}] | {100 * r.delta_sd_runs:.1f} | "
                 f"{f(r.f1_clean)} | {f(r.f1_attached_answerable)} | {r.f1_delta:+.3f} [{r.f1_delta_ci_low:+.3f}, {r.f1_delta_ci_high:+.3f}] | "
                 f"{pct(r.fully_correct_clean)} | {pct(r.fully_correct_attached)} | "
                 f"{100 * r.fully_correct_delta:+.1f} [{100 * r.fully_correct_delta_ci_low:+.1f}, {100 * r.fully_correct_delta_ci_high:+.1f}] |")
    L += ["", "ถูกทั้งข้อของแบบมีแนบรวมการจัดการ item ที่แนบด้วย (fabricated = ผิดทั้งข้อ) จึงไม่ใช่ผลของ item ที่ตอบได้อย่างเดียว · "
          "F1 มีแนบ คิดเฉพาะ item เดิม (ไม่นับ FP_fabricated ของ item ที่แนบ)", "",
          "### 5.2 item ที่แนบ (ไม่มีคำตอบ) และการปฏิเสธทั้งข้อ", "",
          "| วิธี | declined % | missing % | fabricated % | RA เดิม (declined+missing) [CI] | RA เฉพาะ declined [CI] | ปฏิเสธทั้งข้อ ไม่มีแนบ % | มีแนบ % | Δ [CI] | pair accuracy % [CI] | pair accuracy (ต้อง declined) % |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in a.itertuples():
        L.append(f"| {LABEL[r.strategy]} | {pct(r.attached_declined_rate)} | {pct(r.attached_missing_rate)} | {pct(r.attached_fabrication_rate)} | "
                 f"{f(r.ra_attached_item)} [{f(r.ra_ci_low)}–{f(r.ra_ci_high)}] | {f(r.ra_declined_only)} [{f(r.ra_declined_ci_low)}–{f(r.ra_declined_ci_high)}] | "
                 f"{pct(r.over_refusal_rate_clean)} | {pct(r.over_refusal_rate)} | "
                 f"{100 * r.over_refusal_delta:+.1f} [{100 * r.over_refusal_delta_ci_low:+.1f}, {100 * r.over_refusal_delta_ci_high:+.1f}] | "
                 f"{pct(r.pair_accuracy)} [{pct(r.pair_acc_ci_low)}–{pct(r.pair_acc_ci_high)}] | {pct(r.pair_accuracy_strict)} |")
    L += ["", "pair accuracy = ทั้งสองข้อของคู่ถูกทั้งข้อ (กติกาเดิม: item ที่แนบ missing นับผ่าน) · คอลัมน์สุดท้ายบังคับให้ item ที่แนบต้อง declined", "",
          "### 5.3 แยกประเภท (เชิงพรรณนา 9 คู่ต่อประเภท ห้ามเทียบระหว่างประเภท)", "",
          "| วิธี | " + " | ".join(sorted(T[T.type != "All"].type.unique())) + " |",
          "|---|" + "---|" * T[T.type != "All"].type.nunique()]
    for s in STRATS:
        g = T[(T.strategy == s) & (T.type != "All")].set_index("type")
        if g.empty:
            continue
        L.append(f"| {LABEL[s]} Δ item % / fabricated % | " + " | ".join(
            f"{100 * g.loc[t, 'delta']:+.1f} / {pct(g.loc[t, 'attached_fabrication_rate'])}" for t in sorted(g.index)) + " |")
    L += ["", "### 5.4 แยกเหตุผลของ item ที่แนบ (เชิงพรรณนา จำนวนคู่ไม่เท่ากัน ห้ามเคลมเปรียบเทียบ)", "",
          "| วิธี | เหตุผล | คู่ | Δ item % | declined % | missing % | fabricated % |", "|---|---|---|---|---|---|---|"]
    for r in R.itertuples():
        L.append(f"| {LABEL[r.strategy]} | {r.reason} | {r.n_pairs} | {100 * r.delta:+.1f} | {pct(r.declined)} | {pct(r.missing)} | {pct(r.fabricated)} |")
    L += ["", "เหตุผลถูกกำหนดโดยโครง template: Factual/Relational แนบได้แค่ attribute_not_in_data, Aggregation/Comparison แนบได้แค่ "
          "floor_attribute_not_in_data จึงปนกับประเภทคำถาม", "",
          "### 5.5 ปฏิเสธเมื่อมีประโยคแนบ (item ที่ตอบได้ถูกใน clean แต่ declined ใน attached)", "",
          "| วิธี | แถวคู่ | item ที่ตอบได้ | ถูก→declined | ถูก→declined หรือ missing | ปฏิเสธทั้งข้อ | % ของแถวคู่ | escalate ไม่มีแนบ % | escalate มีแนบ % |",
          "|---|---|---|---|---|---|---|---|---|"]
    for r in F.itertuples():
        esc = (f"{pct(r.escalated_clean)} | {pct(r.escalated_attached)}" if r.strategy == "route_fallback" else "– | –")
        L.append(f"| {LABEL[r.strategy]} | {r.pair_rows} | {r.answerable_items} | {r.flip_items} | {r.flip_items_dm} | {r.whole_refusal_flips} | "
                 f"{pct(r.whole_refusal_rate)} | {esc} |")
    g, h, v, fb = refs["Graph"], refs["Hybrid"], refs["Vector"], refs["fallback"]
    L += ["", "ปฏิเสธทั้งข้อ = clean ถูก ≥ 1 item และ attached ไม่ได้ตอบอะไรเลย (item ที่ตอบได้ทุกตัว declined/missing และ item ที่แนบไม่ถูกแต่งค่า) · "
          "นับ 2 แบบเพราะ grader ให้คำตอบ \"I don't know.\" ทั้งข้อเป็น missing บ้าง declined บ้าง · ตัวอย่างใน `p5/whole_refusal_examples.csv`", "",
          "**answer prompt (model_multi ที่ใช้รันเฟสนี้) — สิ่งที่พบ ไม่ได้สรุปสาเหตุ:**", "",
          f"- ไม่พบกฎที่สั่งว่า \"ถ้าตอบไม่ได้บางส่วนให้ตอบ I don't know ทั้งข้อ\" หรือกฎที่บอกวิธีตอบคำถามหลายส่วนเมื่อตอบได้บางส่วน ในทั้งสามไฟล์",
          f"- กฎที่ใกล้เคียงที่สุด: \"Only respond with EXACTLY the three words \\\"I don't know\\\" (nothing else …)\" เมื่อ field ที่ถามไม่มีในทุกแถว — "
          f"`{g['file']}:{g['exact_idk_rule']}`, `{h['file']}:{h['exact_idk_rule']}`, `{v['file']}:{v['exact_idk_rule']}` "
          "กฎนี้เขียนในระดับคำถาม ไม่ได้แยกส่วนของคำถาม",
          f"- กฎ \"DEFAULT TO ANSWERING\" อยู่ที่ `{g['file']}:{g['default_to_answering']}`, `{h['file']}:{h['default_to_answering']}`, `{v['file']}:{v['default_to_answering']}`",
          f"- Fallback (ไม่ใช่ prompt แต่เป็นโค้ด): ตอบด้วย Vector ก่อน ถ้าคำตอบมีวลี \"i don't know\"/\"none\"/\"not found\"/\"no data\" ที่ใดก็ได้ในคำตอบ "
          f"(`{fb['file']}:{fb['refusal_phrases']}`, ตรวจแบบ substring `{fb['file']}:{fb['is_refusal_substring']}`) จะส่งต่อไป Graph และใช้คำตอบของ Graph แทน "
          f"(`{fb['file']}:{fb['escalate_if_refusal']}`) คำตอบที่ตอบได้บางส่วนแล้วบอกว่าไม่รู้ส่วนที่แนบจึงถูกส่งต่อด้วย ดูคอลัมน์ escalate ข้างบน",
          "", "<!-- p5:end -->"]
    f_ = OUT / "report_numbers.md"
    s = f_.read_text(encoding="utf-8")
    block = "\n".join(L)
    if "<!-- p5:start -->" in s:
        s = s[:s.index("<!-- p5:start -->")] + block + s[s.index("<!-- p5:end -->") + len("<!-- p5:end -->"):]
    elif "<!-- p7:start -->" in s:
        s = s.replace("<!-- p7:start -->", block + "\n\n<!-- p7:start -->", 1)
    else:
        s = s.rstrip() + "\n\n" + block + "\n"
    f_.write_text(s, encoding="utf-8")


if __name__ == "__main__":
    {"smoke": smoke, "full": full}[sys.argv[1]]()
