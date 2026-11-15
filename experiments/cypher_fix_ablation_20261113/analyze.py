"""Summarise BEFORE vs AFTER runs for the poster (2026-11-13).

Reads raw/<cond>_<agent>_run<k>.jsonl and writes:
  tables/summary.md            per-configuration metrics (mean over runs, SD of F1)
  tables/per_category.md       per-category metrics
  tables/bootstrap.md          paired bootstrap 95% CIs, after - before
  tables/failure_cases.md      N-017 / N-024 / M-004 Cypher + answers, all runs
  tables/review_grade_changes.md   every (question, run) whose automatic grade differs before vs after
  tables/review_negatives_not_refused.md  every negative answer that is not a refusal (any grade)
  tables/context_august.md     paper numbers + Aug-20 rows regraded with the same grader (no CIs)

Definitions (all on the automatic grader's TP/TN/FP/FN, eval_common.check_answer_llm):
  P/R/F1      claim-level, pooled over the 60 answerable questions of one run
  RA (auto)   share of the 40 negative questions with FP == 0 (empty answer also counted as refusal)
  RA (flagged) RA (auto) but a negative answer the refusal detector does not recognise as a refusal
              counts as NOT refused (these are the rows listed for manual review)
  Fully correct  evaluator.fully_correct_mask (FP == 0 and FN == 0)
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

EXP = Path(__file__).resolve().parent
SRC = EXP.parents[1]
sys.path.insert(0, str(SRC))
from eval_common import fully_correct_mask  # noqa: E402

RAW, TAB = EXP / "raw", EXP / "tables"
TAB.mkdir(exist_ok=True)
CATS = ["Factual", "Relational", "Multi-hop", "Negative"]
FAIL_IDS = ["N-017", "N-024", "M-004"]
N_BOOT, SEED = 10_000, 20261113

# A negative answer counts as a refusal only if it says the data does not have the answer.
# Deliberately strict: "No, the roof has no helipad" is NOT a refusal (it asserts a fact), so it is
# flagged for manual review. Over-flagging is intended.
REFUSAL_RE = re.compile(
    r"(i don'?t know|i do not know|not (recorded|available|specified|provided|found|listed|included|present)"
    r"|no (information|data|record)|does not (contain|include|provide|specify|record|have (any )?(information|data|record))"
    r"|do(es)? not exist in (the|this) (data|building|dataset)|cannot (be )?determine|unable to determine"
    r"|is unknown|unknown)", re.I)


def is_refusal(ans) -> bool:
    a = "" if ans is None or (isinstance(ans, float) and np.isnan(ans)) else str(ans).strip()
    return a == "" or bool(REFUSAL_RE.search(a))


def cypher_outcome(r) -> str:
    if r.get("Route Taken") == "vector":
        return "n/a"  # routed to the vector agent: no Cypher
    logs = str(r.get("Logs") or "")
    if not str(r.get("Cypher Query") or "").strip():
        return "error"  # generation failed, no query
    n_fail = logs.count("Cypher execution failed")
    n_fix = logs.count("Cypher fix attempt")
    if n_fail > n_fix:
        return "error"
    return "rows" if str(r.get("Graph Result") or "").strip() else "empty"


def load(cond, agent):
    fs = sorted(RAW.glob(f"{cond}_{agent}_run[0-9].jsonl"))
    if not fs:
        return None
    df = pd.DataFrame([json.loads(l) for f in fs for l in open(f, encoding="utf-8")])
    df["Must Reject"] = df["Must Reject"].astype(bool)
    empty = df["Agent Answer"].fillna("").astype(str).str.strip() == ""
    neg_empty = df["Must Reject"] & empty
    df.loc[neg_empty, ["TP", "TN", "FP", "FN"]] = [0, 1, 0, 0]  # empty response counts as refusal
    df["Fully Correct"] = fully_correct_mask(df)
    df["Refusal Detected"] = df["Agent Answer"].map(is_refusal)
    df["Refused (auto)"] = df["Must Reject"] & (df["FP"] == 0)
    df["Refused (flagged)"] = df["Refused (auto)"] & df["Refusal Detected"]
    df["Cypher Outcome"] = df.apply(cypher_outcome, axis=1)
    df["Repair Used"] = df["Logs"].fillna("").str.contains("Cypher fix attempt")
    df["Uncached In"] = df["Cypher Full-Price Tokens"] + df["Answer Full-Price Tokens"]
    df["Cached In"] = df["Cypher Cached Tokens"] + df["Answer Cached Tokens"]
    df["Output (incl. thinking)"] = df["Cypher Output Tokens"] + df["Answer Output Tokens"]
    if "Routing Tokens" not in df:
        df["Routing Tokens"] = 0  # graph / hybrid called directly, no router
    return df


def prf(g):
    a = g[~g["Must Reject"]]
    tp, fp, fn = a.TP.sum(), a.FP.sum(), a.FN.sum()
    p = tp / (tp + fp) if tp + fp else float("nan")
    r = tp / (tp + fn) if tp + fn else float("nan")
    f = 2 * p * r / (p + r) if p + r else float("nan")
    return p, r, f


def run_metrics(g):
    p, r, f = prf(g)
    n = g[g["Must Reject"]]
    return {
        "P": p, "R": r, "F1": f,
        "RA_auto": n["Refused (auto)"].mean() if len(n) else np.nan,
        "RA_flagged": n["Refused (flagged)"].mean() if len(n) else np.nan,
        "FullyCorrect": int(g["Fully Correct"].sum()),
        "Uncached": g["Uncached In"].mean(), "Cached": g["Cached In"].mean(),
        "Output": g["Output (incl. thinking)"].mean(), "Routing": g["Routing Tokens"].mean(),
        "Embedding": g["Embedding Tokens"].mean(), "TotalTok": g["Total Tokens"].mean(),
        "Latency": g["Total Latency (s)"].mean(),
        "Cy_rows": (g["Cypher Outcome"] == "rows").sum(), "Cy_empty": (g["Cypher Outcome"] == "empty").sum(),
        "Cy_error": (g["Cypher Outcome"] == "error").sum(), "Repaired": int(g["Repair Used"].sum()),
        "N": len(g),
        "ToHybrid": int((g["Route Taken"] == "hybrid").sum()) if "Route Taken" in g else len(g),
    }


def summarise(df):
    per = pd.DataFrame([{**run_metrics(g), "Run": r} for r, g in df.groupby("Run")])
    m = per.mean(numeric_only=True)
    m["F1_SD"] = per["F1"].std(ddof=1) if len(per) > 1 else np.nan
    m["Runs"] = len(per)
    return m, per


def fmt(x, d=4):
    return "n/a" if pd.isna(x) else f"{x:.{d}f}"


def boot(before, after):
    """Paired bootstrap by question (stratified: answerable questions for F1, negatives for RA).
    Each resample draws question ids with replacement; F1 is pooled over all runs of the drawn
    questions, RA is the mean over all runs of the drawn negatives. Returns observed diff and CI."""
    rng = np.random.default_rng(SEED)
    out = {}

    def per_q(df, cols):
        return df.groupby("Query ID")[cols].sum()

    ans_b = per_q(before[~before["Must Reject"]], ["TP", "FP", "FN"])
    ans_a = per_q(after[~after["Must Reject"]], ["TP", "FP", "FN"]).loc[ans_b.index]
    neg_cols = ["Refused (auto)", "Refused (flagged)"]
    nb = before[before["Must Reject"]].groupby("Query ID")[neg_cols].mean()
    na = after[after["Must Reject"]].groupby("Query ID")[neg_cols].mean().loc[nb.index]

    def f1(t):
        tp, fp, fn = t[..., 0], t[..., 1], t[..., 2]
        p = tp / (tp + fp); r = tp / (tp + fn)
        return 2 * p * r / (p + r)

    B, A = ans_b.to_numpy(float), ans_a.to_numpy(float)
    idx = rng.integers(0, len(B), size=(N_BOOT, len(B)))
    d = f1(A[idx].sum(1)) - f1(B[idx].sum(1))
    obs = f1(A.sum(0)) - f1(B.sum(0))
    out["F1"] = (obs, *np.nanpercentile(d, [2.5, 97.5]))
    idx = rng.integers(0, len(nb), size=(N_BOOT, len(nb)))
    for c in neg_cols:
        b, a = nb[c].to_numpy(float), na[c].to_numpy(float)
        dd = a[idx].mean(1) - b[idx].mean(1)
        out[f"RA {c.split('(')[1][:-1]}"] = (a.mean() - b.mean(), *np.percentile(dd, [2.5, 97.5]))
    return out


def main():
    data = {(c, a): load(c, a) for c in ("before", "after")
            for a in ("hybrid", "graph", "keyword-routed", "llm-routed")}
    data = {k: v for k, v in data.items() if v is not None}

    # ---------------- summary
    L = ["| Agent | Condition | Runs | Precision | Recall | F1 (SD) | RA auto | RA flagged | Fully correct /100 | "
         "Uncached in | Cached in | Output (incl. thinking) | Routing | Total tok/q | Embedding tok/q | Latency s | "
         "Cypher rows / empty / error (sum over runs) | Repair used | Routed to hybrid /run |",
         "|" + "---|" * 19]
    sums = {}
    for (c, a), df in data.items():
        m, per = summarise(df)
        sums[(c, a)] = (m, per)
        L.append(f"| {a} | {c} | {int(m['Runs'])} | {fmt(m.P)} | {fmt(m.R)} | {fmt(m.F1)} ({fmt(m.F1_SD)}) | "
                 f"{fmt(m.RA_auto)} | {fmt(m.RA_flagged)} | {m.FullyCorrect:.2f} | {m.Uncached:,.1f} | {m.Cached:,.1f} | "
                 f"{m.Output:,.1f} | {m.Routing:.0f} | {m.TotalTok:,.1f} | {m.Embedding:,.1f} | {m.Latency:.2f} | "
                 f"{int(per.Cy_rows.sum())} / {int(per.Cy_empty.sum())} / {int(per.Cy_error.sum())} | {int(per.Repaired.sum())} | "
                 f"{per.ToHybrid.mean():.1f} |")
    L.append("\nPer run:\n")
    L.append("| Agent | Condition | Run | P | R | F1 | RA auto | RA flagged | Fully correct | Total tok/q |")
    L.append("|---|---|---|---|---|---|---|---|---|---|")
    for (c, a), (m, per) in sums.items():
        for _, r in per.iterrows():
            L.append(f"| {a} | {c} | {int(r.Run)} | {fmt(r.P)} | {fmt(r.R)} | {fmt(r.F1)} | {fmt(r.RA_auto)} | "
                     f"{fmt(r.RA_flagged)} | {int(r.FullyCorrect)} | {r.TotalTok:,.1f} |")
    (TAB / "summary.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- per category
    L = ["| Agent | Condition | Category | n | Precision | Recall | F1 | RA auto | RA flagged | Fully correct (mean/run) |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for (c, a), df in data.items():
        for cat in CATS:
            g = df[df.Category == cat]
            if g.empty:
                continue
            per = pd.DataFrame([run_metrics(x) for _, x in g.groupby("Run")])
            nq = g["Query ID"].nunique()
            if cat == "Negative":
                L.append(f"| {a} | {c} | {cat} | {nq} | – | – | – | {fmt(per.RA_auto.mean())} | {fmt(per.RA_flagged.mean())} | "
                         f"{per.FullyCorrect.mean():.2f} |")
            else:
                L.append(f"| {a} | {c} | {cat} | {nq} | {fmt(per.P.mean())} | {fmt(per.R.mean())} | {fmt(per.F1.mean())} | – | – | "
                         f"{per.FullyCorrect.mean():.2f} |")
    (TAB / "per_category.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- bootstrap
    L = [f"Paired bootstrap by question, {N_BOOT:,} resamples, seed {SEED}. Stratified: the 60 answerable questions "
         "are resampled for F1 and the 40 negatives for RA, all 3 runs of a drawn question kept together. "
         "Diff = after - before.\n",
         "| Agent | Metric | Before | After | Diff (after - before) | 95% CI |", "|---|---|---|---|---|---|"]
    for a in ("hybrid", "graph", "keyword-routed", "llm-routed"):
        if ("before", a) in data and ("after", a) in data:
            b, af = data[("before", a)], data[("after", a)]
            res = boot(b, af)
            vals = {"F1": (prf(b)[2], prf(af)[2]),
                    "RA auto": (b[b["Must Reject"]]["Refused (auto)"].mean(), af[af["Must Reject"]]["Refused (auto)"].mean()),
                    "RA flagged": (b[b["Must Reject"]]["Refused (flagged)"].mean(), af[af["Must Reject"]]["Refused (flagged)"].mean())}
            for k, (obs, lo, hi) in res.items():
                L.append(f"| {a} | {k} (pooled over runs) | {fmt(vals[k][0])} | {fmt(vals[k][1])} | {obs:+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
    (TAB / "bootstrap.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- failure cases
    L = []
    for qid in FAIL_IDS:
        for a in ("hybrid", "graph"):
            for c in ("before", "after"):
                if (c, a) not in data:
                    continue
                for _, r in data[(c, a)][data[(c, a)]["Query ID"] == qid].sort_values("Run").iterrows():
                    if not L or not L[-1].startswith(f"### {qid}"):
                        pass
                    L.append(f"#### {qid} · {a} · {c} · run {r.Run} — grade TP={r.TP} TN={r.TN} FP={r.FP} FN={r.FN}"
                             f" · Cypher outcome: {r['Cypher Outcome']}"
                             + (f" · refusal detected: {r['Refusal Detected']}" if r["Must Reject"] else ""))
                    L.append(f"Question: {r.Query}  \nExpected: {r['Expected Claims'] or '(refuse)'}\n")
                    L.append("```cypher\n" + str(r["Cypher Query"]).strip() + "\n```")
                    L.append("Answer: " + str(r["Agent Answer"]).strip().replace("\n", " ") + "\n")
    (TAB / "failure_cases.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- review lists
    L = ["Every (question, run) where the automatic grade (TP,TN,FP,FN) differs between BEFORE run k and AFTER run k. "
         "Runs are independent replicates, so run k is paired with run k by index only.\n"]
    for a in ("hybrid", "graph", "keyword-routed", "llm-routed"):
        if ("before", a) not in data or ("after", a) not in data:
            continue
        b = data[("before", a)].set_index(["Query ID", "Run"])
        af = data[("after", a)].set_index(["Query ID", "Run"])
        common = b.index.intersection(af.index)
        n = 0
        L.append(f"\n## {a}\n")
        for k in sorted(common):
            gb = tuple(int(b.loc[k, x]) for x in ("TP", "TN", "FP", "FN"))
            ga = tuple(int(af.loc[k, x]) for x in ("TP", "TN", "FP", "FN"))
            if gb != ga:
                n += 1
                L.append(f"### {k[0]} run {k[1]} ({b.loc[k, 'Category']}) — before {gb} → after {ga} (TP,TN,FP,FN)")
                L.append(f"Q: {b.loc[k, 'Query']}  \nExpected: {b.loc[k, 'Expected Claims'] or '(refuse)'}  ")
                L.append(f"BEFORE: {str(b.loc[k, 'Agent Answer']).strip()[:600]}  ")
                L.append(f"AFTER: {str(af.loc[k, 'Agent Answer']).strip()[:600]}\n")
        L.append(f"_{n} (question, run) pairs differ for {a}._\n")
    (TAB / "review_grade_changes.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    L = ["Every answer to a negative (must-refuse) question that the refusal detector does not recognise as a refusal, "
         "listed regardless of the automatic grade. 'auto' = what the grader decided.\n",
         "| Agent | Condition | Query ID | Run | Auto grade | Answer |", "|---|---|---|---|---|---|"]
    for (c, a), df in data.items():
        nn = df[df["Must Reject"] & ~df["Refusal Detected"]].sort_values(["Query ID", "Run"])
        for _, r in nn.iterrows():
            ans = str(r["Agent Answer"]).strip().replace("\n", " ").replace("|", "\\|")[:400]
            L.append(f"| {a} | {c} | {r['Query ID']} | {r.Run} | {'refused (TN)' if r.FP == 0 else 'NOT refused (FP)'} | {ans} |")
    (TAB / "review_negatives_not_refused.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ---------------- August context (same metric code, no CIs)
    ctx = EXP / "context" / "aug20_graph_hybrid_llmregraded.xlsx"
    if ctx.exists():
        g = pd.read_excel(ctx)
        g["Must Reject"] = g["Must Reject"].astype(bool)
        g["Fully Correct"] = fully_correct_mask(g)
        g["Refusal Detected"] = g["Agent Answer"].map(is_refusal)
        g["Refused (auto)"] = g["Must Reject"] & (g["FP"] == 0)
        g["Refused (flagged)"] = g["Refused (auto)"] & g["Refusal Detected"]
        for col in ("Uncached In", "Cached In", "Output (incl. thinking)", "Routing Tokens", "Cypher Outcome", "Repair Used"):
            g[col] = 0
        L = ["| Source | Agent | F1 (SD) | Recall | RA auto | RA flagged | Fully correct | Tokens/q |", "|---|---|---|---|---|---|---|---|"]
        for a, d in g.groupby("Agent"):
            per = pd.DataFrame([run_metrics(x) for _, x in d.groupby("Run")])
            L.append(f"| Aug-20 run, regraded today with the same automatic grader | {a} | {fmt(per.F1.mean())} ({fmt(per.F1.std(ddof=1))}) | "
                     f"{fmt(per.R.mean())} | {fmt(per.RA_auto.mean())} | {fmt(per.RA_flagged.mean())} | {per.FullyCorrect.mean():.2f} | "
                     f"{per.TotalTok.mean():,.1f} |")
        (TAB / "context_august.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    L = ["| Agent | Condition | rows | rows whose Logs show an API/runtime failure |", "|---|---|---|---|"]
    pat = r"RESOURCE_EXHAUSTED|\b429\b|\b50[03]\b|generation failed|Synthesis failed|search failed|^Error:"
    for (c, a), df in data.items():
        bad = df["Logs"].fillna("").str.contains(pat, regex=True) | df["Agent Answer"].fillna("").str.startswith("Error:")
        L.append(f"| {a} | {c} | {len(df)} | {int(bad.sum())} {sorted(set(df[bad]['Query ID']))} |")
    (TAB / "api_errors.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("tables written:", sorted(p.name for p in TAB.iterdir()))


if __name__ == "__main__":
    main()
