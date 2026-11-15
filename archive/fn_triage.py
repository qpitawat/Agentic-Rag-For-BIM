"""Classify FN (false-negative) cases from graph_cache_test.py eval runs into why they
failed, since each cause needs a different fix: A = grading is too strict (system is
fine), B = answer step wrongly refused despite having the data, C = Cypher itself
didn't fetch the right data. Read-only against the .xlsx eval reports.
"""
import re
import sys
from collections import defaultdict

import pandas as pd

RUN_FILES = [
    "Results/graph_cache_test_20260715_105246.xlsx",
    "Results/graph_cache_test_20260721_113216.xlsx",
    "Results/graph_cache_test_20260721_130303.xlsx",
]
OUTPUT_CSV = "Results/fn_triage.csv"

REFUSAL_PHRASES = ["i don't know", "none", "not found", "no data"]


def split_claims(expected_claims: str) -> list[str]:
    if not isinstance(expected_claims, str) or not expected_claims.strip():
        return []
    parts = re.split(r"[,\n]", expected_claims)
    return [p.strip() for p in parts if p.strip()]


def claim_present(claim: str, text_lower: str) -> bool:
    """Loose substring match, with a yes/no <-> True/False equivalence so boolean
    Cypher results (e.g. a "does X exist" question returning {'...': True}) count as
    satisfying a "Yes"/"No" claim even though the literal word never appears."""
    claim_lower = claim.lower()
    if claim_lower in text_lower:
        return True
    if claim_lower == "yes" and "true" in text_lower:
        return True
    if claim_lower == "no" and "false" in text_lower:
        return True
    return False


def is_refusal(agent_answer: str) -> bool:
    ans = agent_answer.lower() if isinstance(agent_answer, str) else ""
    return any(p in ans for p in REFUSAL_PHRASES)


def classify(row: pd.Series) -> tuple[str, str]:
    if bool(row.get("Must Reject", False)):
        return "REVIEW", "Must Reject row unexpectedly has FN > 0 — check grading logic itself."

    graph_result = row["Graph Result"] if isinstance(row["Graph Result"], str) else ""
    agent_answer = row["Agent Answer"] if isinstance(row["Agent Answer"], str) else ""
    exec_error = row["Exec Error"]
    row_count = row["Row Count"]
    claims = split_claims(row["Expected Claims"])

    graph_lower = graph_result.lower()
    answer_lower = agent_answer.lower()

    has_error = isinstance(exec_error, str) and exec_error.strip() != ""
    empty_result = (not graph_result) or row_count == 0 or has_error

    claims_in_graph = [c for c in claims if claim_present(c, graph_lower)]
    claims_in_answer = [c for c in claims if claim_present(c, answer_lower)]
    any_claim_grounded = len(claims_in_graph) > 0

    if empty_result or not any_claim_grounded:
        reason = []
        if has_error:
            reason.append(f"Exec Error: {exec_error!r}")
        if row_count == 0 or not graph_result:
            reason.append("Graph Result is empty / Row Count == 0")
        if not any_claim_grounded and not empty_result:
            reason.append(f"none of expected claims {claims} found in Graph Result")
        return "C", "; ".join(reason) if reason else "Cypher returned no usable data."

    # Expected data IS present in Graph Result from here on.
    if is_refusal(agent_answer):
        matched = ", ".join(claims_in_graph)
        return "B", f"Graph Result contains expected data ({matched}) but Agent Answer refused: {agent_answer!r}"

    if claims_in_answer:
        matched = ", ".join(claims_in_answer)
        return "A", f"Agent Answer conveys the expected data ({matched}); FN is a grading/expected-claims artifact."

    return "REVIEW", (
        f"Graph Result grounds {claims_in_graph} but Agent Answer ({agent_answer!r}) "
        f"neither refuses nor states the expected claims {claims} — possible wrong-value answer."
    )


def run_sanity_checks(df: pd.DataFrame):
    checks = {"M-012": "A", "M-020": "B"}
    for qid, expected_label in checks.items():
        match = df[df["Query ID"] == qid]
        if match.empty:
            continue
        got = match.iloc[0]["label"]
        status = "OK" if got == expected_label else "MISMATCH"
        print(f"  sanity check {qid}: expected {expected_label}, got {got}  [{status}]")
        if got != expected_label:
            print(f"    reason: {match.iloc[0]['short_reason']}")


def main():
    all_rows = []
    for path in RUN_FILES:
        df = pd.read_excel(path, sheet_name="Results")
        cached = df[df["Mode"] == "cached"]
        fn_rows = cached[cached["FN"] > 0]
        for _, row in fn_rows.iterrows():
            label, reason = classify(row)
            all_rows.append({
                "run_file": path,
                "Query ID": row["Query ID"],
                "Category": row["Category"],
                "Sub Category": row["Sub Category"],
                "label": label,
                "Query": row["Query"],
                "Expected Claims": row["Expected Claims"],
                "Agent Answer": row["Agent Answer"],
                "Row Count": row["Row Count"],
                "short_reason": reason,
            })

    result_df = pd.DataFrame(all_rows)
    result_df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")

    print("=" * 70)
    print("Sanity checks (against the two known examples)")
    run_sanity_checks(result_df)

    print("\n" + "=" * 70)
    print(f"FN TRIAGE SUMMARY ({len(result_df)} FN rows across {len(RUN_FILES)} runs)")
    print("=" * 70)

    print("\nOverall label counts:")
    print(result_df["label"].value_counts().to_string())

    print("\nLabel counts by Category:")
    print(result_df.groupby(["Category", "label"]).size().unstack(fill_value=0).to_string())

    print("\n" + "-" * 70)
    n_runs = len(RUN_FILES)
    by_qid = defaultdict(list)
    for _, r in result_df.iterrows():
        by_qid[r["Query ID"]].append((r["run_file"], r["label"]))

    deterministic = {qid: entries for qid, entries in by_qid.items() if len(entries) == n_runs}
    print(f"\nQuery IDs that are FN in ALL {n_runs} runs (deterministic failures): {len(deterministic)}")
    for qid, entries in sorted(deterministic.items()):
        labels = [lbl for _, lbl in entries]
        tag = " (stable)" if len(set(labels)) == 1 else " (UNSTABLE LABEL)"
        print(f"  {qid}: {labels}{tag}")

    print("\n" + "-" * 70)
    unstable = {qid: entries for qid, entries in by_qid.items() if len({lbl for _, lbl in entries}) > 1}
    print(f"\nQuery IDs whose label flips across runs: {len(unstable)}")
    for qid, entries in sorted(unstable.items()):
        detail = ", ".join(f"{run.split('/')[-1]}={lbl}" for run, lbl in entries)
        print(f"  {qid}: {detail}")

    print("\n" + "=" * 70)
    print(f"Wrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
