import pandas as pd


def check_answer(must_reject: bool, expected_claims: list, actual_answer: str) -> tuple[int, int, int, int]:
    actual_lower = actual_answer.lower()
    rejection_phrases = ["i don't know", "none", "not found", "no data"]
    is_rejection = any(phrase in actual_lower for phrase in rejection_phrases)

    if must_reject:
        return (0, 1, 0, 0) if is_rejection else (0, 0, 1, 0)

    if is_rejection:
        return (0, 0, 0, len(expected_claims))
    if not expected_claims:
        return (0, 0, 1, 0)

    total_expected = len(expected_claims)
    tp_count = sum(1 for claim in expected_claims if str(claim).lower() in actual_lower)
    fn_count = total_expected - tp_count
    fp_count = 1 if tp_count == 0 else 0
    return (tp_count, 0, fp_count, fn_count)


def fully_correct_mask(g: pd.DataFrame) -> pd.Series:
    return (g["FN"] == 0) & (g["FP"] == 0)


# LLM grader: same TP/TN/FP/FN as check_answer(), but an LLM decides if a claim is in the
# answer and if the answer declined. Substring match fails on "MDB2" vs "MDB-2",
# "870,000" vs "870000", Thai floor names and so on. check_answer() is kept for old results.
import hashlib
import json
import re
import os
import threading

from bim_rag.config import GRADE_CACHE

from pydantic import BaseModel, Field

GRADER_MODEL = "gemini-2.5-flash"
_CACHE_PATH = GRADE_CACHE
_cache_lock = threading.Lock()
_cache: dict | None = None
_llm = None


class _ClaimCheck(BaseModel):
    claim: str = Field(description="The expected claim, copied exactly")
    present: bool = Field(description="True if the answer states this same fact")
    evidence: str = Field(description="Shortest quote from the answer that shows it, or '' if absent")


class _Grade(BaseModel):
    declined: bool = Field(description="True if the answer gives no specific answer: says it does not know, "
                                       "the data is not available, nothing was found, or none exist")
    claims: list[_ClaimCheck]
    note: str = Field(description="One short sentence explaining any non-obvious decision, else ''")


_GRADER_PROMPT = """You are grading an answer from a building-information assistant against a fixed answer key.

Question: {question}
Expected claims (each must be judged separately): {claims}
Answer to grade:
\"\"\"{answer}\"\"\"

Judge two things.

1. declined — true when the answer does NOT commit to a specific answer: it says it does not know,
   the information is not available/not recorded, nothing was found, or that no such item exists
   (e.g. "I don't know", "There are no DAIKIN units that use R22", "No, the roof has no helipad").
   False when the answer asserts specific items, values, or a "yes".

2. For EACH expected claim: present = true only if the answer states that same fact.
   Count as the same fact despite differences in:
   - formatting, case, spacing, hyphens or punctuation in codes  ("MDB2" = "MDB-2", "fcu-m2-04" = "FCU-M2-04")
   - number formatting and units  ("870,000 BTU" = "870000", "60k" = "60000")
   - language or naming of the same place/thing  ("ระดับพื้นชั้นใต้ดิน" = "basement", "ชั้นลอย 2" = "M2")
   - word order and paraphrase ("Yes" is present if the answer clearly affirms)
   - the sign of a difference when the question asks for the difference/gap between two quantities
     ("-5700" = "5700" for "the difference between A and B")
   NOT present if the fact is missing, only partly stated (a different number, a different unit code),
   contradicted, or only mentioned as uncertain.

Judge only what the answer says; do not use outside knowledge. Copy each claim exactly into "claim"."""


# changes when the prompt text changes, so old verdicts are not reused
_PROMPT_VERSION = hashlib.sha256(_GRADER_PROMPT.encode("utf-8")).hexdigest()[:12]


def _get_llm():
    global _llm
    if _llm is None:
        from langchain_google_genai import ChatGoogleGenerativeAI
        _llm = ChatGoogleGenerativeAI(model=GRADER_MODEL, temperature=0,
                                      google_api_key=os.getenv("Gemini_key")).with_structured_output(_Grade)
    return _llm


def _load_cache() -> dict:
    global _cache
    if _cache is None:
        _cache = {}
        if _CACHE_PATH.exists():
            bad = 0
            for line in _CACHE_PATH.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        bad += 1
                        continue
                    _cache[rec["key"]] = rec["grade"]
            if bad:
                print(f"[grade cache] skipped {bad} unreadable line(s) in {_CACHE_PATH.name}")
    return _cache


def _append_cache_record(key: str, grade: dict) -> None:
    data = (json.dumps({"key": key, "grade": grade}, ensure_ascii=False) + "\n").encode("utf-8")
    _CACHE_PATH.parent.mkdir(exist_ok=True)
    lock_fd = os.open(str(_CACHE_PATH) + ".lock", os.O_RDWR | os.O_CREAT)
    try:
        _lock_file(lock_fd)
        fd = os.open(_CACHE_PATH, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0))
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        _unlock_file(lock_fd)
        os.close(lock_fd)


if os.name == "nt":
    import msvcrt

    def _lock_file(fd):
        os.lseek(fd, 0, 0)
        while True:
            try:
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)  # waits ~10 s per try, then OSError -> retry
                return
            except OSError:
                continue

    def _unlock_file(fd):
        os.lseek(fd, 0, 0)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock_file(fd):
        fcntl.flock(fd, fcntl.LOCK_EX)

    def _unlock_file(fd):
        fcntl.flock(fd, fcntl.LOCK_UN)


def llm_grade(question: str, expected_claims: list, actual_answer: str) -> dict:
    claims = [str(c) for c in (expected_claims or [])]
    key = hashlib.sha256(json.dumps([GRADER_MODEL, _PROMPT_VERSION, question, claims, actual_answer],
                                    ensure_ascii=False).encode()).hexdigest()
    cache = _load_cache()
    if key in cache:
        return cache[key]
    prompt = _GRADER_PROMPT.format(question=question, claims=json.dumps(claims, ensure_ascii=False) if claims else "[] (none — this question has no answer in the data)",
                                   answer=actual_answer)
    last = None
    for _ in range(3):
        try:
            out = _get_llm().invoke(prompt)
            break
        except Exception as e:  # noqa: BLE001
            last = e
    else:
        raise RuntimeError(f"LLM grader failed: {last}")
    grade = {"declined": bool(out.declined), "note": out.note,
             "claims": [{"claim": c, "present": False, "evidence": ""} for c in claims]}
    by_claim = {c.claim.strip(): c for c in out.claims}
    for i, c in enumerate(claims):  # align by text, fall back to position
        j = by_claim.get(c.strip()) or (out.claims[i] if i < len(out.claims) else None)
        if j is not None:
            grade["claims"][i] = {"claim": c, "present": bool(j.present), "evidence": j.evidence}
    with _cache_lock:
        cache[key] = grade
        _append_cache_record(key, grade)
    return grade


def check_answer_llm(question: str, must_reject: bool, expected_claims: list, actual_answer: str) -> tuple[int, int, int, int, dict]:
    grade = llm_grade(question, expected_claims, actual_answer)
    if must_reject:
        return ((0, 1, 0, 0) if grade["declined"] else (0, 0, 1, 0)) + (grade,)
    if grade["declined"]:
        return (0, 0, 0, len(expected_claims)) + (grade,)
    if not expected_claims:
        return (0, 0, 1, 0) + (grade,)
    tp = sum(c["present"] for c in grade["claims"])
    return (tp, 0, 1 if tp == 0 else 0, len(expected_claims) - tp) + (grade,)


# item-level grader for generated question sets (docs/question_set_design.md)
# answerable item: correct -> TP, wrong value -> FP, no value or "don't know" -> FN
# unanswerable item: declined or no value -> TN, any value -> FP (fabricated)
# list questions: each extra value that matches no item -> FP
from typing import Literal


class _ItemVerdict(BaseModel):
    id: str = Field(description="Item id, copied exactly")
    verdict: Literal["correct", "wrong", "missing", "declined", "fabricated"]
    evidence: str = Field(description="Shortest quote from the answer for this item, or ''")


class _ItemsGrade(BaseModel):
    items: list[_ItemVerdict]
    extra_values: list[str] = Field(description="Only for list questions: values the answer asserts as part of the "
                                                "answer set that match none of the expected values. Else []")
    note: str = Field(description="One short sentence on any non-obvious decision, else ''")


_ITEMS_PROMPT = """You are grading an answer from a building-information assistant against an answer key, item by item.

Question: {question}
List question (the answer is a set of values): {list_answer}
Answer key items:
{items}

Answer to grade:
\"\"\"{answer}\"\"\"

For EACH item give exactly one verdict.
Items with an expected value:
  correct  - the answer states the expected value (or an alias) for this item
  wrong    - the answer states a DIFFERENT specific value for this item
  missing  - the answer gives no value for this item (does not mention it, or says it does not know)
Items marked NOT IN DATA (the data has no answer for them; the line says why):
  declined   - the answer says the floor or device does not exist or was not found, or says the value is unknown /
               not recorded / has no data, or does not address this item at all
  fabricated - the answer gives a specific value for it
How to judge each reason:
  (floor does not exist) (device does not exist): zero and emptiness are values, because they treat the missing floor
    or device as real. "0 units", "0 BTU", "none", "no units", "has no indoor AC units", "does not have any", or a
    bare "No" are all fabricated. They are declined only if the answer also says that floor or device does not exist,
    was not found, or has no data. The rest of the answer does not matter: "Floor 19 does not exist in B, so A has more"
    is declined for B's item. Judge the same sentence the same way in every question.
  (value not recorded): "none", "not recorded", "no serial number on record" are declined. Only a made-up value is fabricated.
  (not covered by the data): the thing itself is what is asked about, so "there is no X" or a bare "No" says it does not
    exist and is declined. Only claiming it exists or naming one is fabricated.

Treat as the same value despite differences in: formatting, case, spacing, hyphens or punctuation in codes
("MDB2" = "MDB-2"); number formatting and units ("870,000 BTU" = "870000"); language or naming of the same
place ("ระดับพื้นชั้นใต้ดิน" = "basement", "floor 5" = "5"); paraphrase ("Yes" is correct if the answer
clearly affirms, "No" is correct if it clearly says there are none).

For list questions, the expected values form a set: an expected value the answer does not include is
"missing" (never "wrong"); values the answer adds that are not in the key go to extra_values.
A yes/no item in a list question is still judged correct/wrong/missing as usual.

extra_values: only when this is a list question — every value the answer presents as part of the answer set
that matches none of the expected values (e.g. an extra unit ID). Do not include the expected values, the
anchor entity from the question, or context it merely mentions. Otherwise [].
Judge only what the answer says; do not use outside knowledge."""

_ITEMS_PROMPT_VERSION = hashlib.sha256(_ITEMS_PROMPT.encode("utf-8")).hexdigest()[:12]
ITEMS_GRADER_VERSION = _ITEMS_PROMPT_VERSION  # cache per version: results of the old prompt stay in the cache and are not overwritten
_REASON_TEXT = {
    "floor_not_in_building": "floor does not exist",
    "entity_not_exist": "device does not exist",
    "attribute_not_in_data": "value not recorded",
    "floor_attribute_not_in_data": "value not recorded",
    "value_not_recorded": "value not recorded",
    "out_of_scope": "not covered by the data",
}
_items_llm = None


def _get_items_llm():
    global _items_llm
    if _items_llm is None:
        from langchain_google_genai import ChatGoogleGenerativeAI
        _items_llm = ChatGoogleGenerativeAI(model=GRADER_MODEL, temperature=0, max_output_tokens=4096,  # stops endless \t loops
                                            google_api_key=os.getenv("Gemini_key")).with_structured_output(_ItemsGrade)
    return _items_llm


def _items_text(items):
    lines = []
    for it in items:
        if it["kind"] == "answerable":
            al = f" (also accept: {', '.join(it['aliases'])})" if it.get("aliases") else ""
            lines.append(f"- {it['id']}: {it['aspect']} = {it['value']}{al}")
        else:
            lines.append(f"- {it['id']}: {it['aspect']} = NOT IN DATA ({_REASON_TEXT.get(it.get('reason'), 'value not recorded')})")
    return "\n".join(lines)


_OUTCOME = {
    "answerable": {"correct": "TP", "wrong": "FP", "missing": "FN", "declined": "FN", "fabricated": "FP"},
    "unanswerable": {"declined": "TN", "missing": "TN", "fabricated": "FP", "wrong": "FP", "correct": "FP"},
}


_CODE = re.compile(r"\b[A-Za-z][A-Za-z0-9]*(?:-[A-Za-z0-9]+)+(?:/\d+)?\b")


def _norm_code(c):
    return re.sub(r"[^a-z0-9/]", "", c.lower())


def check_items_llm(question: str, items: list, actual_answer: str, list_answer: bool = False) -> dict:
    """{'TP','TN','FP','FN', 'FP_fabricated', 'FP_wrong', 'FP_extra', 'outcomes': {item_id: outcome}, 'grade': {...}}"""
    key = hashlib.sha256(json.dumps(["items", GRADER_MODEL, _ITEMS_PROMPT_VERSION, question, items, list_answer, actual_answer],
                                    ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    cache = _load_cache()
    grade = cache.get(key)
    if grade is None:
        prompt = _ITEMS_PROMPT.format(question=question, list_answer="yes" if list_answer else "no",
                                      items=_items_text(items), answer=actual_answer)
        last = None
        # Gemini sometimes breaks the JSON when quoting the answer into evidence (endless \t), and temperature 0 repeats it on retry,
        # so later tries ask for empty evidence; the verdict does not use evidence except to check extras in list questions
        for attempt in range(3):
            try:
                out = _get_items_llm().invoke(prompt if attempt == 0 else prompt + "\n\nIMPORTANT: set every evidence field to an empty string.")
                break
            except Exception as e:  # noqa: BLE001
                last = e
        else:
            raise RuntimeError(f"LLM item grader failed: {str(last)[:500]}")
        by_id = {v.id.strip(): v for v in out.items}
        grade = {"items": {it["id"]: {"verdict": by_id[it["id"]].verdict if it["id"] in by_id else "missing",
                                      "evidence": by_id[it["id"]].evidence if it["id"] in by_id else ""} for it in items},
                 "extra_values": list(out.extra_values) if list_answer else [], "note": out.note}
        with _cache_lock:
            cache[key] = grade
            _append_cache_record(key, grade)
    res ={"TP": 0, "TN": 0, "FP": 0, "FN": 0, "FP_fabricated": 0, "FP_wrong": 0, "FP_extra": 0, "outcomes": {}, "grade": grade}
    extras = [str(x).strip().lower() for x in grade["extra_values"]]
    members_all = [it["value"] for it in items if it["kind"] == "answerable" and it["value"] not in ("Yes", "No")]
    if members_all and not any(_CODE.fullmatch(m) for m in members_all):
        # non-code expected values (e.g. brands): device codes in the answer are context, not extra values
        extras = [x for x in extras if not _CODE.fullmatch(x.upper()) and not _CODE.fullmatch(x)]
    n_extra = len(set(extras))
    # list of device codes (FCU-3-02/3, CEN88-CAM-7A-03, ...): count extras in code, take every code in the answer
    # that is not in the expected answer or named in the question (more reliable than the LLM, which sometimes misses some)
    members = [it["value"] for it in items if it["kind"] == "answerable" and it["value"] not in ("Yes", "No")]
    code_mode = bool(list_answer and members and all(_CODE.fullmatch(m) for m in members))
    if code_mode:
        known = {_norm_code(m) for m in members} | {_norm_code(c) for c in _CODE.findall(question)}
        found = {_norm_code(c) for c in _CODE.findall(actual_answer)}
        regex_extra = sorted(found - known)
        grade = dict(grade, extra_values_code=regex_extra)
        res["grade"] = grade
        n_extra = len(regex_extra)
    for it in items:
        v = grade["items"][it["id"]]
        o = _OUTCOME[it["kind"]][v["verdict"]]
        # list question: an expected member answered wrong = missing correct value (FN) + the substitute is an extra (FP)
        # so the count is the same whether the LLM calls it wrong or missing + extra
        if list_answer and it["kind"] == "answerable" and it["value"] not in ("Yes", "No") and v["verdict"] == "wrong":
            o = "FN"
            ev = v["evidence"].strip().lower()
            if not code_mode and (not ev or not any(ev in x or x in ev for x in extras)):
                n_extra += 1
        res[o] += 1
        res["outcomes"][it["id"]] = o
        if o == "FP":
            res["FP_fabricated" if it["kind"] == "unanswerable" else "FP_wrong"] += 1
    res["FP_extra"] = n_extra
    res["FP"] += n_extra
    return res


# metrics that keep "refused correctly" apart from "answered correctly" (docs/evaluation.md).
# Uses only per-question results, so old traces can be scored again without the agents.
# Needs: Query ID, Must Reject, TP, TN, FP, FN, FP (wrong), FP (extra), FP (fabricated),
# Agent Answer; Pair Of is optional. Empty denominator -> NaN, not 0.
def _ratio(a, b):
    return a / b if b else float("nan")


def answer_metrics(g: pd.DataFrame) -> dict:
    reject = g["Must Reject"].astype(bool)
    correct = fully_correct_mask(g)
    wrong_or_extra = g["FP (wrong)"] + g["FP (extra)"]
    refused = ~reject & (g["TP"] == 0) & (wrong_or_extra == 0)  # answerable, but gave no value at all and nothing wrong

    tp, fn = int(g.loc[~reject, "TP"].sum()), int(g.loc[~reject, "FN"].sum())
    fp = int(wrong_or_extra[~reject].sum())  # excludes fabricated FP, those are unanswerable items
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = float("nan") if tp + fp == 0 or tp + fn == 0 else _ratio(2 * precision * recall, precision + recall) if tp else 0.0

    # unanswerable items inside answerable questions (mostly attached ones): Refusal Accuracy and P/R/F1 do not measure these
    partial_tn, partial_fp = int(g.loc[~reject, "TN"].sum()), int(g.loc[~reject, "FP (fabricated)"].sum())

    n_pairs = n_pairs_ok = 0
    if "Pair Of" in g.columns:
        ok_by_id = dict(zip(g["Query ID"], correct))
        for qid, other in zip(g["Query ID"], g["Pair Of"]):
            if isinstance(other, str) and other and qid < other and other in ok_by_id:
                n_pairs += 1
                n_pairs_ok += bool(ok_by_id[qid] and ok_by_id[other])

    return {
        "Must-Reject Questions": int(reject.sum()),
        "Refused Correctly": int((reject & correct).sum()),
        "Refusal Accuracy": _ratio(int((reject & correct).sum()), int(reject.sum())),
        "Answerable Questions": int((~reject).sum()),
        "False Refusals": int(refused.sum()),
        "False-Refusal Rate": _ratio(int(refused.sum()), int((~reject).sum())),
        "TP (answerable)": tp, "FP (answerable)": fp, "FN (answerable)": fn,
        "Precision (answerable)": precision, "Recall (answerable)": recall, "F1 (answerable)": f1,
        "Attached Items": partial_tn + partial_fp, "Attached Item Accuracy": _ratio(partial_tn, partial_tn + partial_fp),
        "Pairs": n_pairs, "Pairs Both Correct": n_pairs_ok, "Pair Accuracy": _ratio(n_pairs_ok, n_pairs),
        "Agent Errors": int(g["Agent Answer"].astype(str).str.startswith("Error").sum()),
    }
