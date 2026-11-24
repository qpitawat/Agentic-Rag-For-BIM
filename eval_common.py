"""
Grading logic shared by evaluator.py and graph_cache_test.py. Used to live duplicated
verbatim in both files with a comment claiming they were "kept in sync deliberately" —
that only works until one of them changes and the other doesn't. Import from here
instead so grading can never diverge between harnesses.
"""
import pandas as pd


def check_answer(must_reject: bool, expected_claims: list, actual_answer: str) -> tuple[int, int, int, int]:
    """Returns (tp, tn, fp, fn) for one query. Grading logic is unchanged from the
    original — do not modify without re-validating both harnesses against it."""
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
    """A query counts as fully correct when grading found ZERO false negatives AND zero
    false positives — every expected claim was matched and nothing extra was wrongly
    flagged. This exact definition is what gets reported as "correct" in eval output
    and feeds the paper's efficiency metrics, so it lives in one named place rather
    than being re-typed inline in each harness."""
    return (g["FN"] == 0) & (g["FP"] == 0)


# ---------------------------------------------------------------------------
# LLM grader — same TP/TN/FP/FN definitions as check_answer(), but "is this
# claim in the answer?" and "did the answer decline?" are judged by an LLM
# instead of exact substring matching. Substring matching marks a correct
# answer wrong on any surface difference: "MDB2" vs "MDB-2", "870,000" vs
# "870000", the Thai storey name vs "basement", "There are no ..." vs the
# fixed rejection phrases. check_answer() is kept unchanged so older results
# stay comparable; evaluator.py reports both.
# ---------------------------------------------------------------------------
import hashlib
import json
import re
import os
import threading
from pathlib import Path

from pydantic import BaseModel, Field

GRADER_MODEL = "gemini-2.5-flash"
_CACHE_PATH = Path(__file__).resolve().parent / "Results" / "llm_grade_cache.jsonl"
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


# changes whenever the prompt text changes, so cached verdicts from an older prompt are never reused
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
    """เขียน 1 record = 1 บรรทัด ด้วย write ครั้งเดียว (O_APPEND, ไม่ผ่าน buffer) แล้ว flush ลงดิสก์ทันที
    ภายใต้ lock ข้าม process (ไฟล์ <cache>.lock) — บน Windows O_APPEND คือ seek ไปท้ายแล้วค่อยเขียน ไม่ atomic
    ข้าม process เมื่อหลาย process เขียนพร้อมกันบรรทัดจึงทับ/ปนกันได้ (_cache_lock กันได้แค่ภายใน process)"""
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
                msvcrt.locking(fd, msvcrt.LK_LOCK, 1)  # รอได้ ~10 วินาทีต่อครั้ง แล้ว OSError → ลองใหม่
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
    """{'declined': bool, 'claims': [{'claim','present','evidence'}], 'note': str} — cached on disk by
    (model, prompt inputs), so regrading the same answer is free and returns the same verdict."""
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
        except Exception as e:  # noqa: BLE001 — transient API errors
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
    """Same scoring rules as check_answer(), with the LLM judging presence/declining.
    Returns (tp, tn, fp, fn, grade)."""
    grade = llm_grade(question, expected_claims, actual_answer)
    if must_reject:
        return ((0, 1, 0, 0) if grade["declined"] else (0, 0, 1, 0)) + (grade,)
    if grade["declined"]:
        return (0, 0, 0, len(expected_claims)) + (grade,)
    if not expected_claims:
        return (0, 0, 1, 0) + (grade,)
    tp = sum(c["present"] for c in grade["claims"])
    return (tp, 0, 1 if tp == 0 else 0, len(expected_claims) - tp) + (grade,)


# ---------------------------------------------------------------------------
# Item-level grader for generated question sets (docs/question_set_design.md).
# Each question has items: answerable {value, aliases} or unanswerable.
# Every item gets exactly ONE outcome:
#   answerable:   correct -> TP · wrong value -> FP · no value / "don't know" -> FN
#   unanswerable: declined or no value -> TN · any specific value given -> FP (fabricated)
# List questions: each value the answer asserts that matches no expected item -> FP (one per value).
# ---------------------------------------------------------------------------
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
ITEMS_GRADER_VERSION = _ITEMS_PROMPT_VERSION  # แยก cache ตามเวอร์ชัน: ผลของ prompt เก่ายังอยู่ใน cache ไม่ถูกทับ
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
        _items_llm = ChatGoogleGenerativeAI(model=GRADER_MODEL, temperature=0, max_output_tokens=4096,  # กันการวน \\t ไม่จบ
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
        # Gemini บางครั้งส่ง JSON เสียตอน quote คำตอบลง evidence (วน \\t ไม่จบ) และ temperature 0 ทำให้ลองซ้ำได้ผลเดิม
        # ครั้งถัดไปจึงสั่งเว้น evidence ว่าง คำตัดสินไม่ได้ใช้ evidence ตรงๆ ยกเว้นตรวจค่าส่วนเกินของคำถามแบบรายการ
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
        # เฉลยไม่ใช่รหัส (เช่น ยี่ห้อ) — รหัสอุปกรณ์ที่คำตอบพูดถึงเป็นข้อมูลประกอบ ไม่ใช่ค่าส่วนเกินของคำตอบ
        extras = [x for x in extras if not _CODE.fullmatch(x.upper()) and not _CODE.fullmatch(x)]
    n_extra = len(set(extras))
    # รายการที่เป็นรหัสอุปกรณ์ (FCU-3-02/3, CEN88-CAM-7A-03, ...): นับค่าส่วนเกินด้วยโค้ด — ดึงรหัสทุกตัวในคำตอบ
    # ที่ไม่ใช่รหัสในเฉลยและไม่ใช่รหัสที่คำถามอ้างถึง (แน่นอนกว่าให้ LLM นับ ซึ่งบางครั้งนับขาด)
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
        # คำถามแบบรายการ: สมาชิกในเฉลยที่ "ตอบผิด" = ไม่มีค่าที่ถูก (FN) + ค่าที่ใส่มาแทนเป็นส่วนเกิน (FP)
        # ทำให้นับเหมือนกันทุกครั้ง ไม่ว่า LLM จะเรียกว่า wrong หรือ missing + extra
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


# ---------------------------------------------------------------------------
# Metrics that keep "refused correctly" apart from "answered correctly" (docs/evaluation.md).
# Computed only from existing per-question results, so old traces can be re-scored without
# re-running any agent. Required columns: Query ID, Must Reject, TP, TN, FP, FN, FP (wrong),
# FP (extra), FP (fabricated), Agent Answer; optional: Pair Of. A rate with an empty denominator is NaN, not 0.
# ---------------------------------------------------------------------------
def _ratio(a, b):
    return a / b if b else float("nan")


def answer_metrics(g: pd.DataFrame) -> dict:
    reject = g["Must Reject"].astype(bool)
    correct = fully_correct_mask(g)
    wrong_or_extra = g["FP (wrong)"] + g["FP (extra)"]
    refused = ~reject & (g["TP"] == 0) & (wrong_or_extra == 0)  # ตอบได้ แต่ไม่ให้ค่าเลยสักตัว และไม่ได้ตอบผิด

    tp, fn = int(g.loc[~reject, "TP"].sum()), int(g.loc[~reject, "FN"].sum())
    fp = int(wrong_or_extra[~reject].sum())  # ไม่รวม FP แต่งข้อมูล เพราะเป็น item ที่ไม่มีคำตอบ
    precision, recall = _ratio(tp, tp + fp), _ratio(tp, tp + fn)
    f1 = float("nan") if tp + fp == 0 or tp + fn == 0 else _ratio(2 * precision * recall, precision + recall) if tp else 0.0

    # item ไม่มีคำตอบในข้อที่ตอบได้ (ส่วนใหญ่คือข้อแนบท้าย): Refusal Accuracy และ P/R/F1 ไม่ได้วัดส่วนนี้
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
