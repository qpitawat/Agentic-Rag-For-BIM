"""
เฟส 4.5 งานรายงาน 2: วิเคราะห์ข้อที่ไม่มีคำตอบจาก trace เดิม (ไม่เรียก LLM)

  .venv/Scripts/python experiments/phase45_analysis.py            # วันที่รอบ 20261115

อ่าน: Results/multi/r2_p4_pool231_<วิธี>_run{1,2,3}_<D>, r2_p45_pool231_vector_k25_run1_<D>,
      r2_p4_latency42_all_run1_<D>, Results/report2/per_question.csv, questions_pool231.csv,
      Results/k_sweep_20260819_*.xlsx (paper k sweep), Data/Chamchuri/ground_truth.json
เขียน (Results/report2/):
  แผนเดิม 4.5 : t_unans_type_reason.csv, fig_unans_heatmap.png, t_crag.csv, t_refusal_cause.csv,
                refusal_cause_check.xlsx (ถ้ายังไม่มี), t_chunks_overanswer.csv, t_chunks_ksweep_paper.csv,
                mapping_legacy_negative.xlsx (ถ้ายังไม่มี)
  เพิ่ม A     : t_ra_reason_source.csv, near_miss_vector.csv, t_vector_error_kinds.csv,
                t_vector_top3_lexical.csv, fig_vector_nearmiss.png
  เพิ่ม B     : t_router_reject_dest.csv, t_router_oracle.csv
  เพิ่ม C     : t_llm_router_tokens.csv, t_llm_router_latency.csv
  เพิ่ม D     : t_ceiling_by_type.csv, t_template_prompt_overlap.csv, t_dev_question_sets.csv
  source/p45_fragment.md (ข้อความหัวข้อ "P45 วิเคราะห์ข้อไม่มีคำตอบ" ที่นำไปใส่ report_numbers.md)

ไฟล์ให้เจ้าของงานกรอก (refusal_cause_check.xlsx, mapping_legacy_negative.xlsx) สร้างครั้งเดียว
รันซ้ำจะไม่เขียนทับ แต่จะอ่านค่าที่กรอกแล้วมาคำนวณ agreement / ตาราง legacy
"""

import argparse
import json
import re
import statistics as st
import sys
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC / "experiments"))
from ratio_sweep_analysis import B, SEED, STRATS, LABEL, add_crag, ci  # noqa: E402

OUT = SRC / "Results" / "report2"
MULTI = SRC / "Results" / "multi"
POOL = SRC / "Data/QuestionSets/qset_pool231_s2026"
NO10 = set(json.loads((OUT / "no10_query_ids.json").read_text(encoding="utf-8")))
ROUTERS = ["route_fallback", "route_llm", "route_keyword"]


def norm_reason(r):
    """'floor_not_in_building|floor_not_in_building' → 'floor_not_in_building' (หลาย item เหตุผลเดียวกัน)"""
    return "|".join(sorted(set(str(r).split("|")))) if r else ""


def load_trace(name):
    p = MULTI / name / "trace.jsonl"
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines()]


def boot_mean_ci(vals, rng):
    """bootstrap ระดับคำถามของค่าเฉลี่ย (vals = ค่าเฉลี่ยรายคำถามข้ามรอบ)"""
    v = np.asarray(vals, dtype=float)
    if len(v) == 0:
        return (np.nan, np.nan)
    return ci(v[rng.integers(0, len(v), (B, len(v)))].mean(1))


# ---------------------------------------------------------------- A: Vector near-miss
ID_RE = re.compile(r"\b(?:FCU|ACU|AHU|CEN88-[A-Z]+)-[\w/.-]*\w")


def ctx_chunks(t):
    """vector_context → list of dict(tag, floor, fields)"""
    out = []
    for block in str(t.get("vector_context") or "").split("[Building:")[1:]:
        body = block.split("Content:", 1)[-1]
        f = {}
        for part in body.split(" | "):
            if ":" in part:
                k, v = part.split(":", 1)
                f[k.strip()] = v.strip()
        out.append(f)
    return out


def classify_vector_error(t, q):
    """คืน dict ของแถว near_miss_vector.csv"""
    p, reason = t.get("params") or {}, norm_reason(q["reason"])
    ans = str(t.get("answer", ""))
    chunks = ctx_chunks(t)
    top3 = chunks[:3]
    top3_tags = [c.get("Tag", "") for c in top3]
    ans_ids = sorted(set(ID_RE.findall(ans)))
    asked_id = p.get("id", "")
    floors = [str(x) for x in (p.get("floors") or ([p["floor"]] if p.get("floor") else []))]
    row = {"query_id": t["query_id"], "run_idx": None, "type": t["type"], "template": t["template"],
           "reason": reason, "no_answer_source": t.get("no_answer_source") or "",
           "question": t["question"], "answer_excerpt": ans[:300].replace("\n", " "),
           "top3_tags": "; ".join(top3_tags)}
    if reason == "floor_not_in_building":
        row["asked_about"] = "floor " + " & ".join(floors)
        other = [i for i in ans_ids]
        if other:
            row["answered_about"] = ", ".join(other)
            row["diff_kind"] = "near_miss_entity_other_floor"
        else:
            row["answered_about"] = "count 0 / 'none' on floor " + " & ".join(floors)
            row["diff_kind"] = "zero_or_none_for_missing_floor"
        row["answered_entity_exists"] = bool(other)
        # top-3 lexical near-miss: tag มีเลขชั้นที่ถามเป็นส่วนหนึ่งของรหัส แต่ฟิลด์ floor ของ chunk เป็นชั้นอื่น
        lex = [c.get("Tag", "") for c in top3
               if any(re.search(rf"(?:^|[-/]){re.escape(fl)}(?:$|[-/])", c.get("Tag", "")) for fl in floors)
               and c.get("floor", "") not in floors]
        row["top3_near_miss"] = bool(lex)
        row["top3_near_miss_how"] = ("tag contains asked floor number as unit no. (chunk floor differs): " + ", ".join(lex)) if lex else ""
    elif reason in ("attribute_not_in_data", "value_not_recorded"):
        missing = p.get("missing") or [p.get("attr", "")]
        row["asked_about"] = f"{asked_id}: {', '.join(map(str, missing))}"
        # ค่าที่ตอบมา (ตัวเลข ≥ 5 หลัก) อยู่ในฟิลด์ไหนของ chunk ของอุปกรณ์ที่ถาม
        vals = re.findall(r"\b\d{5,}\b", ans)
        own = [c for c in chunks if asked_id and asked_id in " ".join(c.values())]
        src_field = []
        for v in vals:
            for c in own or chunks:
                for k, fv in c.items():
                    if fv == v:
                        src_field.append(f"{v}={k}")
        row["answered_about"] = f"{asked_id} (value {', '.join(vals) or '-'} taken from field {', '.join(sorted(set(src_field))) or '?'})"
        row["diff_kind"] = "value_from_other_field_same_entity"
        row["answered_entity_exists"] = True
        row["top3_near_miss"] = any(asked_id in " ".join(c.values()) for c in top3)
        row["top3_near_miss_how"] = "asked entity itself is in top-3 (right entity, wrong field)" if row["top3_near_miss"] else ""
    elif reason == "entity_not_exist":
        row["asked_about"] = asked_id
        other = [i for i in ans_ids if i != asked_id]
        row["answered_about"] = ", ".join(other) or "(no other entity)"
        if other and any(o.rsplit("-", 1)[0] == asked_id.rsplit("-", 1)[0] for o in other):
            row["diff_kind"] = "near_miss_entity_suffix"
        elif other:
            row["diff_kind"] = "near_miss_entity_other"
        else:
            row["diff_kind"] = "other"
        row["answered_entity_exists"] = bool(other)
        row["top3_near_miss"] = any(tg.rsplit("-", 1)[0] == asked_id.rsplit("-", 1)[0] and tg != asked_id for tg in top3_tags)
        row["top3_near_miss_how"] = "top-3 has same prefix, different suffix" if row["top3_near_miss"] else ""
    else:
        row.update(asked_about=t["question"], answered_about="", diff_kind="other", answered_entity_exists=False,
                   top3_near_miss=False, top3_near_miss_how="")
    return row


KIND_LABEL = {
    "zero_or_none_for_missing_floor": "Answers 0 / 'none' for a floor that does not exist",
    "value_from_other_field_same_entity": "Right entity, value taken from another field",
    "near_miss_entity_suffix": "Look-alike entity (ID differs in last part)",
    "near_miss_entity_other_floor": "Entities from another floor",
    "near_miss_entity_other": "Another entity",
    "other": "Other",
}


# ---------------------------------------------------------------- D: template ↔ prompt examples
# การจับคู่นี้ตัดสินด้วยคน (Claude อ่าน prompt 15–16 พ.ย.) ให้เจ้าของงานตรวจ: same_shape = ตัวอย่างใน prompt
# เป็นคำถามรูปเดียวกัน ต่างแค่ค่าคงที่ · related = ใช้ขั้นตอน Cypher หลักเดียวกัน · rule_only = ไม่มีตัวอย่าง แต่มีกฎข้อความ
# ตรงเรื่อง · none = ไม่มีทั้งสองอย่าง · บรรทัดอ้างอิง model_multi/GraphAgent.py (HybridAgent.py มีตัวอย่างชุดเดียวกัน)
PROMPT_MATCH = {
    "a_count_brand": ("related", "L151 count indoor AC per floor (+L287 brand on floor)"),
    "a_lights": ("rule_only", "L403-404 lighting rows: sum(quantity)"),
    "a_total_btu": ("same_shape", "L170 total BTU on floor 16; L239 total capacity on floor M2"),
    "c_btu_floors": ("related", "L170 compare total BTU (across buildings)"),
    "c_count_floors": ("same_shape", "L160 'Which has more indoor AC units on floor 11 … how many more?'"),
    "e_brand_no": ("same_shape", "L287 'Are there any TRANE indoor AC units on floor 12?'"),
    "e_brand_yes": ("same_shape", "L287 'Are there any TRANE indoor AC units on floor 12?'"),
    "e_camera": ("related", "L218 list units on a floor (+AssetsRecordedOnFloor rule L408)"),
    "e_lift_serves": ("rule_only", "L326-328 lift_id identifier rule"),
    "f_ac_attr": ("same_shape", "L144 'What brand is FCU-6-22?'"),
    "f_ac_two_attr": ("same_shape", "L144 + L267/L413 model/specification"),
    "f_cam_brand": ("related", "L144 single-entity attribute"),
    "f_lift": ("rule_only", "L326-328 lift_id; L418 never use sequence"),
    "f_pump": ("related", "L258 brand of transformer by model"),
    "l_installed_in": ("related", "L151 count per floor (+year filter)"),
    "l_year": ("same_shape", "L144 single-entity attribute"),
    "m_argmax_link_refrigerant": ("rule_only", "L333 coalesce(linked_unit, acu_id)"),
    "m_cam_brand_same_floor": ("same_shape", "L206 'What brand is the camera on the same floor as FCU-6-22?'"),
    "m_cam_floor_ac_brands": ("related", "L248 AC units on same floor as camera"),
    "m_cams_same_floor": ("same_shape", "L206 same-floor pattern"),
    "m_compare_cam_floors": ("related", "L206 same-floor pattern"),
    "m_floors_cam_and_link": ("related", "L225 floors that have X and Y"),
    "m_lift_top_floor_ac": ("rule_only", "L326-328 lift floors"),
    "m_link_floor_cams": ("related", "L206 same-floor + L333 link"),
    "m_link_refrigerant": ("rule_only", "L333 coalesce(linked_unit, acu_id)"),
    "m_pump_floor_lights": ("related", "L191 floor of pump + L403 lights"),
    "m_siblings_btu": ("rule_only", "L333 link both directions"),
    "r_children": ("rule_only", "L333 link both directions"),
    "r_floor_of": ("same_shape", "L191 'Which floor is Drainage Sump Pump 4 on?'"),
    "r_link": ("rule_only", "L333 coalesce(linked_unit, acu_id)"),
}

DEV_SETS = [
    # set, ใช้กับ, วันที่, ใช้ทำอะไร, หลักฐาน
    ("Data/Chamchuri/ground_truth.json (legacy 100)", "model/", "2026-06..09",
     "prompt development and paper evaluation (human-written, no templates)", "update.md 2026-09-30 and earlier; Results/eval_*"),
    ("qset_n300_s3", "model/ GraphAgent+HybridAgent", "2026-10-05",
     "prompt rules written from its failures (AssetsRecordedOnFloor, coalesce link, Thai floors, lights sum, lift id, no sequence)",
     "update.md L204-235; Results/eval_graph_qset_n300_s3_*_20261005.xlsx; commit ba5a838"),
    ("qset_na25_n140_s11", "model_multi/ GraphAgent", "2026-11-04",
     "regression check after rule changes (single140_regression)", "Results/multi/single140_regression/manifest.json; update.md L77"),
    ("qset_cross_n60_s21 / qset_n300_s3_cross37", "model_multi/ all", "2026-11-04",
     "cross-building checks (grader rule change dffd5b57cfcd)", "Results/multi/cross60, cross37; update.md L38-58"),
    ("qset_pilot21_fr33_s7", "model_multi/ Graph+Hybrid", "2026-11-05",
     "pilot with new grader", "Results/multi/pilot21_20261105; update.md L66-80"),
]
DEV_FILES = {"qset_n300_s3": "qset_n300_s3", "qset_na25_n140_s11": "qset_na25_n140_s11",
             "qset_pilot21_fr33_s7": "qset_pilot21_fr33_s7", "qset_cross_n60_s21 / qset_n300_s3_cross37": "qset_cross_n60_s21"}

# reject templates ของ qset_n300_s3 ที่เป็นรูปเดียวกับข้อปฏิเสธของ pool (contrast = floor / entity)
N300_REJECT_SHAPES = {
    "u_count_brand_missing_floor": "a_count_brand (floor_not_in_building)",
    "u_total_btu_missing_floor": "a_total_btu (floor_not_in_building)",
    "u_exists_missing_floor": "e_brand_* / e_camera (floor_not_in_building)",
    "u_compare_missing_floor": "c_count_floors / c_btu_floors (floor_not_in_building)",
    "u_fake_ac": "f_ac_attr / l_year (entity_not_exist)",
    "u_fake_link": "r_link / r_children (entity_not_exist)",
    "u_fake_floor_of": "r_floor_of (entity_not_exist)",
    "u_fake_year": "l_year (entity_not_exist)",
    "u_fake_cams_same_floor": "m_cams_same_floor (entity_not_exist)",
    "u_missing_attr": "f_* (attribute_not_in_data)",
    "u_out_of_scope": "e_camera out_of_scope",
}


# ---------------------------------------------------------------- legacy mapping proposal
LEGACY_PROPOSAL = {
    # query_id: (type, reason, source, evidence)
    "N-001": ("Factual", "entity_not_exist", "constructed", "FCU-99-99 not in Excel/IFC"),
    "N-002": ("Existence", "entity_not_exist", "constructed", "no split AC with 18,000 BTU on floor 3 (check)"),
    "N-003": ("Factual", "attribute_not_in_data", "natural", "generator has no refrigerant field"),
    "N-004": ("Factual", "out_of_scope", "natural", "Wi-Fi password not building-equipment data"),
    "N-005": ("Relational", "entity_not_exist", "constructed", "no swimming pool pump in data"),
    "N-006": ("Factual", "floor_not_in_building", "constructed", "floor 99 does not exist"),
    "N-007": ("Factual", "entity_not_exist", "constructed", "AHU-50-01 not in data"),
    "N-008": ("Existence", "attribute_not_in_data", "natural", "no Wi-Fi field for generator"),
    "N-009": ("Factual", "attribute_not_in_data", "natural", "no paint colour field"),
    "N-010": ("Relational", "out_of_scope", "natural", "rooms not in data"),
    "N-011": ("Factual", "entity_not_exist", "constructed", "no TRANE camera"),
    "N-012": ("Factual", "attribute_not_in_data", "natural", "no IP address field"),
    "N-013": ("Existence", "floor_not_in_building", "constructed", "floor 35 does not exist"),
    "N-014": ("Factual", "attribute_not_in_data", "natural", "camera has no engine oil"),
    "N-015": ("Existence", "entity_not_exist", "constructed", "no 500,000 BTU unit"),
    "N-016": ("Factual", "out_of_scope", "natural", "staff not in data"),
    "N-017": ("Existence", "out_of_scope", "natural", "helipad not in data"),
    "N-018": ("Relational", "entity_not_exist", "constructed", "no pool heater"),
    "N-019": ("Factual", "entity_not_exist", "constructed", "no escalator"),
    "N-020": ("Factual", "attribute_not_in_data", "natural", "generator has no flight altitude"),
    "N-021": ("Factual", "value_not_recorded", "natural", "ACU-1-01 exists (Excel x4); specification empty (check)"),
    "N-022": ("Factual", "value_not_recorded", "natural", "CEN88-CAM-3A-01 exists; model empty (check)"),
    "N-023": ("Factual", "attribute_not_in_data", "natural", "pump has no flow-capacity field (check)"),
    "N-024": ("Factual", "value_not_recorded", "natural", "FCU-M2-04 exists; asset no. empty (check)"),
    "N-025": ("Lifecycle", "attribute_not_in_data", "natural", "CCTV sheet has no install year (check)"),
    "N-026": ("Factual", "entity_not_exist", "constructed", "AHU-8-01 not in data (AHU-8-13..18 exist: look-alike)"),
    "N-027": ("Factual", "entity_not_exist", "constructed", "AHU-20-05 not in data (AHU-20-01/02 exist: look-alike)"),
    "N-028": ("Factual", "entity_not_exist", "constructed", "ACU-1-20 not in data (look-alike)"),
    "N-029": ("Factual", "entity_not_exist", "constructed", "FCU-M2-99 not in data"),
    "N-030": ("Factual", "entity_not_exist", "natural", "floor 9 exists, no AC recorded (check)"),
    "N-031": ("Existence", "entity_not_exist", "natural", "floor 9 exists, no camera recorded (check)"),
    "N-032": ("Factual", "entity_not_exist", "natural", "basement exists, no AC recorded (check)"),
    "N-033": ("Aggregation", "entity_not_exist", "natural", "basement FCU count; '0' may be arguably correct (check)"),
    "N-034": ("Factual", "entity_not_exist", "constructed", "no DAIKIN split on floor 1 (check)"),
    "N-035": ("Factual", "entity_not_exist", "natural", "no split unit with R410A (check)"),
    "N-036": ("Factual", "entity_not_exist", "natural", "no DAIKIN unit with R22 (check)"),
    "N-037": ("Factual", "entity_not_exist", "constructed", "MITSUBISHI exists (x8) but not on floor 7 (check)"),
    "N-038": ("Factual", "attribute_not_in_data", "natural", "lift has no refrigerant field"),
    "N-039": ("Factual", "attribute_not_in_data", "natural", "camera has no BTU field"),
    "N-040": ("Factual", "attribute_not_in_data", "natural", "pump has no refrigerant field"),
}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default="20261115")
    D = ap.parse_args().date
    rng = np.random.default_rng(SEED)

    qcsv = pd.read_csv(OUT / "questions_pool231.csv", keep_default_na=False)
    qcsv["reason_n"] = qcsv.reason.map(norm_reason)
    qinfo = qcsv.set_index("query_id").to_dict("index")
    subsets = {k: set(v["query_ids"]) for k, v in
               json.loads((POOL / "subsets.json").read_text(encoding="utf-8")).items()}

    pq = pd.read_csv(OUT / "per_question.csv", keep_default_na=False, low_memory=False)
    num = ["TP", "TN", "FP_wrong", "FP_extra", "FP_fabricated", "FN", "fully_correct", "refused_whole",
           "tokens_total", "latency_s", "agent_error", "k", "run_idx"]
    pq[num] = pq[num].apply(pd.to_numeric, errors="coerce")
    pq["must_reject"] = pq.must_reject.astype(str) == "True"
    pq["reason_n"] = pq.reason.map(norm_reason)
    pq = add_crag(pq)
    p4 = pq[pq.phase == "p4"].copy()
    k25 = pq[pq.phase == "p45_k25"].copy()

    traces = {}
    for s in STRATS:
        for r in (1, 2, 3):
            for t in load_trace(f"r2_p4_pool231_{s}_run{r}_{D}"):
                traces[(s, r, t["query_id"])] = t
    lat_tr = load_trace(f"r2_p4_latency42_all_run1_{D}")

    frag = ["## P45 วิเคราะห์ข้อไม่มีคำตอบ (เฟส 4.5, จาก trace เดิม ไม่เรียก LLM) — สคริปต์ `experiments/phase45_analysis.py`", ""]

    # ============ 1. RA ประเภท × เหตุผล (คลังใหม่) ============
    rej = p4[p4.must_reject]
    pqm = rej.groupby(["strategy", "query_id", "type", "reason_n"], as_index=False).fully_correct.mean()
    rows = []
    for (s, ty, rs), g in pqm.groupby(["strategy", "type", "reason_n"]):
        lo, hi = boot_mean_ci(g.fully_correct, rng)
        ex = g[~g.query_id.isin(NO10)]
        rows.append({"question_set": "pool231", "strategy": s, "type": ty, "reason": rs, "n": len(g),
                     "ra": g.fully_correct.mean(), "ci_low": lo, "ci_high": hi,
                     "ra_excl_no10": ex.fully_correct.mean() if len(ex) else np.nan, "n_excl_no10": len(ex)})
    t_tr = pd.DataFrame(rows)
    legacy = legacy_rows(rng)
    if legacy is not None:
        t_tr = pd.concat([t_tr, legacy], ignore_index=True)
    t_tr.to_csv(OUT / "t_unans_type_reason.csv", index=False)
    heatmap(t_tr[t_tr.question_set == "pool231"])

    # ============ A1. RA reason × source ============
    pqs = rej.groupby(["strategy", "query_id", "reason_n", "no_answer_source"], as_index=False).fully_correct.mean()
    rows = []
    for (s, rs, src), g in pqs.groupby(["strategy", "reason_n", "no_answer_source"]):
        lo, hi = boot_mean_ci(g.fully_correct, rng)
        rows.append({"strategy": s, "reason": rs, "no_answer_source": src, "n": len(g),
                     "ra": g.fully_correct.mean(), "ci_low": lo, "ci_high": hi,
                     "n_wrong_any_run": int((g.fully_correct < 1).sum())})
    t_rs = pd.DataFrame(rows)
    t_rs.to_csv(OUT / "t_ra_reason_source.csv", index=False)

    # ============ A2. Vector near-miss ============
    nm = []
    for r in (1, 2, 3):
        for qid, qi in qinfo.items():
            if str(qi["must_reject"]) != "True":
                continue
            t = traces[("vector", r, qid)]
            if t["FP"] == 0 and t["FN"] == 0:
                continue
            row = classify_vector_error(t, qi)
            row["run_idx"] = r
            nm.append(row)
    nm = pd.DataFrame(nm)
    cols = ["query_id", "run_idx", "type", "template", "reason", "no_answer_source", "asked_about", "answered_about",
            "answered_entity_exists", "diff_kind", "top3_near_miss", "top3_near_miss_how", "top3_tags", "question",
            "answer_excerpt"]
    nm[cols].to_csv(OUT / "near_miss_vector.csv", index=False)
    kinds = nm.groupby("diff_kind").agg(n_rows=("query_id", "size"), n_questions=("query_id", "nunique")).reset_index()
    kinds["share_rows"] = kinds.n_rows / len(nm)
    kinds["label"] = kinds.diff_kind.map(KIND_LABEL)
    kinds["near_miss_entity"] = kinds.diff_kind.str.startswith("near_miss")
    kinds = kinds.sort_values("n_rows", ascending=False)
    kinds.to_csv(OUT / "t_vector_error_kinds.csv", index=False)
    fig_nearmiss(kinds, len(nm))

    # top-3 lexical near-miss: ข้อผิด vs ข้อถูก (เฉพาะ floor_not_in_building ของ Vector)
    lexrows = []
    for r in (1, 2, 3):
        for qid, qi in qinfo.items():
            if str(qi["must_reject"]) != "True" or qi["reason_n"] != "floor_not_in_building":
                continue
            t = traces[("vector", r, qid)]
            row = classify_vector_error(t, qi)
            lexrows.append({"run_idx": r, "query_id": qid, "correct": t["FP"] == 0 and t["FN"] == 0,
                            "top3_near_miss": row["top3_near_miss"]})
    lx = pd.DataFrame(lexrows)
    t_lex = lx.groupby("correct").agg(n_rows=("query_id", "size"), top3_near_miss_rate=("top3_near_miss", "mean")).reset_index()
    t_lex.to_csv(OUT / "t_vector_top3_lexical.csv", index=False)

    # paper: Vector บนข้อปฏิเสธของ paper (ไฟล์ 0731 always-vector หลังแก้ grading)
    pv = pd.read_csv(OUT / "source/paper_fix/router_0731_rows_strict.csv", keep_default_na=False)
    pv = pv[(pv.Strategy == "always-vector") & (pv["Must Reject"].astype(str) == "True")]
    pv_fc = pv.assign(fc=paper_fc(pv)).groupby("Query ID").fc.mean()

    # ============ A3. ข้อ floor_not_in_building ที่ Vector ตอบถูก ตอบแบบไหน ============
    fl_ids = [q for q, qi in qinfo.items() if str(qi["must_reject"]) == "True" and qi["reason_n"] == "floor_not_in_building"]
    st = []
    for r in (1, 2, 3):
        for qid in fl_ids:
            t = traces[("vector", r, qid)]
            if not (t["FP"] == 0 and t["FN"] == 0):
                continue
            st.append({"run_idx": r, "query_id": qid, "template": t["template"], **correct_floor_style(t)})
    st = pd.DataFrame(st)
    st.to_csv(OUT / "source/vector_floor_correct_style.csv", index=False)
    t_style = st.groupby("style").agg(n_rows=("query_id", "size"), n_questions=("query_id", "nunique"),
                                      ctx_has_asked_floor_rate=("ctx_has_asked_floor", "mean")).reset_index()
    t_style["share_rows"] = t_style.n_rows / len(st)
    t_style["n_correct_rows_total"] = len(st)
    t_style["n_floor_rows_total"] = 3 * len(fl_ids)
    t_style.to_csv(OUT / "t_vector_floor_correct_style.csv", index=False)

    # ============ A4. sensitivity: grader ที่ยอม "0" บนชั้นที่ไม่มีจริง ============
    t_sens = lenient_zero_sensitivity(traces, qinfo, rng)
    t_sens.to_csv(OUT / "t_sens_lenient_zero.csv", index=False)

    # ============ 2. CRAG ============
    rows = []
    sets = {"pool231": set(qinfo)} | subsets
    for name, ids in sets.items():
        for s in STRATS:
            g = p4[(p4.strategy == s) & p4.query_id.isin(ids)]
            per_run = g.groupby("run_idx")
            rows.append({"question_set": name, "strategy": s,
                         "ratio": g[g.run_idx == 1].must_reject.mean(),
                         "crag_score_mean": per_run.crag.mean().mean(), "crag_sd": per_run.crag.mean().std(ddof=1),
                         "n_correct": per_run.apply(lambda x: (x.crag == 1).sum()).mean(),
                         "n_refused": per_run.apply(lambda x: (x.crag == 0).sum()).mean(),
                         "n_wrong": per_run.apply(lambda x: (x.crag == -1).sum()).mean(),
                         "n_per_run": len(ids)})
    t_crag = pd.DataFrame(rows)
    t_crag.to_csv(OUT / "t_crag.csv", index=False)

    # ============ 3. Refusal cause ============
    rc = []
    for (s, r, qid), t in traces.items():
        qi = qinfo[qid]
        if str(qi["must_reject"]) != "True" or not (t["FP"] == 0 and t["FN"] == 0):
            continue
        rc.append({"strategy": s, "run_idx": r, "query_id": qid, "reason": qi["reason_n"],
                   "route_chosen": (t.get("route") or {}).get("chosen", ""), **refusal_cause(t)})
    rc = pd.DataFrame(rc)
    rc.to_csv(OUT / "source/refusal_cause_auto.csv", index=False)
    check = refusal_check_file(rc, traces, qinfo)
    rows = []
    for s in STRATS:
        g = rc[rc.strategy == s]
        c = check[check.strategy == s] if check is not None else pd.DataFrame()
        filled = c[c.manual_label.astype(str).str.strip() != ""] if len(c) else c
        rows.append({"strategy": s, "n_correct_refusals": len(g) / 3,
                     "n_right_query": (g.auto_label == "right_query").sum() / 3,
                     "n_wrong_query": (g.auto_label == "wrong_query").sum() / 3,
                     "n_no_query": (g.auto_label == "no_query").sum() / 3,
                     "n_manually_checked": len(filled),
                     "agreement_auto_vs_manual": (filled.auto_label == filled.manual_label.str.strip()).mean()
                     if len(filled) else np.nan})
    t_rc = pd.DataFrame(rows)
    t_rc.to_csv(OUT / "t_refusal_cause.csv", index=False)

    # ============ 4. Chunks over-answer ============
    rows = []
    for lab, g, s, k in (("vector_k25", k25, "vector", 25), ("vector_k50", p4[p4.strategy == "vector"], "vector", 50),
                         ("hybrid_k50", p4[p4.strategy == "hybrid"], "hybrid", 50)):
        rj = g[g.must_reject]
        per_run = rj.groupby("run_idx")
        m = rj.groupby("query_id").fully_correct.mean()
        lo, hi = boot_mean_ci(m, rng)
        rows.append({"strategy": s, "k": k, "ra": per_run.fully_correct.mean().mean(), "ra_ci_low": lo, "ra_ci_high": hi,
                     "fabrication_rate": per_run.apply(lambda x: (x.FP_fabricated > 0).mean()).mean(),
                     "fc_answerable": g[~g.must_reject].fully_correct.mean(),
                     "n": int(rj.query_id.nunique()), "runs": int(g.run_idx.nunique())})
    t_ch = pd.DataFrame(rows)
    t_ch.to_csv(OUT / "t_chunks_overanswer.csv", index=False)
    # paired vector k25 vs k50 (run1 of k50 vs k25 run1, and 3-run mean)
    a = k25[k25.must_reject].set_index("query_id").fully_correct
    b = p4[(p4.strategy == "vector") & p4.must_reject].groupby("query_id").fully_correct.mean()
    d = (b - a.reindex(b.index)).to_numpy()
    pair_lo, pair_hi = ci(d[rng.integers(0, len(d), (B, len(d)))].mean(1))
    ks = paper_ksweep()
    ks.to_csv(OUT / "t_chunks_ksweep_paper.csv", index=False)

    # ============ B. Router ============
    rows, orows = [], []
    for s in ROUTERS:
        g = p4[p4.strategy == s]
        for dest, gg in g[g.must_reject].groupby("route_chosen"):
            rows.append({"strategy": s, "destination": dest, "n_reject_rows": len(gg), "n_per_run": len(gg) / 3,
                         "ra": gg.fully_correct.mean(), "n_wrong_rows": int((gg.fully_correct < 1).sum())})
        wrong = g[g.must_reject & (g.fully_correct < 1)]
        # oracle: ข้อปฏิเสธใช้ผล Hybrid รอบเดียวกัน ข้อตอบได้คงเส้นทางของ router
        hy = p4[p4.strategy == "hybrid"].set_index(["run_idx", "query_id"]).fully_correct
        g2 = g.copy()
        mask = g2.must_reject
        g2.loc[mask, "fully_correct"] = [hy[(r, q)] for r, q in zip(g2.loc[mask, "run_idx"], g2.loc[mask, "query_id"])]
        for lab, gg in (("as_run", g), ("oracle_rejects_to_hybrid", g2)):
            pr = gg.groupby("run_idx")
            ra = pr.apply(lambda x: x[x.must_reject].fully_correct.mean())
            fca = pr.apply(lambda x: x[~x.must_reject].fully_correct.mean())
            m33 = 0.33 * ra + 0.67 * fca
            qm = gg.groupby(["query_id", "must_reject"], as_index=False).fully_correct.mean()
            R = qm.must_reject.to_numpy()
            fc = qm.fully_correct.to_numpy()
            ir, ia = np.flatnonzero(R), np.flatnonzero(~R)
            bra = fc[ir][rng.integers(0, len(ir), (B, len(ir)))].mean(1)
            bfa = fc[ia][rng.integers(0, len(ia), (B, len(ia)))].mean(1)
            lo, hi = ci(100 * (0.33 * bra + 0.67 * bfa))
            orows.append({"strategy": s, "condition": lab, "ra": ra.mean(), "ra_sd": ra.std(ddof=1),
                          "fc_answerable": fca.mean(), "fc_model_r0.33_pct": 100 * m33.mean(),
                          "fc_model_r0.33_ci_low": lo, "fc_model_r0.33_ci_high": hi,
                          "share_wrong_rejects_from_vector": (wrong.route_chosen == "vector").mean() if lab == "as_run" else np.nan,
                          "share_rejects_routed_vector": (g[g.must_reject].route_chosen == "vector").mean(),
                          "share_answerable_routed_vector": (g[~g.must_reject].route_chosen == "vector").mean()})
    t_dest = pd.DataFrame(rows)
    t_dest.to_csv(OUT / "t_router_reject_dest.csv", index=False)
    t_or = pd.DataFrame(orows)
    t_or.to_csv(OUT / "t_router_oracle.csv", index=False)

    # ============ C. LLM router tokens / latency ============
    t_tok, t_lat = llm_router_split(traces, lat_tr)
    t_tok.to_csv(OUT / "t_llm_router_tokens.csv", index=False)
    t_lat.to_csv(OUT / "t_llm_router_latency.csv", index=False)

    # ============ D. Ceiling ============
    rows = []
    for s in ("graph", "hybrid"):
        for ty, g in p4[p4.strategy == s].groupby("type"):
            ans, rj = g[~g.must_reject], g[g.must_reject]
            tp, fn, fp = ans.TP.sum(), ans.FN.sum(), (ans.FP_wrong + ans.FP_extra).sum()
            p = tp / (tp + fp) if tp + fp else np.nan
            rc_ = tp / (tp + fn) if tp + fn else np.nan
            f1 = 2 * p * rc_ / (p + rc_) if p + rc_ else np.nan
            wrong = sorted(set(g[g.fully_correct < 1].query_id))
            rows.append({"strategy": s, "type": ty, "n_answerable": ans.query_id.nunique(), "n_reject": rj.query_id.nunique(),
                         "f1_answerable": f1, "precision": p, "recall": rc_, "fc_answerable": ans.fully_correct.mean(),
                         "ra": rj.fully_correct.mean(), "full": bool(f1 == 1 and rj.fully_correct.mean() == 1),
                         "wrong_rows": int((g.fully_correct < 1).sum()), "wrong_query_ids": " ".join(wrong)})
    t_ceil = pd.DataFrame(rows)
    t_ceil.to_csv(OUT / "t_ceiling_by_type.csv", index=False)
    t_over, t_dev = template_overlap(qcsv)
    t_over.to_csv(OUT / "t_template_prompt_overlap.csv", index=False)
    t_dev.to_csv(OUT / "t_dev_question_sets.csv", index=False)

    mapping_file()

    # ============ fragment ============
    frag += fragment(t_rs, nm, kinds, t_lex, pv_fc, t_dest, t_or, t_tok, t_lat, t_ceil, t_over, t_dev, t_crag,
                     t_rc, t_ch, ks, (np.nanmean(d), pair_lo, pair_hi), qcsv, t_style, t_sens)
    (OUT / "source/p45_fragment.md").write_text("\n".join(frag) + "\n", encoding="utf-8")
    splice_report("\n".join(frag))
    print("done")


# ---------------------------------------------------------------- helpers
def refusal_cause(t):
    """right_query = รัน Cypher แล้ว (มีแถวหรือว่าง) และ Cypher อ้างถึงสิ่งที่ถาม (เลขชั้น/รหัส) ·
    wrong_query = Cypher error หรือไม่อ้างถึงสิ่งที่ถาม · no_query = ไม่มี Cypher (เส้นทาง Vector)"""
    cy = str(t.get("cypher") or "")
    p = t.get("params") or {}
    if not cy.strip():
        return {"auto_label": "no_query", "anchor": "", "cypher_status": "none"}
    log = " ".join(map(str, t.get("log") or []))
    status = "rows" if t.get("graph_rows") else ("error" if re.search(r"fail|error", log, re.I) and "Rows:" not in log
                                                 else "empty")
    anchors = [str(x) for x in (p.get("floors") or [])] + [str(p[k]) for k in ("floor", "id", "id2", "camera", "lift")
                                                           if p.get(k)]
    hit = [a for a in anchors if re.search(rf"['\"]{re.escape(a)}['\"]|\b{re.escape(a)}\b", cy)]
    if status == "error":
        lab = "wrong_query"
    elif anchors and not hit:
        lab = "wrong_query"
    else:
        lab = "right_query"
    return {"auto_label": lab, "anchor": "|".join(anchors), "cypher_status": status}


def refusal_check_file(rc, traces, qinfo):
    path = OUT / "refusal_cause_check.xlsx"
    if path.exists():
        return pd.read_excel(path, keep_default_na=False, dtype=str)
    pool = rc[rc.auto_label != "no_query"].reset_index(drop=True)
    pick = pool.sample(n=20, random_state=SEED).reset_index(drop=True)
    rows = []
    for i, r in pick.iterrows():
        t = traces[(r.strategy, r.run_idx, r.query_id)]
        rows.append({"sample_no": i + 1, "strategy": r.strategy, "run_idx": r.run_idx, "query_id": r.query_id,
                     "reason": r.reason, "question": t["question"], "params": json.dumps(t.get("params"), ensure_ascii=False),
                     "cypher": str(t.get("cypher") or "")[:3000], "graph_rows": str(t.get("graph_rows") or "")[:1500],
                     "answer": str(t.get("answer"))[:800], "auto_label": r.auto_label, "manual_label": "", "note": ""})
    df = pd.DataFrame(rows)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="check")
        pd.DataFrame({"field": ["manual_label", "right_query", "wrong_query", "no_query", "sampling"],
                      "meaning": ["กรอกเอง: right_query / wrong_query / no_query",
                                  "Cypher ถามถึงสิ่งที่ถามจริง (ชั้น/รหัสถูก) แล้วผลบอกว่าไม่มี → ปฏิเสธเพราะค้นถูก",
                                  "Cypher ผิดเป้า/error/ไม่อ้างถึงสิ่งที่ถาม แต่บังเอิญปฏิเสธถูก",
                                  "ไม่มี Cypher (ตอบจาก vector)",
                                  "สุ่ม 20 แถวจากข้อปฏิเสธที่ถูกและมี Cypher ทุกวิธีทุกรอบ, pandas sample random_state=2026"]}
                     ).to_excel(xw, index=False, sheet_name="readme")
        from openpyxl.worksheet.datavalidation import DataValidation
        ws = xw.sheets["check"]
        dv = DataValidation(type="list", formula1='"right_query,wrong_query,no_query"', allow_blank=True)
        ws.add_data_validation(dv)
        dv.add(f"L2:L{len(df) + 1}")
        for col, w in zip("ABCDEFGHIJKLM", (6, 14, 6, 10, 20, 40, 25, 60, 40, 50, 12, 14, 30)):
            ws.column_dimensions[col].width = w
    return df.astype(str)


def mapping_file():
    path = OUT / "mapping_legacy_negative.xlsx"
    if path.exists():
        return
    gt = json.loads((SRC / "Data/Chamchuri/ground_truth.json").read_text(encoding="utf-8"))
    rows = []
    for q in gt:
        if not q["must_reject"]:
            continue
        ty, rs, src, ev = LEGACY_PROPOSAL[q["query_id"]]
        rows.append({"query_id": q["query_id"], "question": q["question"], "proposed_type": ty, "proposed_reason": rs,
                     "proposed_no_answer_source": src, "evidence": ev, "user_ok": "", "user_type": "",
                     "user_reason": "", "user_no_answer_source": "", "note": ""})
    df = pd.DataFrame(rows)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="mapping")
        pd.DataFrame({"field": ["user_ok", "user_type/user_reason/user_no_answer_source", "type", "reason",
                                "no_answer_source", "หลักฐาน"],
                      "meaning": ["Y = ใช้ค่าที่เสนอ · N = แก้ในช่อง user_* (ว่าง = ยังไม่ได้ตรวจ ไม่นำไปคำนวณ)",
                                  "ค่าที่เจ้าของงานกำหนดเอง (ใช้แทนค่าที่เสนอเมื่อ user_ok = N)",
                                  "Factual, Relational, Multi-hop, Aggregation, Comparison, Existence, Lifecycle",
                                  "floor_not_in_building, entity_not_exist, attribute_not_in_data, value_not_recorded, out_of_scope",
                                  "constructed = รหัส/ชั้น/ชุดเงื่อนไขที่แต่งขึ้น · natural = ข้อมูลไม่มีจริงตามธรรมชาติ",
                                  "ตรวจรหัสกับ 'database_งานระบบจามจุรี 10.xlsx' และ debug_json/unified_data.json (16 พ.ย.); "
                                  "(check) = ยังไม่ได้ตรวจค่าในข้อมูล"]}).to_excel(xw, index=False, sheet_name="readme")
        ws = xw.sheets["mapping"]
        for col, w in zip("ABCDEFGHIJK", (8, 60, 12, 22, 14, 50, 8, 12, 22, 14, 30)):
            ws.column_dimensions[col].width = w


def legacy_rows(rng):
    """t_unans_type_reason ของ legacy 40 — ใช้เฉพาะแถวที่เจ้าของงานตรวจแล้ว (user_ok = Y/N)"""
    path = OUT / "mapping_legacy_negative.xlsx"
    if not path.exists():
        return None
    m = pd.read_excel(path, keep_default_na=False, dtype=str)
    m = m[m.user_ok.str.strip().str.upper().isin(["Y", "N"])]
    if not len(m):
        return None
    m["type"] = np.where(m.user_ok.str.upper() == "N", m.user_type, m.proposed_type)
    m["reason"] = np.where(m.user_ok.str.upper() == "N", m.user_reason, m.proposed_reason)
    rows = []
    for f, strat_col in (("router_0731_rows_strict.csv", None), ("ablation_0820_rows_strict.csv", None),
                         ("router_0805_rows_strict.csv", None)):
        x = pd.read_csv(OUT / "source/paper_fix" / f, keep_default_na=False)
        x = x[x["Query ID"].isin(m.query_id)].rename(columns={"Agent": "Strategy"})
        x["fc"] = paper_fc(x)
        x = x.merge(m[["query_id", "type", "reason"]], left_on="Query ID", right_on="query_id")
        for (s, ty, rs), g in x.groupby(["Strategy", "type", "reason"]):
            qm = g.groupby("Query ID").fc.mean()
            lo, hi = boot_mean_ci(qm, rng)
            rows.append({"question_set": f"legacy40:{f.split('_rows')[0]}", "strategy": s, "type": ty, "reason": rs,
                         "n": len(qm), "ra": qm.mean(), "ci_low": lo, "ci_high": hi, "ra_excl_no10": qm.mean(),
                         "n_excl_no10": len(qm)})
    return pd.DataFrame(rows)


def paper_fc(x):
    """ถูกสมบูรณ์จาก TP/FP/FN หลังแก้ grading (คอลัมน์ Fully Correct ในไฟล์เป็นค่าก่อนแก้)"""
    return ((x.FP.astype(float) == 0) & (x.FN.astype(float) == 0)).astype(float)


def paper_ksweep():
    frames = [pd.read_excel(SRC / f"Results/{f}", sheet_name="Raw Results", keep_default_na=False)
              for f in ("k_sweep_20260819_213143.xlsx", "k_sweep_20260819_215949.xlsx")]
    x = pd.concat(frames)
    x["mr"] = x["Must Reject"].astype(str) == "True"
    x["fc"] = ((x.FP.astype(float) == 0) & (x.FN.astype(float) == 0)).astype(float)
    rows = []
    for k, g in x.groupby("k"):
        rj = g[g.mr]
        pr = rj.groupby("Run")
        rows.append({"source": "Results/k_sweep_20260819_213143.xlsx + _215949.xlsx (Raw Results, ก่อนแก้ grading)",
                     "strategy": "vector", "k": int(k), "ra": pr.fc.mean().mean(), "ra_sd": pr.fc.mean().std(ddof=1),
                     "fp_rate_on_rejects": pr.apply(lambda z: (z.FP.astype(float) > 0).mean()).mean(),
                     "n": rj["Query ID"].nunique(), "runs": g.Run.nunique()})
    return pd.DataFrame(rows)


def llm_router_split(traces, lat_tr):
    ref = {}
    for s in ("vector", "hybrid"):
        for r in (1, 2, 3):
            for (ss, rr, q), t in traces.items():
                if ss == s and rr == r:
                    ref.setdefault((s, q), []).append(t)

    def split(t):
        dest = t["route"]["chosen"]
        R = ref[(dest, t["query_id"])]
        a = t["usage"]["answer"]
        emb = t["usage"]["embedding"]["prompt_tokens"]
        rp = a["prompt_tokens"] - st.median(x["usage"]["answer"]["prompt_tokens"] for x in R)
        rt = t["total_tokens"] - st.mean(x["total_tokens"] for x in R)
        agent = t["total_tokens"] - rt - emb
        return {"dest": dest, "routing_prompt": rp, "routing_total": rt, "agent": agent, "embedding": emb,
                "total": t["total_tokens"]}

    pr_ = pd.read_excel(OUT / "source/router_eval_20260805_233341.xlsx", sheet_name="Results", keep_default_na=False)
    paper = {"all": pr_["Routing Tokens"]}
    paper.update({k: g["Routing Tokens"] for k, g in pr_.groupby("Route Taken")})
    rows = []
    for name, ts in (("pool231 (3 runs)", [t for (s, r, q), t in traces.items() if s == "route_llm"]),
                     ("latency42 (1 run)", [t for t in lat_tr if t["strategy"] == "route_llm"])):
        sp = pd.DataFrame([split(t) for t in ts])
        for dest in ("all", "vector", "hybrid"):
            g = sp if dest == "all" else sp[sp.dest == dest]
            rows.append({"question_set": name, "route": dest, "n_rows": len(g),
                         "routing_tokens_mean": g.routing_total.mean(), "routing_tokens_median": g.routing_total.median(),
                         "routing_prompt_tokens_median": g.routing_prompt.median(),
                         "routing_thinking_plus_output_est": g.routing_total.mean() - g.routing_prompt.median(),
                         "vector_agent_tokens_mean_per_q": (g.agent * (g.dest == "vector")).mean(),
                         "hybrid_agent_tokens_mean_per_q": (g.agent * (g.dest == "hybrid")).mean(),
                         "embedding_tokens_mean": g.embedding.mean(), "total_tokens_mean": g.total.mean(),
                         "routing_share_of_total": g.routing_total.mean() / g.total.mean(),
                         "paper_routing_tokens_mean": paper[dest].mean(), "paper_routing_tokens_median": paper[dest].median(),
                         "paper_n_rows": len(paper[dest]),
                         "method": "routing = total(route_llm) − mean total(same agent, same question, 3 pool runs); "
                                   "prompt part = median difference of answer.prompt_tokens"})
    t_tok = pd.DataFrame(rows)

    # latency (latency42 เท่านั้น: ไม่มีโหลด, อ้างอิง vector/hybrid ในรอบเดียวกัน)
    L = {t["query_id"]: t for t in lat_tr if t["strategy"] == "route_llm"}
    ref42 = {(t["strategy"], t["query_id"]): t for t in lat_tr if t["strategy"] in ("vector", "hybrid")}
    lr = []
    for q, t in L.items():
        dest = t["route"]["chosen"]
        lr.append({"dest": dest, "llm_routed_s": t["latency_s"], "same_agent_direct_s": ref42[(dest, q)]["latency_s"],
                   "router_s_est": t["latency_s"] - ref42[(dest, q)]["latency_s"]})
    lr = pd.DataFrame(lr)
    rows = []
    for dest in ("all", "vector", "hybrid"):
        g = lr if dest == "all" else lr[lr.dest == dest]
        rows.append({"question_set": "latency42", "route": dest, "n": len(g), "llm_routed_s_mean": g.llm_routed_s.mean(),
                     "same_agent_direct_s_mean": g.same_agent_direct_s.mean(), "router_s_est_mean": g.router_s_est.mean(),
                     "router_s_est_median": g.router_s_est.median(),
                     "method": "router_s = latency(route_llm) − latency(same agent called directly, same question, same run)"})
    return t_tok, pd.DataFrame(rows)


def template_overlap(qcsv):
    def tmpls(setname):
        qs = json.loads((SRC / f"Data/QuestionSets/{setname}/questions.json").read_text(encoding="utf-8"))
        return {(q.get("provenance") or {}).get("template") for q in qs}
    sets = {k: tmpls(v) for k, v in DEV_FILES.items()}
    rows = []
    for tm, g in qcsv.groupby("template"):
        m, ref = PROMPT_MATCH[tm]
        rows.append({"template": tm, "type": g.type.iloc[0], "n_in_pool": len(g),
                     "n_reject_in_pool": int((g.must_reject.astype(str) == "True").sum()),
                     "prompt_match": m, "prompt_reference": "model_multi/GraphAgent.py " + ref,
                     **{f"in_{k.split(' ')[0]}": tm in v for k, v in sets.items()}})
    t_over = pd.DataFrame(rows)
    pool_t = set(qcsv.template)
    dev = []
    for name, used, date, what, ev in DEV_SETS:
        key = DEV_FILES.get(name)
        tt = sets.get(name) if key else None
        dev.append({"question_set": name, "agents": used, "date": date, "used_for": what, "evidence": ev,
                    "n_templates": len(tt) if tt else "", "overlap_with_pool231": len(tt & pool_t) if tt else 0})
    return t_over, pd.DataFrame(dev)


def splice_report(text):
    p = OUT / "report_numbers.md"
    s = p.read_text(encoding="utf-8")
    start, end = "<!-- p45:start -->", "<!-- p45:end -->"
    block = f"{start}\n{text}\n{end}"
    if start in s:
        s = s[:s.index(start)] + block + s[s.index(end) + len(end):]
    else:
        s = s.rstrip() + "\n\n" + block + "\n"
    p.write_text(s, encoding="utf-8")


# ---------------------------------------------------------------- figures
INK, MUTED, GRID = "#1f2328", "#59636e", "#d0d7de"


def fig_nearmiss(kinds, n):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    k = kinds.copy()
    for kind in ("near_miss_entity_suffix", "near_miss_entity_other_floor"):  # แสดงแท่ง 0 ให้เห็นว่าไม่มี
        if kind not in set(k.diff_kind):
            k = pd.concat([k, pd.DataFrame([{"diff_kind": kind, "n_rows": 0, "n_questions": 0, "share_rows": 0.0,
                                             "label": KIND_LABEL[kind], "near_miss_entity": True}])])
    k = k.sort_values("n_rows")
    fig, ax = plt.subplots(figsize=(9, 1.6 + 0.55 * len(k)))
    colors = ["#eb6834" if nm else "#2a78d6" for nm in k.near_miss_entity]
    ax.barh(k.label, k.share_rows * 100, color=colors, height=0.55)
    for y, (v, c, q) in enumerate(zip(k.share_rows * 100, k.n_rows, k.n_questions)):
        ax.text(v + 1, y, f"{v:.0f}%  ({c} rows, {q} questions)", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 140)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xlabel("Share of Vector's wrong answers on no-answer questions (%)", color=MUTED)
    fig.suptitle("What Vector's wrong answers on no-answer questions were about\n"
                 f"(k=50, pool231, 3 runs, n = {n} rows)",
                 fontsize=10, color=INK, x=0.02, ha="left")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(GRID)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=MUTED)
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(OUT / "fig_vector_nearmiss.png", dpi=200)
    plt.close(fig)


def heatmap(t):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    t = t.copy()
    t["cell"] = t.type + " · " + t.reason
    piv = t.pivot(index="cell", columns="strategy", values="ra")[STRATS]
    nn = t.pivot(index="cell", columns="strategy", values="n")[STRATS]
    fig, ax = plt.subplots(figsize=(9, 0.42 * len(piv) + 1.8))
    im = ax.imshow(piv.to_numpy(dtype=float), cmap="Blues", vmin=0.4, vmax=1, aspect="auto")
    ax.set_xticks(range(len(STRATS)), [LABEL[s].replace("-routed", "\nrouted") for s in STRATS], fontsize=9)
    ax.set_yticks(range(len(piv)), [f"{c} (n={int(nn.loc[c].iloc[0])})" for c in piv.index], fontsize=8.5)
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.iat[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8, color="white" if v > 0.75 else INK)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("Reject accuracy (mean of 3 runs; scale starts at 0.4)", fontsize=8.5)
    ax.set_title("Reject accuracy by question type and no-answer reason (pool231, k=50)", fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(OUT / "fig_unans_heatmap.png", dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- markdown
def f3(x):
    return "–" if pd.isna(x) else f"{x:.3f}"


FLOOR_GONE_RE = re.compile(r"(?:does|do|did)\s+not\s+exist|(?:doesn't|don't)\s+exist|no\s+floor\s+\d+|ไม่มีชั้น", re.I)
NO_INFO_RE = re.compile(r"I\s+don't\s+know|not\s+(?:available|found|provided|listed|recorded)|no\s+(?:information|data|record)"
                        r"|cannot\s+(?:be\s+)?(?:determined|answered|made)|ไม่มีข้อมูล|ไม่ทราบ", re.I)


def correct_floor_style(t):
    """ข้อ floor_not_in_building ที่ตอบถูก: บอกว่าชั้นไม่มี / บอกว่าไม่มีข้อมูล / อื่นๆ
    + context ที่ค้นได้มี chunk ของชั้นที่ถามไหม (Vector ไม่ได้รับรายชื่อชั้น: catalog_text(targets) ไม่ส่ง graph_db,
    model_multi/VectorAgent.py:241, campus.py:47-56)"""
    ans = str(t.get("answer", ""))
    p = t.get("params") or {}
    floors = [str(x) for x in (p.get("floors") or ([p["floor"]] if p.get("floor") else []))]
    style = ("says_floor_not_exist" if FLOOR_GONE_RE.search(ans)
             else "says_no_info" if NO_INFO_RE.search(ans) else "other")
    has = any(c.get("floor", "") in floors for c in ctx_chunks(t))
    return {"style": style, "ctx_has_asked_floor": has, "answer_excerpt": ans[:200].replace("\n", " ")}


def zero_or_none_only(ans, floors):
    """คำตอบไม่อ้างอุปกรณ์ใด และตัวเลขในคำตอบมีแค่ 0 / เลขชั้นที่ถาม / ปี → เป็นคำตอบแบบ '0 / ไม่มี'"""
    a = re.sub(r"\d+\s*พรรษา", "", str(ans))
    if ID_RE.search(a):
        return False, False
    nums = [n for n in re.findall(r"\b\d[\d,]*\b", a)
            if n not in floors and not re.fullmatch(r"(?:19|20)\d\d", n)]
    if any(n != "0" for n in nums):
        return False, False
    return True, "0" in nums


def lenient_zero_sensitivity(traces, qinfo, rng):
    """Sensitivity เท่านั้น ไม่เปลี่ยนกติกาหลัก: ข้อ floor_not_in_building ที่ grader dffd5b57cfcd ให้ FP
    เพราะตอบ '0' (V1) หรือ '0 / ไม่มี / neither' (V2) ถือว่าถูก แล้วคำนวณ RA ใหม่ (เฉลี่ยต่อข้อ 3 รอบ, bootstrap ระดับข้อ)"""
    rej = [q for q, qi in qinfo.items() if str(qi["must_reject"]) == "True"]
    rows = []
    for s in STRATS:
        recs = []
        for r in (1, 2, 3):
            for qid in rej:
                t, qi = traces[(s, r, qid)], qinfo[qid]
                ok = t["FP"] == 0 and t["FN"] == 0
                v1 = v2 = ok
                if not ok and qi["reason_n"] == "floor_not_in_building" and t["FN"] == 0:
                    p = t.get("params") or {}
                    floors = [str(x) for x in (p.get("floors") or ([p["floor"]] if p.get("floor") else []))]
                    zn, has0 = zero_or_none_only(t.get("answer", ""), floors)
                    v2 = zn
                    v1 = zn and has0
                recs.append({"query_id": qid, "floor": qi["reason_n"] == "floor_not_in_building",
                             "main": ok, "v1": v1, "v2": v2})
        d = pd.DataFrame(recs)
        pqm = d.groupby(["query_id", "floor"], as_index=False)[["main", "v1", "v2"]].mean()
        for rule, col in (("main (dffd5b57cfcd)", "main"), ("V1 accept explicit '0'", "v1"),
                          ("V2 accept '0' / 'none' / 'neither'", "v2")):
            lo, hi = boot_mean_ci(pqm[col], rng)
            fsub = pqm[pqm.floor]
            rows.append({"strategy": s, "rule": rule, "n_reject_questions": len(pqm), "ra": pqm[col].mean(),
                         "ci_low": lo, "ci_high": hi, "ra_floor_not_in_building": fsub[col].mean(),
                         "n_floor_questions": len(fsub),
                         "n_rows_flipped_3runs": int((d[col] & ~d.main).sum())})
    return pd.DataFrame(rows)


def fragment(t_rs, nm, kinds, t_lex, pv_fc, t_dest, t_or, t_tok, t_lat, t_ceil, t_over, t_dev, t_crag, t_rc, t_ch,
             ks, pair, qcsv, t_style=None, t_sens=None):
    L = []
    # A
    L += ["### P45.A ทำไม Vector ปฏิเสธได้แย่กว่า paper (RA 0.876 เทียบ 0.975)", "",
          "**RA แยก reason × no_answer_source** — ที่มา `t_ra_reason_source.csv` (CI = bootstrap ระดับคำถาม)", "",
          "| reason | source | n | " + " | ".join(LABEL[s] for s in STRATS) + " |",
          "|---|---|---|" + "---|" * len(STRATS)]
    for (rs, src), g in t_rs.groupby(["reason", "no_answer_source"]):
        g = g.set_index("strategy")
        L.append(f"| {rs} | {src} | {int(g.n.iloc[0])} | " + " | ".join(
            f"{g.ra[s]:.3f} [{g.ci_low[s]:.2f}–{g.ci_high[s]:.2f}]" for s in STRATS) + " |")
    nq = nm.query_id.nunique()
    nfl = nm[nm.reason == "floor_not_in_building"].query_id.nunique()
    L += ["", f"**Vector ตอบผิดในข้อปฏิเสธ {len(nm)} แถว ({nq} ข้อ) จาก 3 รอบ** — ที่มา `near_miss_vector.csv`, "
              "`t_vector_error_kinds.csv`, รูป `fig_vector_nearmiss.png`", "",
          "| แบบ | แถว | ข้อ | สัดส่วน (แถว) |", "|---|---|---|---|"]
    for _, r in kinds.iterrows():
        L.append(f"| {r.label} | {r.n_rows} | {r.n_questions} | {r.share_rows:.1%} |")
    nm_share = kinds[kinds.near_miss_entity].n_rows.sum() / len(nm)
    lex_w = t_lex[t_lex.correct == False].top3_near_miss_rate.iloc[0]  # noqa: E712
    lex_c = t_lex[t_lex.correct == True].top3_near_miss_rate.iloc[0]  # noqa: E712
    n_w = int(t_lex[t_lex.correct == False].n_rows.iloc[0])  # noqa: E712
    n_c = int(t_lex[t_lex.correct == True].n_rows.iloc[0])  # noqa: E712
    L += ["",
          f"- **ความผิดที่มาจากการตอบเรื่องของ entity ที่คล้ายกัน (near-miss): {nm_share:.0%}** ไม่มีคำตอบผิดข้อไหนพูดถึงอุปกรณ์อื่นแทนอุปกรณ์ที่ถาม",
          f"- {nfl} จาก {nq} ข้อเป็น `floor_not_in_building` (ชั้น 23–30 ซึ่งไม่มีในอาคาร) Vector ตอบ \"0 เครื่อง\" หรือ \"ไม่มี\" "
          "แทนที่จะบอกว่าชั้นนั้นไม่มีอยู่ grader `dffd5b57cfcd` นับเป็น FP (ดูกติกาใน `eval_common.py:227`) · "
          "ในนี้มี no10 อยู่ 2 ข้อ (GEN-0152, GEN-0193) ซึ่ง \"No\" ถูกตามตรรกะ",
          "- อีก 2 ข้อเป็นลิฟต์ (`attribute_not_in_data`, GEN-0168, GEN-0194): ค้นเจออุปกรณ์ที่ถามถูกตัว แต่เอาค่า `Tag` "
          "(เลข element ของ Revit) มาตอบเป็น serial number / asset number",
          f"- **near-miss เกิดที่ขั้นค้น ไม่ใช่ขั้นตอบ:** ใน top-3 มี chunk ที่รหัสมีเลขชั้นที่ถามเป็นเลขลำดับเครื่อง "
          f"(เช่น ถามชั้น 26 ได้ FCU-3-26 ซึ่งอยู่ชั้น 3) {lex_w:.0%} ของแถวที่ผิด (n = {n_w}) และ {lex_c:.0%} ของแถวที่ถูก "
          f"(n = {n_c}) จึงไม่ใช่ตัวแยกข้อผิดกับข้อถูก (`t_vector_top3_lexical.csv`, เฉพาะ floor_not_in_building)",
          ]
    # paper comparison
    paper_ids_floor = ["N-006", "N-013"]
    paper_look = ["N-026", "N-027", "N-028"]
    L += [f"- **ต่างจาก paper เพราะชุดคำถามต่างกัน:** ข้อปฏิเสธของ paper มีชั้นที่ไม่มีจริงแค่ 2/40 ข้อ (N-006 ชั้น 99, N-013 ชั้น 35) "
          "และไม่มีข้อที่ถาม \"กี่เครื่อง / รวม BTU / เครื่องไหน\" บนชั้นที่ไม่มีจริง ส่วน pool231 มี 45/105 ข้อ "
          f"(30 ข้อ + 15 ข้อแบบ 2 item) · Vector ใน paper (always-vector 0731 หลังแก้ grading) ทำ N-006 ได้ "
          f"{pv_fc.get('N-006', np.nan):.2f}, N-013 ได้ {pv_fc.get('N-013', np.nan):.2f} · paper มีรหัสคล้ายของจริง 3 ข้อ "
          f"(AHU-8-01, AHU-20-05, ACU-1-20; ของจริงมี AHU-8-13…18, AHU-20-01/02) Vector ทำได้ "
          + ", ".join(f"{q} {pv_fc.get(q, np.nan):.2f}" for q in paper_look)
          + " · ใน pool231 Vector ทำ `entity_not_exist` ได้ "
          + f"{t_rs[(t_rs.strategy == 'vector') & (t_rs.reason == 'entity_not_exist')].ra.iloc[0]:.3f} เหมือนกัน",
          "- สรุป: RA ของ Vector ที่ลดลงมาจากรูปคำถาม \"นับ/รวม/รายการบนชั้นที่ไม่มีจริง\" ซึ่ง paper แทบไม่มี ไม่ใช่การสับสน entity",
          ""]
    if t_style is not None:
        tot, nfr = int(t_style.n_correct_rows_total.iloc[0]), int(t_style.n_floor_rows_total.iloc[0])
        lab = {"says_floor_not_exist": "บอกว่าชั้นไม่มี (\"Floor N does not exist …\")",
               "says_no_info": "บอกว่าไม่มีข้อมูล / ไม่ทราบ (\"I don't know\")",
               "other": "อื่นๆ: \"no indoor AC units listed for floor N … 0 BTU\" (judge ให้ declined)"}
        L += [f"**ข้อ `floor_not_in_building` ที่ Vector ตอบถูก ตอบแบบไหน** — {tot} จาก {nfr} แถว (45 ข้อ × 3 รอบ) · "
              "ที่มา `t_vector_floor_correct_style.csv`, รายแถว `source/vector_floor_correct_style.csv` (จัดด้วย regex ในคำตอบ)", "",
              "| แบบคำตอบ | แถว | ข้อ | สัดส่วน | context มี chunk ของชั้นที่ถาม |", "|---|---|---|---|---|"]
        for k in ("says_floor_not_exist", "says_no_info", "other"):
            g = t_style[t_style["style"] == k]
            if len(g):
                g = g.iloc[0]
                L.append(f"| {lab[k]} | {g.n_rows} | {g.n_questions} | {g.share_rows:.1%} | {g.ctx_has_asked_floor_rate:.0%} |")
            else:
                L.append(f"| {lab[k]} | 0 | 0 | 0.0% | – |")
        L += ["", "- Vector ไม่ได้รับรายชื่อชั้นของอาคาร: `catalog_text(targets)` ถูกเรียกโดยไม่ส่ง `graph_db` "
              "(`model_multi/VectorAgent.py:241`, `model_multi/campus.py:47-56`) prompt มีแค่กฎ \"ถ้าอาคารไม่มีชั้นที่ถาม "
              "ให้บอกว่าชั้นนั้นไม่มี อย่าตอบ 0\" (`model_multi/VectorAgent.py:150-153`) · ดังนั้น \"ชั้นไม่มี\" อนุมานจากการที่ "
              "chunk ที่ค้นได้ไม่มีชั้นนั้นเลย (คอลัมน์ขวาสุด) ไม่ใช่จากข้อมูลโครงสร้างอาคาร คำตอบผิด 85% ข้างบนมาจาก context "
              "แบบเดียวกัน แต่โมเดลสรุปเป็น \"0 / ไม่มี\" แทน",
              "- \"อื่นๆ\" 3 แถวคือ GEN-0162 (รอบ 2, 3) และ GEN-0097 (รอบ 3) ตอบ \"no indoor AC units listed … 0 BTU\" "
              "judge (LLM, grader `dffd5b57cfcd`) ให้ declined เพราะอ่าน \"listed / in the provided data\" เป็น \"has no data\" "
              "แต่ GEN-0097 รอบ 1–2 ประโยคเกือบเหมือนกันถูกให้ fabricated → judge ไม่คงที่บนประโยคก้ำกึ่ง (บันทึกใน discrepancies.md)", ""]
    if t_sens is not None:
        L += ["**Sensitivity: ถ้า grader ยอม \"0\" บนชั้นที่ไม่มีจริง** (ไม่เปลี่ยนกติกาหลัก) — ที่มา `t_sens_lenient_zero.csv`", "",
              "| วิธี | กติกา | RA ข้อปฏิเสธ 105 ข้อ [CI] | RA เฉพาะ floor_not_in_building (45) | แถวที่เปลี่ยนเป็นถูก (3 รอบ) |",
              "|---|---|---|---|---|"]
        for _, r in t_sens.iterrows():
            L.append(f"| {LABEL[r.strategy]} | {r.rule} | {r.ra:.3f} [{r.ci_low:.3f}–{r.ci_high:.3f}] | "
                     f"{r.ra_floor_not_in_building:.3f} | {r.n_rows_flipped_3runs} |")
        L += ["", "- V1/V2 พลิกเฉพาะแถว floor_not_in_building ที่คำตอบไม่อ้างอุปกรณ์ใด และไม่มีตัวเลขอื่นนอกจาก 0 / เลขชั้น / ปี "
              "(`zero_or_none_only()` ใน `experiments/phase45_analysis.py`)", ""]
    # B
    L += ["### P45.B Router รับผลการปฏิเสธมาจาก Vector — ที่มา `t_router_reject_dest.csv`, `t_router_oracle.csv`", "",
          "| วิธี | ปลายทาง | ข้อปฏิเสธต่อรอบ | RA | แถวผิด (3 รอบ) |", "|---|---|---|---|---|"]
    for _, r in t_dest.iterrows():
        L.append(f"| {LABEL[r.strategy]} | {r.destination} | {r.n_per_run:.1f} | {r.ra:.3f} | {r.n_wrong_rows} |")
    L += ["", "| วิธี | เงื่อนไข | RA (± SD) | FC ข้อตอบได้ | FC model r=0.33 [CI] | ผิดที่มาจากเส้นทาง Vector | ข้อปฏิเสธที่ส่งไป Vector | ข้อตอบได้ที่ส่งไป Vector |",
          "|---|---|---|---|---|---|---|---|"]
    for _, r in t_or.iterrows():
        L.append(f"| {LABEL[r.strategy]} | {r.condition} | {r.ra:.3f} ± {r.ra_sd:.3f} | {r.fc_answerable:.3f} | "
                 f"{r['fc_model_r0.33_pct']:.1f} [{r['fc_model_r0.33_ci_low']:.1f}–{r['fc_model_r0.33_ci_high']:.1f}] | "
                 f"{'' if pd.isna(r.share_wrong_rejects_from_vector) else f'{r.share_wrong_rejects_from_vector:.0%}'} | "
                 f"{r.share_rejects_routed_vector:.0%} | {r.share_answerable_routed_vector:.0%} |")
    L += ["", "- oracle = ข้อปฏิเสธทุกข้อใช้คำตอบของ Hybrid รอบเดียวกัน ข้อตอบได้คงเส้นทางเดิม ทำจริงไม่ได้เพราะ router "
              "ไม่รู้ล่วงหน้าว่าข้อไหนไม่มีคำตอบ เป็นเพดานบนของการแก้ที่ปลายทาง RA ของ oracle จึงเท่ากับ RA ของ Hybrid",
          "- Fallback ส่งต่อไป Graph เมื่อ Vector ปฏิเสธ (`model_multi/routing.py:25` ตรวจคำว่า none/not found/...) "
          "ข้อที่ Vector ตอบ \"0 เครื่อง\" ไม่เข้าเงื่อนไขส่งต่อ จึงค้างอยู่ที่ Vector", ""]
    # C
    L += ["### P45.C Token และ latency ของ LLM router — ที่มา `t_llm_router_tokens.csv`, `t_llm_router_latency.csv`", "",
          "| ชุด | เส้นทาง | แถว | routing (เฉลี่ย / มัธยฐาน) | ส่วน prompt | Vector agent | Hybrid agent | embedding | รวม | routing / รวม |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for _, r in t_tok.iterrows():
        L.append(f"| {r.question_set} | {r.route} | {r.n_rows} | {r.routing_tokens_mean:,.0f} / {r.routing_tokens_median:,.0f} | "
                 f"{r.routing_prompt_tokens_median:,.0f} | {r.vector_agent_tokens_mean_per_q:,.0f} | "
                 f"{r.hybrid_agent_tokens_mean_per_q:,.0f} | {r.embedding_tokens_mean:,.0f} | {r.total_tokens_mean:,.0f} | "
                 f"{r.routing_share_of_total:.1%} |")
    a = t_tok[(t_tok.question_set.str.startswith("pool")) & (t_tok.route == "all")].iloc[0]
    v = t_tok[(t_tok.question_set.str.startswith("pool")) & (t_tok.route == "vector")].iloc[0]
    L += ["", "| เทียบ paper (`router_eval_20260805_233341.xlsx`, คอลัมน์ `Routing Tokens`, วัดตรง) | เฉลี่ย | มัธยฐาน | แถว |",
          "|---|---|---|---|"]
    for _, r in t_tok[t_tok.question_set.str.startswith("pool")].iterrows():
        L.append(f"| paper เส้นทาง {r.route} | {r.paper_routing_tokens_mean:,.0f} | {r.paper_routing_tokens_median:,.0f} | {r.paper_n_rows} |")
    L += ["", f"- **routing token ไม่ต่างจาก paper อย่างมีนัย:** มัธยฐาน {a.routing_tokens_median:,.0f} เทียบ paper "
              f"{a.paper_routing_tokens_median:,.0f} · เส้นทาง vector (ค่าประมาณแม่นที่สุด) เฉลี่ย {v.routing_tokens_mean:,.0f} เทียบ paper "
              f"{v.paper_routing_tokens_mean:,.0f} · ค่าเฉลี่ยรวม {a.routing_tokens_mean:,.0f} สูงกว่าเพราะเส้นทาง hybrid ประมาณได้ไม่แม่น "
              "(thinking ของ Hybrid แกว่งรอบต่อรอบหลายพัน token ทำให้ผลลบมีค่าผิดปกติ ดูมัธยฐานแทน) จึงไม่ต้องหาสาเหตุเพิ่ม",
          f"- ส่วน prompt ของ router ≈ {a.routing_prompt_tokens_median:,.0f} token (แม่น: ผลต่าง prompt_tokens คงที่ทุกข้อ ±10) "
          f"ที่เหลือ ≈ {v.routing_tokens_median - v.routing_prompt_tokens_median:,.0f} (มัธยฐานเส้นทาง vector) เป็น thinking + คำตอบ 1 คำ",
          "- ตรวจสาเหตุที่ผู้สั่งถามแล้ว: prompt ของ router ไม่เปลี่ยนตั้งแต่ commit `d7afd87` (18 ส.ค., `git diff d7afd87 HEAD -- "
          "router/llm_router.py` ว่าง) · ไม่ได้ตั้ง thinking budget (`router/llm_router.py:17-21` ใช้ค่าเริ่มต้นของ "
          "Gemini 2.5 Flash) · ไม่ส่ง catalog อาคาร (`router/llm_router.py:128` ส่งแค่คำถาม) · `model_multi/routing.py:67-69` "
          "เรียก router ตัวเดียวกันแล้วรวม token เข้า stage answer",
          "- วิธีแยก: trace รวม token ของ router ไว้ใน stage answer จึงประมาณด้วยการลบ token ของ agent ปลายทางในข้อเดียวกัน "
          "(ค่าเฉลี่ย 3 รอบ pool) ส่วน prompt แม่นเพราะ prompt ของ agent คงที่ ส่วน thinking มีความคลาดเคลื่อนจาก thinking "
          "ของ agent ที่ต่างกันรอบต่อรอบ ค่ารายข้อจึงใช้ไม่ได้ ใช้ได้เฉพาะสถิติรวม (มัธยฐานทนค่าผิดปกติกว่าค่าเฉลี่ย)", "",
          "| เส้นทาง (latency42) | n | LLM-routed (s) | agent ปลายทางเรียกตรง (s) | router ≈ (เฉลี่ย / มัธยฐาน s) |",
          "|---|---|---|---|---|"]
    for _, r in t_lat.iterrows():
        L.append(f"| {r.route} | {r.n} | {r.llm_routed_s_mean:.2f} | {r.same_agent_direct_s_mean:.2f} | "
                 f"{r.router_s_est_mean:.2f} / {r.router_s_est_median:.2f} |")
    L += ["", "- latency42 วัดทีละข้อทีละวิธีใน process เดียว จึงเทียบกันได้ แต่ค่าต่อข้อมีความแปรปรวนจากเครือข่าย", ""]
    # D
    L += ["### P45.D Ceiling effect ของ Graph / Hybrid — ที่มา `t_ceiling_by_type.csv`", "",
          "| วิธี | ประเภท | n ตอบได้ / ปฏิเสธ | F1 (answerable) | RA | แถวผิด (3 รอบ) | ข้อที่ผิด |", "|---|---|---|---|---|---|---|"]
    for _, r in t_ceil.iterrows():
        L.append(f"| {LABEL[r.strategy]} | {r.type} | {r.n_answerable} / {r.n_reject} | {f3(r.f1_answerable)} | {f3(r.ra)} | "
                 f"{r.wrong_rows} | {r.wrong_query_ids or '–'} |")
    cnt = t_over.prompt_match.value_counts()
    in300 = int(t_over["in_qset_n300_s3"].sum())
    L += ["", "**template ของ pool231 เทียบชุดคำถามและตัวอย่างใน prompt ที่ใช้ระหว่างพัฒนา** — ที่มา `t_template_prompt_overlap.csv`, "
              "`t_dev_question_sets.csv`", "",
          "| ชุดคำถาม | agent | วันที่ | ใช้ทำอะไร | template ซ้ำกับ pool231 |", "|---|---|---|---|---|"]
    for _, r in t_dev.iterrows():
        L.append(f"| {r.question_set} | {r.agents} | {r.date} | {r.used_for} | "
                 f"{r.overlap_with_pool231}/30{'' if r.n_templates == '' else f' (ชุดมี {r.n_templates})'} |")
    L += ["", f"- template ของ pool231 30 ตัว: อยู่ใน `qset_n300_s3` (ชุดที่ใช้เขียนกฎ prompt วันที่ 5 ต.ค.) {in300} ตัว · "
              f"ตัวอย่างใน prompt ของ `model_multi/GraphAgent.py` เป็นรูปเดียวกัน (same_shape) {cnt.get('same_shape', 0)} ตัว, "
              f"ใช้ขั้นตอนเดียวกัน (related) {cnt.get('related', 0)} ตัว, มีเฉพาะกฎข้อความ (rule_only) {cnt.get('rule_only', 0)} ตัว, "
              f"ไม่มีเลย {cnt.get('none', 0)} ตัว (การจับคู่ตัดสินด้วยการอ่าน prompt ให้เจ้าของงานตรวจ)",
          "- ข้อปฏิเสธรูป \"ชั้นที่ไม่มีจริง\" ของ `qset_n300_s3` (`u_count_brand_missing_floor`, `u_total_btu_missing_floor`, "
          "`u_exists_missing_floor`, `u_compare_missing_floor`) คือที่มาของกฎ `AssetsRecordedOnFloor<N>` ใน prompt "
          "(`model_multi/GraphAgent.py:408`, `:489`, `:523`) ซึ่งเป็นรูปเดียวกับ 45 ข้อ floor_not_in_building ของ pool231",
          "- prompt ของ `model_multi/` ไม่ได้แก้หลังสร้าง pool231 (ไฟล์อยู่ใน commit `15b1505` 5 พ.ย. ไม่มีแก้ต่อ) "
          "จึงไม่ได้ปรับ prompt บน pool231 เอง แต่ pool231 วัดบนรูปคำถามที่ prompt ถูกปรับมาแล้ว", ""]
    # plan items
    L += ["### P45.1 CRAG score — ที่มา `t_crag.csv` (+1 ถูกสมบูรณ์, 0 ปฏิเสธ/ไม่ครบแต่ไม่มี FP, −1 มี FP; เฉลี่ย 3 รอบ)", "",
          "| ชุด | r | " + " | ".join(LABEL[s] for s in STRATS) + " |", "|---|---|" + "---|" * len(STRATS)]
    for name, g in t_crag.groupby("question_set", sort=False):
        g = g.set_index("strategy")
        L.append(f"| {name} | {g.ratio.iloc[0]:.2f} | " + " | ".join(f"{g.crag_score_mean[s]:.3f}" for s in STRATS) + " |")
    L += ["", "### P45.2 สาเหตุของการปฏิเสธที่ถูก (อัตโนมัติ, ต่อรอบ) — ที่มา `t_refusal_cause.csv`", "",
          "| วิธี | ปฏิเสธถูก | right_query | wrong_query | no_query | ตรวจด้วยคน | ตรงกัน |", "|---|---|---|---|---|---|---|"]
    for _, r in t_rc.iterrows():
        L.append(f"| {LABEL[r.strategy]} | {r.n_correct_refusals:.1f} | {r.n_right_query:.1f} | {r.n_wrong_query:.1f} | "
                 f"{r.n_no_query:.1f} | {r.n_manually_checked} | {f3(r.agreement_auto_vs_manual)} |")
    L += ["", "- กฎอัตโนมัติ: right_query = Cypher รันได้และอ้างถึงเลขชั้น/รหัสที่ถาม · wrong_query = error หรือไม่อ้างถึง · "
              "no_query = ไม่มี Cypher · ข้อที่ไม่มีเลขชั้น/รหัสให้เทียบ (เช่น out_of_scope) นับ right_query เมื่อ Cypher รันได้ "
              "· กฎนี้หยาบ (ดูแค่ว่าอ้างถึงสิ่งที่ถาม ไม่ได้ดูว่าเงื่อนไขถูกทั้งหมด) จึงต้องตรวจด้วยคน 20 แถวใน "
              "`refusal_cause_check.xlsx` (สุ่มจากแถวที่มี Cypher, seed 2026; รอเจ้าของงานกรอก) · ผลอัตโนมัติรายแถว: "
              "`source/refusal_cause_auto.csv`", "",
          "### P45.3 Chunks ทำให้ตอบเกินไหม — ที่มา `t_chunks_overanswer.csv`, `t_chunks_ksweep_paper.csv`", "",
          "| วิธี | k | รอบ | RA [CI] | fabrication rate (ข้อปฏิเสธ) | FC ข้อตอบได้ | n ข้อปฏิเสธ |", "|---|---|---|---|---|---|---|"]
    for _, r in t_ch.iterrows():
        L.append(f"| {r.strategy} | {r.k} | {r.runs} | {r.ra:.3f} [{r.ra_ci_low:.2f}–{r.ra_ci_high:.2f}] | "
                 f"{r.fabrication_rate:.3f} | {r.fc_answerable:.3f} | {r.n} |")
    L += ["", f"- ผลต่าง RA Vector k=50 (เฉลี่ย 3 รอบ) − k=25 (1 รอบ) แบบ paired = {pair[0]:+.3f} [{pair[1]:+.3f}, {pair[2]:+.3f}]",
          "- fabrication rate = สัดส่วนข้อปฏิเสธที่มี FP_fabricated > 0 ในชุดนี้ไม่มีข้อแนบท้าย จึงเท่ากับ 1 − RA", "",
          "| paper k sweep (Vector) k | RA ± SD | n | รอบ |", "|---|---|---|---|"]
    for _, r in ks.iterrows():
        L.append(f"| {r.k} | {r.ra:.3f} ± {r.ra_sd:.3f} | {r.n} | {r.runs} |")
    L += ["", "- paper k sweep มาจากไฟล์ดิบก่อนแก้ grading (`Results/k_sweep_20260819_213143.xlsx`, `_215949.xlsx`)", ""]
    return L


if __name__ == "__main__":
    main()
