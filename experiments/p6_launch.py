"""
รันการทดลองหลายอาคาร (เฟส 6 ขั้น 3, synthetic buildings) ด้วย evaluator_multi.py แบบมีด่านกัน — รันได้เมื่อเจ้าของงานอนุมัติเท่านั้น

  python experiments/p6_launch.py <set> <config> <runs...> [--dry-run]
    set     pool231 | latency42 | cross60
    config  s01 = {01} · s0102 = {01,02} · s010203 = {01,02,03} · own = workspace_ids ของแต่ละข้อ (ใช้กับ cross60)
  ตัวอย่าง: python experiments/p6_launch.py latency42 s0102 1 2 3
           python experiments/p6_launch.py cross60 own 1 --dry-run

ด่านก่อนรัน (ทุกรอบ, ไม่เรียก LLM): Neo4j READ นับ node ของทุกอาคารที่จะค้น (ต้อง > 0) · store รวมมีทุกอาคารที่จะค้น
  · NODE KEY มีอยู่ — ไม่ผ่าน = หยุดทันที (exit 3)
ด่านระหว่างรัน (ทุก 20 วินาที): log มี "Neo4j Connection Failed" = หยุด (exit 4) · agent error > 5% ของแถวที่เสร็จ
  (เมื่อ ≥ 20 แถวหรือจบรอบ, ปรับด้วย --err-limit) = หยุด (exit 5) · --budget <USD>: ค่า agent จริง + grader ค่าบน ของชุดจริงสะสม
  เกิน = หยุด (exit 6) · --cost-note <USD>: เกิน = บันทึกใน launch JSON ไม่หยุด · process ใดจบด้วย exit ≠ 0 = หยุดไม่รันรอบถัดไป (exit 7)
ทุกรอบใช้ --top-k 50 (เท่าเฟส 4/5) · trace บันทึก chunk ต่ออาคาร, อาคารเป้าหมายที่ได้ 0 chunk, Cypher ที่ฝังรายชื่ออาคาร
บันทึก: Results/report2/p6/launch_<set>_<config>_run<N>.json · log ของแต่ละ process ใน Results/report2/logs/
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC))
LOGS = SRC / "Results/report2/logs"
OUT = SRC / "Results/report2/p6"
STRATS = ["vector", "graph", "hybrid", "route_fallback", "route_llm", "route_keyword"]
SETS = {"pool231": "Data/QuestionSets/qset_pool231_s2026/questions.json",
        "latency42": "Data/QuestionSets/qset_latency42_from_pool231_s2026/questions.json",
        "cross60": "Data/QuestionSets/qset_cross_n60_s21/questions.json"}
CONFIGS = {"s01": ["chamchuri_01"], "s0102": ["chamchuri_01", "chamchuri_02"],
           "s010203": ["chamchuri_01", "chamchuri_02", "chamchuri_03"], "own": None}
ERR_LIMIT, MIN_ROWS, POLL, TOP_K = 0.05, 20, 20, 50
BUDGET = None  # USD สะสมของชุดจริง (--budget) · นับทุกรอบ r2_p6_{pool231,cross60}_* (ไม่นับ smoke latency42)
COST_NOTE = None  # --cost-note <USD>: ยอดสะสมเกิน = บันทึก cost_note_crossed ใน launch JSON ไม่หยุด
GRADER_USD_PER_UNIQUE_ANSWER = 0.0028  # ค่าบนของช่วงที่ประมาณจากเฟส 5 (grader ไม่บันทึก token)


def batch_cost():
    """(agent USD จริงจาก usage, grader USD ประมาณค่าบน) ของทุกแถวในชุดจริงที่รันแล้ว"""
    from evaluator_multi import compute_cost_fields
    agent, uniq = 0.0, set()
    for f in list((SRC / "Results/multi").glob("r2_p6_pool231_*/trace.jsonl")) + list((SRC / "Results/multi").glob("r2_p6_cross60_*/trace.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            t = json.loads(line)
            agent += compute_cost_fields(t["usage"])["Cost (USD)"]
            uniq.add((t["question"], t["answer"]))
    return agent, len(uniq) * GRADER_USD_PER_UNIQUE_ANSWER


def preflight(search_ws):
    """→ (ok, รายละเอียด) · อ่านอย่างเดียว"""
    from dotenv import load_dotenv
    from neo4j import READ_ACCESS, GraphDatabase
    import vector_campus
    from model_multi import campus
    load_dotenv(SRC / ".env")
    rec = {}
    try:
        d = GraphDatabase.driver(os.getenv("NEO4J_URI"), auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))
        with d.session(default_access_mode=READ_ACCESS) as s:
            rec["nodes"] = {w: s.run("MATCH (n) WHERE n.workspace_id = $w RETURN count(n) AS c", w=w).single()["c"] for w in search_ws}
            rec["node_key"] = any(r["type"] == "NODE_KEY" for r in s.run("SHOW CONSTRAINTS YIELD type RETURN type"))
        d.close()
    except Exception as e:  # noqa: BLE001
        return False, {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    man = vector_campus.load_manifest(campus.CAMPUS_VECTOR_PATH)
    rec["vector_ws"] = sorted(man["workspaces"])
    rec["campus_index_sha256"] = man.get("index_sha256")
    ok = all(v > 0 for v in rec["nodes"].values()) and rec["node_key"] and set(search_ws) <= set(man["workspaces"])
    return ok, rec


def rows_and_errors(names):
    rows = errs = 0
    for n in names:
        p = SRC / "Results/multi" / n / "trace.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                rows += 1
                errs += str(json.loads(line).get("answer", "")).startswith("Error")
    return rows, errs


def one_run(qset, cfg, r, date, dry):
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    qpath = SRC / SETS[qset]
    qs = json.loads(qpath.read_text(encoding="utf-8"))
    search_ws = CONFIGS[cfg] or sorted({w for q in qs for w in q["workspace_ids"]})
    rec = {"set": qset, "config": cfg, "run": r, "search_workspaces": search_ws, "questions": len(qs),
           "label": "synthetic buildings", "started": datetime.now().isoformat(timespec="seconds"), "top_k": TOP_K}
    ok, pf = preflight(search_ws)
    rec["preflight"] = pf
    print(f"[{qset} {cfg} run {r}] preflight {'ok' if ok else 'FAILED'}: {pf}", flush=True)
    if not ok:
        rec["status"] = "stopped_preflight"
        return rec, 3
    names = [f"r2_p6_{qset}_{cfg}_{s}_run{r}_{date}" for s in STRATS]
    rec["names"] = names
    if dry:
        rec["status"] = "dry_run"
        cmd = [sys.executable, "evaluator_multi.py", "--questions", SETS[qset], "--name", names[0], "--strategies", STRATS[0],
               "--top-k", str(TOP_K)] + (["--search-workspaces", ",".join(CONFIGS[cfg])] if CONFIGS[cfg] else [])
        print("dry run — คำสั่งตัวอย่าง:", " ".join(cmd), flush=True)
        return rec, 0
    procs = []
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for s, name in zip(STRATS, names):
        cmd = [sys.executable, "evaluator_multi.py", "--questions", SETS[qset], "--name", name, "--strategies", s, "--top-k", str(TOP_K)]
        if CONFIGS[cfg]:
            cmd += ["--search-workspaces", ",".join(CONFIGS[cfg])]
        lo, le = open(LOGS / f"{name}.log", "w", encoding="utf-8"), open(LOGS / f"{name}.err.log", "w", encoding="utf-8")
        procs.append(subprocess.Popen(cmd, cwd=SRC, stdout=lo, stderr=le, env=env))
        with open(LOGS / "launched.tsv", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}\t{procs[-1].pid}\t{name}\n")
    code = 0
    while True:
        time.sleep(POLL)
        if any("Neo4j Connection Failed" in (LOGS / f"{nm}.log").read_text(encoding="utf-8", errors="ignore") for nm in names):
            rec["status"], code = "stopped_neo4j_connection_failed", 4
        rows, errs = rows_and_errors(names)
        done = all(p.poll() is not None for p in procs)
        if not code and errs > ERR_LIMIT * rows and (rows >= MIN_ROWS or done):
            rec["status"], code = f"stopped_agent_errors {errs}/{rows}", 5
        if not code and BUDGET is not None:
            a_usd, g_usd = batch_cost()
            if a_usd + g_usd > BUDGET:
                rec["status"], code = f"stopped_budget agent {a_usd:.2f} + grader≤{g_usd:.2f} > {BUDGET}", 6
        if not code and COST_NOTE is not None and "cost_note_crossed" not in rec:
            a_usd, g_usd = batch_cost()
            if a_usd + g_usd > COST_NOTE:
                rec["cost_note_crossed"] = {"at": datetime.now().isoformat(timespec="seconds"), "rows": rows_and_errors(names)[0],
                                            "agent_usd": round(a_usd, 3), "grader_usd_upper": round(g_usd, 3), "threshold": COST_NOTE}
                print(f"[{qset} {cfg} run {r}] ค่าใช้จ่ายสะสมเกิน {COST_NOTE} USD (บันทึกไว้ ไม่หยุด)", flush=True)
        if code:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            break
        if done:
            bad = [p.returncode for p in procs if p.returncode != 0]
            rec["status"], code = ("finished", 0) if not bad else (f"stopped_process_failed exit {bad}", 7)
            break
    rows, errs = rows_and_errors(names)
    if BUDGET is not None or COST_NOTE is not None:
        a_usd, g_usd = batch_cost()
        rec["batch_cost_so_far"] = {"agent_usd": round(a_usd, 3), "grader_usd_upper": round(g_usd, 3)}
    rec.update(rows=rows, agent_errors=errs, exit_codes=[p.wait() for p in procs], finished=datetime.now().isoformat(timespec="seconds"))
    print(f"[{qset} {cfg} run {r}] {rec['status']} · แถว {rows} · agent error {errs} · exit {rec['exit_codes']}", flush=True)
    return rec, code


def main():
    global ERR_LIMIT, BUDGET, COST_NOTE
    argv = sys.argv[1:]
    for flag in ("--err-limit", "--budget", "--cost-note"):
        if flag in argv:
            i = argv.index(flag)
            val = float(argv[i + 1])
            del argv[i:i + 2]
            if flag == "--err-limit":
                ERR_LIMIT = val
            elif flag == "--budget":
                BUDGET = val
            else:
                COST_NOTE = val
    args = [a for a in argv if not a.startswith("--")]
    dry = "--dry-run" in argv
    qset, cfg, run_ids = args[0], args[1], [int(x) for x in args[2:]]
    assert qset in SETS and cfg in CONFIGS, f"set {list(SETS)} · config {list(CONFIGS)}"
    date = datetime.now().strftime("%Y%m%d")
    for r in run_ids:
        rec, code = one_run(qset, cfg, r, date, dry)
        (OUT / f"launch_{qset}_{cfg}_run{r}{'_dryrun' if dry else ''}.json").write_text(
            json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        if code:
            sys.exit(code)


if __name__ == "__main__":
    main()
