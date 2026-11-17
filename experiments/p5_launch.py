"""
รันคู่คำถามแบบผสมด้วย evaluator_multi.py แบบมีด่านกัน (6 วิธี คู่ขนาน 1 process ต่อวิธี ต่อรอบ)

  python experiments/p5_launch.py smoke 1          ชุด qset_mixed63_s2027_smoke รอบ 1
  python experiments/p5_launch.py full 1 2 3       ชุดเต็ม รอบ 1, 2, 3 ตามลำดับ

ด่านก่อนรัน (ทุกรอบ): ต่อ Neo4j แบบ READ แล้วนับ node ของ workspace chamchuri_01 ต่อไม่ได้หรือได้ 0 = หยุดทันที ไม่เรียก LLM (exit 3)
ด่านระหว่างรัน (ทุก 20 วินาที):
  - log ของ process ใดมี "Neo4j Connection Failed" = หยุดทุก process ทันที (exit 4)
  - agent error (คำตอบขึ้นต้นด้วย "Error") > 5% ของแถวที่เสร็จแล้วในรอบนั้น เมื่อเสร็จแล้วอย่างน้อย 20 แถว
    หรือเมื่อจบรอบ = หยุดทุก process (exit 5)
บันทึก: Results/report2/p5/launch_<tag>_run<N>.json · log ของแต่ละ process ใน Results/report2/logs/ · ไม่แสดงค่าใน .env
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
LOGS = SRC / "Results/report2/logs"
OUT = SRC / "Results/report2/p5"
STRATS = ["vector", "graph", "hybrid", "route_fallback", "route_llm", "route_keyword"]
WS = "chamchuri_01"
ERR_LIMIT, MIN_ROWS, POLL = 0.05, 20, 20


def preflight():
    from dotenv import load_dotenv
    from neo4j import READ_ACCESS, GraphDatabase
    load_dotenv(SRC / ".env")
    try:
        d = GraphDatabase.driver(os.getenv("NEO4J_URI"), auth=(os.getenv("NEO4J_USERNAME"), os.getenv("NEO4J_PASSWORD")))
        with d.session(default_access_mode=READ_ACCESS) as s:
            n = s.run("MATCH (n) WHERE n.workspace_id = $w RETURN count(n) AS c", w=WS).single()["c"]
        d.close()
        return n, ""
    except Exception as e:  # noqa: BLE001
        return 0, f"{type(e).__name__}: {str(e)[:200]}"


def rows_and_errors(names):
    rows = errs = 0
    for n in names:
        p = SRC / "Results/multi" / n / "trace.jsonl"
        if p.exists():
            for line in p.read_text(encoding="utf-8").splitlines():
                rows += 1
                errs += str(json.loads(line).get("answer", "")).startswith("Error")
    return rows, errs


def one_run(tag, r, date):
    OUT.mkdir(parents=True, exist_ok=True)
    rec = {"tag": tag, "run": r, "started": datetime.now().isoformat(timespec="seconds")}
    n, err = preflight()
    rec["preflight_nodes"], rec["preflight_error"] = n, err
    print(f"[run {r}] preflight: {n} node ใน {WS}" + (f" · {err}" if err else ""), flush=True)
    if n == 0:
        rec["status"] = "stopped_preflight"
        return rec, 3
    q = SRC / "Data/QuestionSets" / ("qset_mixed63_s2027" + ("_smoke" if tag == "smoke" else "")) / "questions.json"
    names, procs = [], []
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    for s in STRATS:
        name = f"r2_p5_mixed_{tag}_{s}_run{r}_{date}"
        names.append(name)
        lo, le = open(LOGS / f"{name}.log", "w", encoding="utf-8"), open(LOGS / f"{name}.err.log", "w", encoding="utf-8")
        p = subprocess.Popen([sys.executable, "evaluator_multi.py", "--questions", str(q.relative_to(SRC)), "--name", name,
                              "--strategies", s, "--top-k", "50"], cwd=SRC, stdout=lo, stderr=le, env=env)
        procs.append(p)
        with open(LOGS / "launched.tsv", "a", encoding="utf-8") as f:
            f.write(f"{datetime.now().isoformat(timespec='seconds')}\t{p.pid}\t{name}\n")
    rec["names"] = names
    code = 0
    while True:
        time.sleep(POLL)
        if any("Neo4j Connection Failed" in (LOGS / f"{nm}.log").read_text(encoding="utf-8", errors="ignore") for nm in names):
            rec["status"], code = "stopped_neo4j_connection_failed", 4
        rows, errs = rows_and_errors(names)
        done = all(p.poll() is not None for p in procs)
        if not code and errs > ERR_LIMIT * rows and (rows >= MIN_ROWS or done):
            rec["status"], code = f"stopped_agent_errors {errs}/{rows}", 5
        if code:
            for p in procs:
                if p.poll() is None:
                    p.terminate()
            break
        if done:
            rec["status"] = "finished"
            break
    rows, errs = rows_and_errors(names)
    rec.update(rows=rows, agent_errors=errs, exit_codes=[p.wait() for p in procs],
               finished=datetime.now().isoformat(timespec="seconds"))
    print(f"[run {r}] {rec['status']} · แถว {rows} · agent error {errs} · exit {rec['exit_codes']}", flush=True)
    return rec, code


def main():
    tag, run_ids = sys.argv[1], [int(x) for x in sys.argv[2:]]
    date = datetime.now().strftime("%Y%m%d")
    for r in run_ids:
        rec, code = one_run(tag, r, date)
        (OUT / f"launch_{tag}_run{r}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=1), encoding="utf-8")
        if code:
            sys.exit(code)


if __name__ == "__main__":
    main()
