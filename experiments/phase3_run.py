"""
เฟส 3 งานรายงาน 2: เรียกสคริปต์ eval เดิมของ paper บนระบบปัจจุบัน พร้อม manifest

  python experiments/phase3_run.py <run_name> -- <คำสั่ง python ...>

สร้าง Results/report2/p3/<run_name>/manifest.json (commit, ไฟล์ที่แก้ยังไม่ commit + sha256 ของ diff, คำสั่ง,
workspace, vector store, grader model, sha256 ของ ground_truth.json, เวลาเริ่ม/จบ, exit code) และ run.log
ไม่เปลี่ยนค่าใดของสคริปต์ที่เรียก
"""

import hashlib
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
OUT = SRC / "Results/report2/p3"


def sh(*a):
    return subprocess.run(a, cwd=SRC, capture_output=True, text=True, encoding="utf-8").stdout


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def arg(cmd, flag, default=""):
    return cmd[cmd.index(flag) + 1] if flag in cmd else default


def main():
    name, cmd = sys.argv[1], sys.argv[sys.argv.index("--") + 1:]
    if "python" in Path(cmd[0]).name.lower():
        cmd[0] = sys.executable  # Windows ไม่หา exe แบบ relative จาก cwd
    d = OUT / name
    d.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(SRC))
    from eval_common import GRADER_MODEL
    gt = arg(cmd, "--ground-truth", "Data/Chamchuri/ground_truth.json")
    m = {"run_name": name, "phase": "p3", "command": cmd,
         "git_head": sh("git", "rev-parse", "--short", "HEAD").strip(),
         "git_dirty_files": sh("git", "status", "--porcelain").splitlines(),
         "git_diff_sha256": hashlib.sha256(sh("git", "diff", "HEAD").encode("utf-8")).hexdigest(),
         "workspace_id": arg(cmd, "--workspace-id", "chamchuri_01"),
         "vector_path": arg(cmd, "--vector-path", "(script default)"),
         "grader_model": GRADER_MODEL, "ground_truth": gt, "ground_truth_sha256": sha(SRC / gt),
         "started": datetime.now().isoformat(timespec="seconds")}
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    with open(d / "run.log", "w", encoding="utf-8") as log:
        rc = subprocess.run(cmd, cwd=SRC, stdout=log, stderr=subprocess.STDOUT,
                            env={**__import__("os").environ, "PYTHONIOENCODING": "utf-8"}).returncode
    m |= {"finished": datetime.now().isoformat(timespec="seconds"), "exit_code": rc,
          "outputs": sorted(str(p.relative_to(SRC)) for p in d.glob("*.xlsx"))}
    (d / "manifest.json").write_text(json.dumps(m, ensure_ascii=False, indent=2), encoding="utf-8")
    sys.exit(rc)


if __name__ == "__main__":
    main()
