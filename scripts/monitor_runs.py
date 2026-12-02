import json
import re
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(SRC / "src"))
from bim_rag.config import MULTI_RUNS_DIR  # noqa: E402
RATE = re.compile(r"429|RESOURCE_EXHAUSTED|quota|rate limit|timed? ?out|DeadlineExceeded|503|UNAVAILABLE", re.I)


def main():
    prefix = sys.argv[1] if len(sys.argv) > 1 else "r2_"
    print(f"{'run':55} {'done':>5} {'err':>4} {'err%':>6} {'rate/to':>7} {'ungr':>5}  flag")
    for d in sorted((MULTI_RUNS_DIR).glob(prefix + "*")):
        tp = d / "trace.jsonl"
        ts = [json.loads(l) for l in tp.read_text(encoding="utf-8").splitlines()] if tp.exists() else []
        err = sum(str(t.get("answer", "")).startswith("Error") for t in ts)
        rate = sum(bool(RATE.search(str(t.get("answer", "")) + " ".join(map(str, t.get("log") or [])))) for t in ts)
        ug = d / "ungraded.jsonl"
        ungr = len(ug.read_text(encoding="utf-8").splitlines()) if ug.exists() else 0
        pct = 100 * err / len(ts) if ts else 0.0
        flag = "STOP (>2%)" if ts and pct > 2 else ""
        print(f"{d.name:55} {len(ts):5d} {err:4d} {pct:6.1f} {rate:7d} {ungr:5d}  {flag}")


if __name__ == "__main__":
    main()
