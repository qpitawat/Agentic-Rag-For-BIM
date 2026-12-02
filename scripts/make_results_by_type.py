import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
runpy.run_module("bim_rag.reporting.paper_results_by_type", run_name="__main__", alter_sys=True)
