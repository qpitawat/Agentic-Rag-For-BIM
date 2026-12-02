import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
runpy.run_module("bim_rag.reporting.k_sweep_plot", run_name="__main__", alter_sys=True)
