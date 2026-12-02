import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
runpy.run_module("bim_rag.evaluation.agent_loops.vector_loop", run_name="__main__", alter_sys=True)
