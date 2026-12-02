import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
runpy.run_module("bim_rag.baselines.naive_cypher_eval", run_name="__main__", alter_sys=True)
