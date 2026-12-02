"""Check a generated question set independently of the generator (bim_rag.question_gen.verify)."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
runpy.run_module("bim_rag.question_gen.verify", run_name="__main__", alter_sys=True)
