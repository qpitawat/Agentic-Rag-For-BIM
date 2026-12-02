"""Generate a question set from the building Excel files. Options: --help (bim_rag.question_gen.generate)."""
import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
runpy.run_module("bim_rag.question_gen.generate", run_name="__main__", alter_sys=True)
