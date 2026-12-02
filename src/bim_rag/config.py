"""Every file path and environment variable name the project uses, in one place.

Paths are absolute (built from the repo root) unless the name ends in _REL. The _REL
values are relative strings kept exactly as the original scripts used them, because
they are CLI defaults or are written into result files; run commands from the repo root.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = ROOT / ".env"

# Environment variables (values live in .env, see .env.example)
ENV_GEMINI_KEY = "Gemini_key"
ENV_NEO4J_URI = "NEO4J_URI"
ENV_NEO4J_USERNAME = "NEO4J_USERNAME"
ENV_NEO4J_PASSWORD = "NEO4J_PASSWORD"
ENV_GRAPH_CACHE_TTL = "GRAPH_CACHE_TTL_SECONDS"

# Building data (private, not in git)
DATA_DIR = ROOT / "Data"
QUESTION_SETS_DIR = DATA_DIR / "QuestionSets"
QUESTION_SETS_REL = "Data/QuestionSets"
CHAMCHURI_DIR = DATA_DIR / "Chamchuri"
SYNTHETIC_CAMPUS_DIR = DATA_DIR / "SyntheticCampus"
CAMPUS_VECTOR_STORE = DATA_DIR / "Campus/vector_store"
CAMPUS_VECTOR_STORE_REL = "Data/Campus/vector_store"

# Paper snapshot: never write to these (see README)
PAPER_VECTOR_STORE = CHAMCHURI_DIR / "vector_store"
PAPER_VECTOR_STORE_REL = "Data/Chamchuri/vector_store"
PRE_PLAN_B_VECTOR_STORE = CHAMCHURI_DIR / "archive/pre-planB_2026-10-01/vector_store"
PRE_PLAN_B_VECTOR_STORE_REL = "Data/Chamchuri/archive/pre-planB_2026-10-01/vector_store"
PRE_PLAN_B_TAG = "pre-planB-2026-10-01"

# Legacy 100-question set used by the paper
GROUND_TRUTH_REL = "Data/Chamchuri/ground_truth.json"
GROUND_TRUTH = ROOT / GROUND_TRUTH_REL

# Experiment outputs (private, not in git)
RESULTS_DIR = ROOT / "Results"
RESULTS_REL = "Results"
GRADE_CACHE = RESULTS_DIR / "llm_grade_cache.jsonl"
REPORT_DIR = RESULTS_DIR / "report2"
MULTI_RUNS_DIR = RESULTS_DIR / "multi"
