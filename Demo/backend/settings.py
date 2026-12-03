import os
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))  # research package bim_rag
load_dotenv(ROOT / ".env")

WS_PREFIX = "demo_"
DATA_DIR = Path(os.getenv("DEMO_DATA_DIR") or ROOT / "demo_data").resolve()
REPLAY_DIR = DATA_DIR / "replays"

# chat model for every agent in the demo process; required before /chat works
LLM_MODEL = os.getenv("DEMO_LLM_MODEL", "").strip()
EMBEDDING_MODEL = (os.getenv("DEMO_EMBEDDING_MODEL") or "models/gemini-embedding-2").strip()
MAX_EMBED_CHUNKS = int(os.getenv("DEMO_MAX_EMBED_CHUNKS") or "1500")
EMBED_WORKERS = 8
CHARS_PER_TOKEN = 4  # rough, only for the estimate shown before embedding

# paper data: the demo never writes here
PROTECTED_WORKSPACES = {"chamchuri_01_v1", "chamchuri_01", "chamchuri_02", "chamchuri_03"}
PROTECTED_PATHS = [ROOT / "Data"]

FRONTEND_ORIGINS = ["http://localhost:5173", "http://127.0.0.1:5173", "http://localhost:4173"]
