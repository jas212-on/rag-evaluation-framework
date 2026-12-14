import os
from pathlib import Path

from dotenv import load_dotenv

EVAL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EVAL_DIR.parent

# Load the shared project .env (used by both rag_pipeline and rag_evaluation),
# then fall back to any .env discoverable from the current working directory.
_ROOT_ENV = PROJECT_ROOT / ".env"
if _ROOT_ENV.exists():
    load_dotenv(_ROOT_ENV)
load_dotenv()

PROVIDER = os.getenv("EVAL_PROVIDER", "google")
EVAL_MODEL = os.getenv("EVAL_MODEL", os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")

N_QUESTIONS = int(os.getenv("N_QUESTIONS", "3"))
REQUEST_DELAY = float(os.getenv("EVAL_REQUEST_DELAY", "5"))
MAX_RETRIES = int(os.getenv("EVAL_MAX_RETRIES", "5"))

# Defaults used only by the command-line interface. The library API takes
# explicit values, so none of these paths leak into reusable code.
DATA_DIR = EVAL_DIR / "data"
RESULTS_DIR = EVAL_DIR / "results"
QUESTIONS_FILE = DATA_DIR / "questions.jsonl"

_LOCAL_DOCS = PROJECT_ROOT / "rag_pipeline" / "docs"
DEFAULT_DOCS = _LOCAL_DOCS if _LOCAL_DOCS.exists() else Path.cwd() / "docs"
LOCAL_PIPELINE_DIR = PROJECT_ROOT / "rag_pipeline"
