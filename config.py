import os

from dotenv import load_dotenv

load_dotenv()

LLM_MODEL = os.getenv("LLM_MODEL", "deepseek-flash")

EMBED_MODEL = os.getenv("EMBED_MODEL", "jinaai/jina-embeddings-v2-base-code")
EMBED_MAX_TOKENS = 1024

DB_PATH = "chroma_db"
REPORTS_DIR = "reports"

MAX_ROUNDS = 3
MAX_TOOL_CALLS = 8
REPORT_LANGUAGE = "Russian"