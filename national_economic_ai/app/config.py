"""
config.py - ALL settings live here, read from environment variables.
Every other file imports from this one, so there is one place to change things.
"""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:      # python-dotenv is optional
    pass

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
DOCS_DIR = BASE_DIR / "documents"

# Database: SQLite for local development, PostgreSQL in production.
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{BASE_DIR / 'economy.db'}")

# LLM (optional).
GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")

# National target used by the GDP Engine and the agents.
GDP_GROWTH_TARGET = float(os.getenv("GDP_GROWTH_TARGET", "5.0"))

# The six sector agents shown in the reference design.
SECTORS = ["agriculture", "industry", "tourism", "finance", "energy", "transport"]

# Which ministry owns each sector.  Rename these to the exact current ministry names.
MINISTRIES = {
    "agriculture": "Ministry of Agriculture",
    "industry":    "Ministry of Industry",
    "tourism":     "Ministry of Tourism",
    "finance":     "Ministry of Finance",
    "energy":      "Ministry of Energy",
    "transport":   "Ministry of Transport",
}

# ---- Forecast / scenario settings (all tunable) ----
FORECAST_YEARS = 5          # how many years ahead the graphs look
MAX_SECTOR_UPLIFT_PCT = 3.0 # a sector can never be lifted by more than this many growth points
OVERLAP_DISCOUNT = 0.85     # 2nd action in a sector counts 85%, 3rd 72%, ... (policies overlap)

# Demo authentication: token -> role.  (Replace with real auth in production.)
TOKENS = {
    os.getenv("ANALYST_TOKEN", "analyst-token"): "analyst",
    os.getenv("OFFICIAL_TOKEN", "official-token"): "official",
    os.getenv("APPROVER_TOKEN", "approver-token"): "approver",
}
