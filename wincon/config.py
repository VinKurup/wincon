import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

RIOT_API_KEY = os.getenv("RIOT_API_KEY", "")
# Routing region for account-v1 and match-v5 (americas covers NA1).
REGION = os.getenv("RIOT_REGION", "americas")
DEFAULT_RIOT_ID = os.getenv("RIOT_ID", "v6nacho#na0")
RANKED_SOLO_QUEUE = 420

DATA_DIR = Path(os.getenv("WINCON_DATA_DIR", Path(__file__).resolve().parent.parent / "data"))
DB_PATH = DATA_DIR / "wincon.db"
CORPUS_DB_PATH = DATA_DIR / "corpus.db"
