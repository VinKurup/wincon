import json
import sqlite3
import time

from .config import DATA_DIR, DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS players (
    riot_id TEXT PRIMARY KEY,
    puuid TEXT NOT NULL,
    fetched_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS timelines (
    match_id TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    json TEXT NOT NULL
);
"""


def connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(SCHEMA)
    return conn


def save_player(conn, riot_id, puuid):
    conn.execute(
        "INSERT OR REPLACE INTO players (riot_id, puuid, fetched_at) VALUES (?, ?, ?)",
        (riot_id.lower(), puuid, int(time.time())),
    )
    conn.commit()


def get_puuid(conn, riot_id):
    row = conn.execute(
        "SELECT puuid FROM players WHERE riot_id = ?", (riot_id.lower(),)
    ).fetchone()
    return row[0] if row else None


def have(conn, table, match_id):
    assert table in ("matches", "timelines")
    return (
        conn.execute(f"SELECT 1 FROM {table} WHERE match_id = ?", (match_id,)).fetchone()
        is not None
    )


def store(conn, table, match_id, payload):
    assert table in ("matches", "timelines")
    conn.execute(
        f"INSERT OR REPLACE INTO {table} (match_id, fetched_at, json) VALUES (?, ?, ?)",
        (match_id, int(time.time()), json.dumps(payload)),
    )
    conn.commit()


def iter_matches(conn):
    for (raw,) in conn.execute("SELECT json FROM matches"):
        yield json.loads(raw)
