"""Find the biggest win-probability swings in your own games.

Runs the trained model over every timeline frame of a game, converts to
your team's perspective, and prints the three largest drops with the events
from that minute — the moments worth actually rewatching.
"""

import json
import re
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from xgboost import XGBClassifier

from . import db
from .features import frame_states, team_of
from .model import FEATURES

MONSTERS = {"DRAGON": "dragon", "BARON_NASHOR": "baron", "RIFTHERALD": "herald"}


def load_model(path):
    model = XGBClassifier()
    model.load_model(path)
    return model


def annotate(frame, my_id, my_team, teams):
    """Compact summary of what happened during a frame's minute."""
    kills_us = kills_them = 0
    me_died = False
    bits = Counter()
    for event in frame["events"]:
        etype = event["type"]
        if etype == "CHAMPION_KILL":
            victim = event.get("victimId")
            if victim == my_id:
                me_died = True
            if teams.get(victim) == my_team:
                kills_them += 1
            elif victim in teams:
                kills_us += 1
        elif etype == "ELITE_MONSTER_KILL":
            name = MONSTERS.get(event.get("monsterType"))
            if name:
                side = "took" if event.get("killerTeamId") == my_team else "lost"
                bits[f"{side} {name}"] += 1
        elif etype == "BUILDING_KILL":
            what = (
                "inhib"
                if event.get("buildingType") == "INHIBITOR_BUILDING"
                else "tower"
            )
            side = "lost" if event.get("teamId") == my_team else "took"
            bits[f"{side} {what}"] += 1

    parts = []
    if kills_us or kills_them:
        kills = f"kills {kills_us}-{kills_them}"
        if me_died:
            kills += " (you died)"
        parts.append(kills)
    parts.extend(k if n == 1 else f"{k} x{n}" for k, n in bits.items())
    return ", ".join(parts) or "no marked events"


def analyze(match, timeline, puuid, model, top=3):
    info = match["info"]
    me = next(p for p in info["participants"] if p["puuid"] == puuid)
    teams = team_of(match)
    states = list(frame_states(match, timeline))
    if len(states) < 6:  # remake
        return None

    X = pd.DataFrame(states)[FEATURES]
    p_blue = model.predict_proba(X)[:, 1]
    p_me = p_blue if me["teamId"] == 100 else 1 - p_blue

    frames = timeline["info"]["frames"]
    swings = [
        {
            "minute": states[i]["minute"],
            "delta": float(p_me[i] - p_me[i - 1]),
            "before": float(p_me[i - 1]),
            "after": float(p_me[i]),
            "note": annotate(frames[i], me["participantId"], me["teamId"], teams),
        }
        for i in range(1, len(states))
    ]
    worst = sorted(swings, key=lambda s: s["delta"])[:top]
    worst.sort(key=lambda s: s["minute"])
    return {
        "champ": me["championName"],
        "win": me["win"],
        "date": datetime.fromtimestamp(
            info["gameCreation"] / 1000, tz=timezone.utc
        ).strftime("%Y-%m-%d"),
        "worst": worst,
    }


JOURNAL_HEADER = """\
# Swing Review Journal

Running log of win-probability swings flagged by `wincon swings`, newest games first.
Fill in the **Review** line under each swing after watching the replay.
"""


def journal_section(mid, result):
    """One game as a markdown section: heading, swing table, review stubs."""
    outcome = "WIN" if result["win"] else "LOSS"
    cols = ["Time", "Win %", "Drop", "Flagged events"]
    rows = [
        [
            f"{s['minute']}:00",
            f"{s['before']:.0%} → {s['after']:.0%}",
            f"−{abs(s['delta']):.0%}",
            s["note"],
        ]
        for s in result["worst"]
    ]
    widths = [max(len(r[i]) for r in [cols, *rows]) for i in range(len(cols))]

    def line(cells):
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    return "\n".join(
        [
            f"## {result['date']} — {result['champ']} — {outcome} (`{mid}`)",
            "",
            line(cols),
            "|" + "|".join("-" * (w + 2) for w in widths) + "|",
            *(line(r) for r in rows),
            "",
            *(f"- **{s['minute']}:00** — Review:" for s in result["worst"]),
        ]
    )


def update_journal(path, entries):
    """Insert sections for unseen games below the journal header, newest first."""
    path = Path(path)
    text = path.read_text(encoding="utf-8") if path.exists() else JOURNAL_HEADER
    seen = set(re.findall(r"\(`([^`]+)`\)", text))
    new = [journal_section(mid, r) for mid, r in entries if mid not in seen]
    if not new:
        return 0
    parts = [p.strip("\n") for p in text.split("\n---\n")]
    parts[1:1] = new
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n\n---\n\n".join(parts) + "\n", encoding="utf-8")
    return len(new)


def report(riot_id, last, model_path, journal=None):
    conn = db.connect()
    puuid = db.get_puuid(conn, riot_id)
    if puuid is None:
        raise SystemExit(f"no data for {riot_id} — run `wincon pull` first")
    model = load_model(model_path)

    matches = sorted(
        (
            m
            for m in db.iter_matches(conn)
            if any(p["puuid"] == puuid for p in m["info"]["participants"])
        ),
        key=lambda m: m["info"]["gameCreation"],
        reverse=True,
    )[:last]

    entries = []
    for match in matches:
        mid = match["metadata"]["matchId"]
        row = conn.execute(
            "SELECT json FROM timelines WHERE match_id = ?", (mid,)
        ).fetchone()
        if row is None:
            continue
        result = analyze(match, json.loads(row[0]), puuid, model)
        if result is None:
            continue
        entries.append((mid, result))
        outcome = "WIN " if result["win"] else "LOSS"
        print(f"\n{mid}  {result['date']}  {result['champ']:<12} {outcome}")
        for s in result["worst"]:
            print(
                f"  {s['minute']:>3}:00  {s['before']:>4.0%} -> {s['after']:>4.0%} "
                f"({s['delta']:+.0%})  {s['note']}"
            )

    if journal:
        added = update_journal(journal, entries)
        print(f"\njournal: {added} new game(s) added to {journal}")
