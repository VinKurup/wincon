"""Turn corpus matches into training rows for the win-probability model.

One row per sampled game state, blue-team perspective, labeled with the
match outcome. States are sampled one-per-5-minute-interval per match
(seeded by match id, so extraction is reproducible) to avoid the
correlated-successive-states overfitting problem.
"""

import csv
import gzip
import hashlib
import random
import sqlite3

import orjson

from .config import CORPUS_DB_PATH

FIELDS = [
    "match_id",
    "minute",
    "gold_diff",
    "xp_diff",
    "level_diff",
    "kills_diff",
    "towers_diff",
    "dragons_diff",
    "barons_diff",
    "heralds_diff",
    "inhibs_diff",
    "blue_win",
]

INTERVAL_MIN = 5


def team_of(match):
    """participantId (1-10) -> teamId (100/200)."""
    return {p["participantId"]: p["teamId"] for p in match["info"]["participants"]}


def frame_states(match, timeline):
    """Yield one feature dict per timeline frame (cumulative counters)."""
    teams = team_of(match)
    # Aborted matches (endOfGameResult: Abort_Unexpected) ship empty team data.
    blue_win = next(
        (t["win"] for t in match["info"]["teams"] if t["teamId"] == 100), None
    )
    if blue_win is None:
        return
    kills = {100: 0, 200: 0}
    towers = {100: 0, 200: 0}
    inhibs = {100: 0, 200: 0}
    dragons = {100: 0, 200: 0}
    barons = {100: 0, 200: 0}
    heralds = {100: 0, 200: 0}

    for frame in timeline["info"]["frames"]:
        for event in frame["events"]:
            etype = event["type"]
            if etype == "CHAMPION_KILL":
                killer = event.get("killerId", 0)
                if killer in teams:
                    kills[teams[killer]] += 1
            elif etype == "BUILDING_KILL":
                # teamId on the event is the team that OWNED the building.
                loser = event.get("teamId")
                if loser in (100, 200):
                    winner = 300 - loser
                    if event.get("buildingType") == "INHIBITOR_BUILDING":
                        inhibs[winner] += 1
                    else:
                        towers[winner] += 1
            elif etype == "ELITE_MONSTER_KILL":
                team = event.get("killerTeamId")
                if team not in (100, 200):
                    continue
                monster = event.get("monsterType", "")
                if monster == "DRAGON":
                    dragons[team] += 1
                elif monster == "BARON_NASHOR":
                    barons[team] += 1
                elif monster == "RIFTHERALD":
                    heralds[team] += 1

        gold = {100: 0, 200: 0}
        xp = {100: 0, 200: 0}
        level = {100: 0, 200: 0}
        for pf in frame["participantFrames"].values():
            team = teams[pf["participantId"]]
            gold[team] += pf["totalGold"]
            xp[team] += pf["xp"]
            level[team] += pf["level"]

        yield {
            "minute": frame["timestamp"] // 60000,
            "gold_diff": gold[100] - gold[200],
            "xp_diff": xp[100] - xp[200],
            "level_diff": level[100] - level[200],
            "kills_diff": kills[100] - kills[200],
            "towers_diff": towers[100] - towers[200],
            "dragons_diff": dragons[100] - dragons[200],
            "barons_diff": barons[100] - barons[200],
            "heralds_diff": heralds[100] - heralds[200],
            "inhibs_diff": inhibs[100] - inhibs[200],
            "blue_win": int(blue_win),
        }


def sample_states(match_id, states):
    """One state per 5-minute interval, chosen by a per-match deterministic RNG."""
    rng = random.Random(hashlib.sha256(match_id.encode()).hexdigest())
    by_interval = {}
    for s in states:
        by_interval.setdefault(s["minute"] // INTERVAL_MIN, []).append(s)
    return [rng.choice(group) for _, group in sorted(by_interval.items())]


def extract(out_path, all_frames=False, patches=None, corpus_db=None):
    """patches: optional list of gameVersion prefixes to keep, e.g. ["16.13", "16.12"]."""
    conn = sqlite3.connect(corpus_db or CORPUS_DB_PATH)
    conn.execute("PRAGMA busy_timeout=10000")
    n_matches = n_rows = n_skipped = 0
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        rows = conn.execute("SELECT match_id, match_gz, timeline_gz FROM matches")
        for match_id, mgz, tgz in rows:
            match = orjson.loads(gzip.decompress(mgz))
            if patches and not any(
                match["info"]["gameVersion"].startswith(p) for p in patches
            ):
                n_skipped += 1
                continue
            timeline = orjson.loads(gzip.decompress(tgz))
            states = list(frame_states(match, timeline))
            if not all_frames:
                states = sample_states(match_id, states)
            for s in states:
                writer.writerow({"match_id": match_id, **s})
                n_rows += 1
            n_matches += 1
            if n_matches % 500 == 0:
                print(f"  {n_matches} matches...")
    skipped = f" ({n_skipped} skipped by patch filter)" if n_skipped else ""
    print(f"{n_matches} matches -> {n_rows} states -> {out_path}{skipped}")
