"""Death-context report over your own stored games.

For every death, reconstructs the context the timeline can see: game phase,
map half, team gold state, how many enemies collapsed, and whether a major
objective (dragon/baron) was about to spawn. Aggregated separately for wins
and losses — the interesting signal is what differs.
"""

import json
from collections import Counter

from . import db

# Summoner's Rift is ~14870x14870; blue base bottom-left. Points past the
# diagonal are on red's half of the map.
MAP_SIZE = 14870

DRAGON_FIRST_MS = 5 * 60_000
DRAGON_RESPAWN_MS = 5 * 60_000
BARON_FIRST_MS = 20 * 60_000
BARON_RESPAWN_MS = 6 * 60_000
PRE_OBJECTIVE_WINDOW_MS = 90_000

EARLY_END_MS = 14 * 60_000
MID_END_MS = 25 * 60_000


def phase(ts):
    if ts < EARLY_END_MS:
        return "early"
    if ts < MID_END_MS:
        return "mid"
    return "late"


def objective_spawns(timeline):
    """Absolute spawn timestamps (ms) for dragon and baron over the game."""
    spawns = []
    next_dragon = DRAGON_FIRST_MS
    next_baron = BARON_FIRST_MS
    for frame in timeline["info"]["frames"]:
        for event in frame["events"]:
            if event["type"] != "ELITE_MONSTER_KILL":
                continue
            if event.get("monsterType") == "DRAGON":
                spawns.append(("dragon", next_dragon))
                next_dragon = event["timestamp"] + DRAGON_RESPAWN_MS
            elif event.get("monsterType") == "BARON_NASHOR":
                spawns.append(("baron", next_baron))
                next_baron = event["timestamp"] + BARON_RESPAWN_MS
    end = timeline["info"]["frames"][-1]["timestamp"]
    if next_dragon <= end:
        spawns.append(("dragon", next_dragon))
    if next_baron <= end:
        spawns.append(("baron", next_baron))
    return spawns


def pre_objective(ts, spawns):
    for name, spawn_ts in spawns:
        if spawn_ts - PRE_OBJECTIVE_WINDOW_MS <= ts <= spawn_ts:
            return name
    return None


def gold_diff_at(timeline, ts, my_team, teams):
    """Team gold diff (mine - theirs) at the frame nearest to ts."""
    frames = timeline["info"]["frames"]
    frame = min(frames, key=lambda f: abs(f["timestamp"] - ts))
    gold = {100: 0, 200: 0}
    for pf in frame["participantFrames"].values():
        gold[teams[pf["participantId"]]] += pf["totalGold"]
    return gold[my_team] - gold[300 - my_team]


def analyze_match(match, timeline, puuid):
    info = match["info"]
    me = next(p for p in info["participants"] if p["puuid"] == puuid)
    teams = {p["participantId"]: p["teamId"] for p in info["participants"]}
    my_id, my_team = me["participantId"], me["teamId"]
    spawns = objective_spawns(timeline)

    deaths = []
    for frame in timeline["info"]["frames"]:
        for event in frame["events"]:
            if event["type"] != "CHAMPION_KILL" or event.get("victimId") != my_id:
                continue
            ts = event["timestamp"]
            pos = event.get("position", {"x": 0, "y": 0})
            on_red_half = pos["x"] + pos["y"] > MAP_SIZE
            enemy_half = on_red_half if my_team == 100 else not on_red_half
            collapsed = (1 if event.get("killerId", 0) in teams else 0) + len(
                event.get("assistingParticipantIds", [])
            )
            deaths.append(
                {
                    "phase": phase(ts),
                    "enemy_half": enemy_half,
                    "pre_objective": pre_objective(ts, spawns),
                    "collapsed": collapsed,
                    "behind": gold_diff_at(timeline, ts, my_team, teams) < -1000,
                }
            )
    return {"win": me["win"], "deaths": deaths, "champ": me["championName"]}


def summarize(results, label):
    games = [r for r in results if r is not None]
    if not games:
        return
    deaths = [d for g in games for d in g["deaths"]]
    n = len(deaths)
    print(f"\n{label}: {len(games)} games, {n} deaths ({n / len(games):.1f}/game)")
    if n == 0:
        return
    phases = Counter(d["phase"] for d in deaths)
    print(
        "  by phase: "
        + ", ".join(f"{p} {phases.get(p, 0) / n:.0%}" for p in ("early", "mid", "late"))
    )
    pre = Counter(d["pre_objective"] for d in deaths if d["pre_objective"])
    print(
        f"  within 90s before an objective spawn: {sum(pre.values()) / n:.0%}"
        f" (dragon {pre.get('dragon', 0)}, baron {pre.get('baron', 0)})"
    )
    print(f"  on enemy half of the map: {sum(d['enemy_half'] for d in deaths) / n:.0%}")
    print(f"  while >1k gold behind: {sum(d['behind'] for d in deaths) / n:.0%}")
    print(
        f"  avg enemies collapsing: "
        f"{sum(d['collapsed'] for d in deaths) / n:.1f}"
    )


def report(riot_id):
    conn = db.connect()
    puuid = db.get_puuid(conn, riot_id)
    if puuid is None:
        raise SystemExit(f"no data for {riot_id} — run `wincon pull` first")

    timelines = {
        mid: raw
        for mid, raw in conn.execute("SELECT match_id, json FROM timelines")
    }
    results = []
    for match in db.iter_matches(conn):
        mid = match["metadata"]["matchId"]
        if mid not in timelines:
            continue
        if not any(p["puuid"] == puuid for p in match["info"]["participants"]):
            continue
        results.append(analyze_match(match, json.loads(timelines[mid]), puuid))

    print(f"death contexts for {riot_id} across {len(results)} games")
    summarize([r for r in results if r["win"]], "WINS")
    summarize([r for r in results if not r["win"]], "LOSSES")
