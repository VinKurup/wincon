"""Phase 4: price deaths AND kills against the corpus.

`wincon tax` builds the price table from the corpus. Each team-minute is
labeled with how many deaths the team suffered and how many kills it scored,
then bucketed by game state (phase x gold state x objective-pending). Against
the quiet-minute baseline (0 deaths, 0 kills), three marginal prices fall out:

  tax    — WP change in a (1 death, 0 kill) minute vs quiet
  credit — WP change in a (0 death, 1 kill) minute vs quiet
  trade  — WP change in a (1 death, 1 kill) minute vs quiet

learned from thousands of strangers' games, independent of any single outcome.

`wincon judge` prices your own games with that table into a net ledger: your
deaths cost the tax, your kills and assists earn a share of the credit (split
evenly among killer + assisters so a team kill is never double-counted), and
your per-situation death/participation rates are compared to the corpus.

`wincon prices` just prints the table — what one death, one kill, or a
1-for-1 trade is actually worth in each game state.
"""

import gzip
import json
import sqlite3
from collections import defaultdict

import orjson
import pandas as pd

from . import db
from .config import CORPUS_DB_PATH
from .deaths import objective_spawns, phase
from .features import frame_states, team_of
from .model import FEATURES
from .swings import load_model

PRE_OBJECTIVE_WINDOW_MS = 90_000
MIN_MINUTES_PER_CELL = 50

# (deaths, kills) cells priced against the quiet (0, 0) baseline.
PRICED = (("tax", (1, 0)), ("credit", (0, 1)), ("trade", (1, 1)))

GOLD_BUCKETS = ["3k+ behind", "1-3k behind", "even", "1-3k ahead", "3k+ ahead"]


def gold_bucket(diff):
    if diff < -3000:
        return "3k+ behind"
    if diff < -1000:
        return "1-3k behind"
    if diff <= 1000:
        return "even"
    if diff <= 3000:
        return "1-3k ahead"
    return "3k+ ahead"


def bucket_key(ts, gold_diff_persp, pre_obj):
    return f"{phase(ts)}|{gold_bucket(gold_diff_persp)}|{'obj' if pre_obj else 'no-obj'}"


def transition_pre_obj(t_prev, t_cur, spawns):
    """Does (t_prev, t_cur] overlap any 90s-before-spawn window?"""
    return any(
        t_prev < spawn and t_cur > spawn - PRE_OBJECTIVE_WINDOW_MS
        for _, spawn in spawns
    )


def match_transitions(match, timeline, model):
    """Yield per-team transition rows: (bucket, deaths, kills, wp_delta, ts)."""
    teams = team_of(match)
    states = list(frame_states(match, timeline))
    if len(states) < 6:
        return
    frames = timeline["info"]["frames"]
    p_blue = model.predict_proba(pd.DataFrame(states)[FEATURES])[:, 1]
    spawns = objective_spawns(timeline)

    for i in range(1, len(states)):
        t_prev, t_cur = frames[i - 1]["timestamp"], frames[i]["timestamp"]
        pre_obj = transition_pre_obj(t_prev, t_cur, spawns)
        deaths = {100: 0, 200: 0}
        kills = {100: 0, 200: 0}
        for event in frames[i]["events"]:
            if event["type"] == "CHAMPION_KILL":
                team = teams.get(event.get("victimId"))
                if team:
                    deaths[team] += 1
                killer_team = teams.get(event.get("killerId"))
                if killer_team:
                    kills[killer_team] += 1
        delta_blue = float(p_blue[i] - p_blue[i - 1])
        for team, sign in ((100, 1), (200, -1)):
            yield (
                bucket_key(t_cur, sign * states[i - 1]["gold_diff"], pre_obj),
                deaths[team],
                kills[team],
                sign * delta_blue,
                t_cur,
            )


def build_tax(model_path, out_path, patches=None):
    model = load_model(model_path)
    conn = sqlite3.connect(CORPUS_DB_PATH)
    conn.execute("PRAGMA busy_timeout=10000")

    # acc[bucket][(deaths, kills)] = [sum of wp deltas, minutes]; counts cap at 2.
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    deaths_total = defaultdict(int)
    kills_total = defaultdict(int)
    n_matches = 0
    for mgz, tgz in conn.execute("SELECT match_gz, timeline_gz FROM matches"):
        match = orjson.loads(gzip.decompress(mgz))
        if patches and not any(
            match["info"]["gameVersion"].startswith(p) for p in patches
        ):
            continue
        timeline = orjson.loads(gzip.decompress(tgz))
        for key, deaths, kills, delta, _ in match_transitions(match, timeline, model):
            slot = acc[key][(min(deaths, 2), min(kills, 2))]
            slot[0] += delta
            slot[1] += 1
            deaths_total[key] += deaths
            kills_total[key] += kills
        n_matches += 1
        if n_matches % 1000 == 0:
            print(f"  {n_matches} matches...")

    def summarize(groups, dtotals, ktotals):
        """Collapse {(deaths, kills): [sum, n]} accumulators into a price entry."""
        out = {}
        for key, slots in groups.items():
            s0, n0 = slots[(0, 0)]
            if n0 < MIN_MINUTES_PER_CELL:
                continue
            base = s0 / n0
            minutes = sum(n for _, n in slots.values())
            entry = {
                "n_minutes": minutes,
                # per-player per-minute: a team-minute exposes 5 players
                "death_rate": dtotals[key] / (minutes * 5),
                "kill_rate": ktotals[key] / (minutes * 5),
            }
            for name, cell in PRICED:
                s, n = slots[cell]
                if n >= MIN_MINUTES_PER_CELL:
                    entry[name] = (s / n) - base
                    entry[f"n_{name}_minutes"] = n
            if any(name in entry for name, _ in PRICED):
                out[key] = entry
        return out

    # Marginal fallbacks for thin buckets: phase|gold, then phase alone.
    def marginal(reduce_key):
        groups = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
        dtotals = defaultdict(int)
        ktotals = defaultdict(int)
        for key, slots in acc.items():
            rkey = reduce_key(key)
            dtotals[rkey] += deaths_total[key]
            ktotals[rkey] += kills_total[key]
            for cell, (s, n) in slots.items():
                groups[rkey][cell][0] += s
                groups[rkey][cell][1] += n
        return summarize(groups, dtotals, ktotals)

    artifact = {
        "model": str(model_path),
        "matches": n_matches,
        "full": summarize(acc, deaths_total, kills_total),
        "phase_gold": marginal(lambda k: "|".join(k.split("|")[:2])),
        "phase": marginal(lambda k: k.split("|")[0]),
    }
    with open(out_path, "w") as f:
        json.dump(artifact, f, indent=1)
    print(
        f"price table from {n_matches} matches -> {out_path} "
        f"({len(artifact['full'])} full buckets, {len(artifact['phase_gold'])} fallbacks)"
    )


def lookup(tax, key, component="tax"):
    """Full bucket, else phase|gold marginal, else phase-level — first level
    that actually priced the requested component."""
    for level, k in (
        ("full", key),
        ("phase_gold", "|".join(key.split("|")[:2])),
        ("phase", key.split("|")[0]),
    ):
        entry = tax[level].get(k)
        if entry and component in entry:
            return entry
    return None


def judge(riot_id, model_path, tax_path):
    conn = db.connect()
    puuid = db.get_puuid(conn, riot_id)
    if puuid is None:
        raise SystemExit(f"no data for {riot_id} — run `wincon pull` first")
    load_model(model_path)  # fail fast if missing; prices come from the table
    with open(tax_path) as f:
        tax = json.load(f)

    per_bucket = defaultdict(
        lambda: {"deaths": 0, "shares": 0.0, "donated": 0.0, "earned": 0.0, "minutes": 0}
    )
    totals = {True: [0.0, 0.0, 0], False: [0.0, 0.0, 0]}  # win -> [donated, earned, games]

    n_games = 0
    for match in db.iter_matches(conn):
        me = next(
            (p for p in match["info"]["participants"] if p["puuid"] == puuid), None
        )
        if me is None:
            continue
        row = conn.execute(
            "SELECT json FROM timelines WHERE match_id = ?",
            (match["metadata"]["matchId"],),
        ).fetchone()
        if row is None:
            continue
        timeline = json.loads(row[0])
        my_id = me["participantId"]
        sign = 1 if me["teamId"] == 100 else -1

        states = list(frame_states(match, timeline))
        if len(states) < 6:
            continue
        frames = timeline["info"]["frames"]
        spawns = objective_spawns(timeline)
        n_games += 1
        donated = earned = 0.0
        for i in range(1, len(states)):
            t_prev, t_cur = frames[i - 1]["timestamp"], frames[i]["timestamp"]
            key = bucket_key(
                t_cur,
                sign * states[i - 1]["gold_diff"],
                transition_pre_obj(t_prev, t_cur, spawns),
            )
            agg = per_bucket[key]
            agg["minutes"] += 1
            my_deaths = 0
            my_share = 0.0
            for e in frames[i]["events"]:
                if e["type"] != "CHAMPION_KILL":
                    continue
                if e.get("victimId") == my_id:
                    my_deaths += 1
                helpers = e.get("assistingParticipantIds", [])
                if e.get("killerId") == my_id or my_id in helpers:
                    my_share += 1.0 / (1 + len(helpers))
            if my_deaths:
                entry = lookup(tax, key, "tax")
                if entry:
                    cost = entry["tax"] * my_deaths
                    agg["deaths"] += my_deaths
                    agg["donated"] += cost
                    donated += cost
            if my_share:
                entry = lookup(tax, key, "credit")
                if entry:
                    gain = entry["credit"] * my_share
                    agg["shares"] += my_share
                    agg["earned"] += gain
                    earned += gain
        totals[me["win"]][0] += donated
        totals[me["win"]][1] += earned
        totals[me["win"]][2] += 1

    print(f"net win-probability ledger for {riot_id} across {n_games} games")
    print(f"(corpus: {tax['matches']} matches, model {tax['model']})\n")
    for win, label in ((True, "wins"), (False, "losses")):
        don, earn, games = totals[win]
        if games:
            net = don + earn
            print(
                f"  {label:<6} deaths {don * 100:+.0f} WP, kills/assists "
                f"{earn * 100:+.0f} WP -> net {net * 100:+.0f} WP over {games} games "
                f"({net / games * 100:+.1f}/game)"
            )

    print("\nwhere you donate the most (vs corpus death rate in that situation):")
    for key, agg in sorted(per_bucket.items(), key=lambda kv: kv[1]["donated"])[:8]:
        if agg["deaths"] == 0:
            continue
        entry = lookup(tax, key, "tax")
        your_rate = agg["deaths"] / agg["minutes"] if agg["minutes"] else 0
        ratio = your_rate / entry["death_rate"] if entry and entry["death_rate"] else 0
        print(
            f"  {key.replace('|', ', '):<34} {agg['deaths']:>4} deaths  "
            f"{agg['donated'] * 100:+7.1f} WP  your rate {ratio:>4.1f}x corpus"
        )

    print("\nwhere you earn the most (vs corpus kill participation in that situation):")
    ranked = sorted(per_bucket.items(), key=lambda kv: -kv[1]["earned"])[:8]
    for key, agg in ranked:
        if agg["shares"] == 0:
            continue
        entry = lookup(tax, key, "credit")
        your_rate = agg["shares"] / agg["minutes"] if agg["minutes"] else 0
        ratio = your_rate / entry["kill_rate"] if entry and entry["kill_rate"] else 0
        print(
            f"  {key.replace('|', ', '):<34} {agg['shares']:>4.1f} shares  "
            f"{agg['earned'] * 100:+7.1f} WP  your rate {ratio:>4.1f}x corpus"
        )


def prices(tax_path):
    """Print the corpus price list: WP value of one death / kill / 1-for-1 trade."""
    with open(tax_path) as f:
        tax = json.load(f)
    print(f"corpus prices from {tax['matches']} matches (vs a quiet minute)\n")
    print(f"  {'state':<28} {'death':>7} {'kill':>7} {'1-for-1':>8}")
    for ph in ("early", "mid", "late"):
        for gold in GOLD_BUCKETS:
            for obj in ("no-obj", "obj"):
                key = f"{ph}|{gold}|{obj}"
                entry = tax["full"].get(key)
                if not entry:
                    continue
                cells = [
                    f"{entry[name] * 100:+.1f}%" if name in entry else "--"
                    for name, _ in PRICED
                ]
                print(
                    f"  {key.replace('|', ', '):<28} "
                    f"{cells[0]:>7} {cells[1]:>7} {cells[2]:>8}"
                )
