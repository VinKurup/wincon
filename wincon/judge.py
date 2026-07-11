"""Phase 4, first grader: price deaths against the corpus.

`wincon tax` builds the death-tax table from the corpus: for every game-state
bucket (phase x gold state x objective-pending), the average win-probability
change in minutes where a team suffered exactly one death versus minutes with
none. The difference is the marginal WP cost of a death in that situation —
learned from thousands of strangers' games, independent of any single outcome.

`wincon judge` prices your own deaths with that table and compares your
death *rate* per bucket against the corpus baseline: where you donate the
most win probability, and whether you die there more often than the field.
"""

import gzip
import json
import sqlite3
from collections import defaultdict

import pandas as pd

from . import db
from .config import CORPUS_DB_PATH
from .deaths import objective_spawns, phase
from .features import frame_states, team_of
from .model import FEATURES
from .swings import load_model

PRE_OBJECTIVE_WINDOW_MS = 90_000
MIN_DEATHS_PER_BUCKET = 50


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
    """Yield per-team transition rows: (bucket, deaths, wp_delta, ts)."""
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
        for event in frames[i]["events"]:
            if event["type"] == "CHAMPION_KILL":
                team = teams.get(event.get("victimId"))
                if team:
                    deaths[team] += 1
        delta_blue = float(p_blue[i] - p_blue[i - 1])
        for team, sign in ((100, 1), (200, -1)):
            yield (
                bucket_key(t_cur, sign * states[i - 1]["gold_diff"], pre_obj),
                deaths[team],
                sign * delta_blue,
                t_cur,
            )


def build_tax(model_path, out_path, patches=None):
    model = load_model(model_path)
    conn = sqlite3.connect(CORPUS_DB_PATH)
    conn.execute("PRAGMA busy_timeout=10000")

    acc = defaultdict(lambda: {0: [0.0, 0], 1: [0.0, 0], 2: [0.0, 0]})
    deaths_total = defaultdict(int)
    n_matches = 0
    for mgz, tgz in conn.execute("SELECT match_gz, timeline_gz FROM matches"):
        match = json.loads(gzip.decompress(mgz))
        if patches and not any(
            match["info"]["gameVersion"].startswith(p) for p in patches
        ):
            continue
        timeline = json.loads(gzip.decompress(tgz))
        for key, deaths, delta, _ in match_transitions(match, timeline, model):
            slot = acc[key][min(deaths, 2)]
            slot[0] += delta
            slot[1] += 1
            deaths_total[key] += deaths
        n_matches += 1
        if n_matches % 1000 == 0:
            print(f"  {n_matches} matches...")

    def summarize(groups, dtotals):
        """Collapse {ndeaths: [sum, n]} accumulators into a tax entry."""
        out = {}
        for key, slots in groups.items():
            (s0, n0), (s1, n1) = slots[0], slots[1]
            if n1 < MIN_DEATHS_PER_BUCKET or n0 == 0:
                continue
            minutes = n0 + n1 + slots[2][1]
            out[key] = {
                "tax": (s1 / n1) - (s0 / n0),
                "n_death_minutes": n1,
                "n_minutes": minutes,
                # per-player per-minute: a team-minute exposes 5 players
                "death_rate": dtotals[key] / (minutes * 5),
            }
        return out

    # Marginal fallbacks for thin buckets: phase|gold, then phase alone.
    def marginal(reduce_key):
        groups = defaultdict(lambda: {0: [0.0, 0], 1: [0.0, 0], 2: [0.0, 0]})
        dtotals = defaultdict(int)
        for key, slots in acc.items():
            rkey = reduce_key(key)
            dtotals[rkey] += deaths_total[key]
            for nd, (s, n) in slots.items():
                groups[rkey][nd][0] += s
                groups[rkey][nd][1] += n
        return summarize(groups, dtotals)

    artifact = {
        "model": str(model_path),
        "matches": n_matches,
        "full": summarize(acc, deaths_total),
        "phase_gold": marginal(lambda k: "|".join(k.split("|")[:2])),
        "phase": marginal(lambda k: k.split("|")[0]),
    }
    with open(out_path, "w") as f:
        json.dump(artifact, f, indent=1)
    print(
        f"death-tax table from {n_matches} matches -> {out_path} "
        f"({len(artifact['full'])} full buckets, {len(artifact['phase_gold'])} fallbacks)"
    )


def lookup(tax, key):
    """Full bucket, else phase|gold marginal, else phase-level."""
    for level, k in (
        ("full", key),
        ("phase_gold", "|".join(key.split("|")[:2])),
        ("phase", key.split("|")[0]),
    ):
        if k in tax[level]:
            return tax[level][k]
    return None


def judge(riot_id, model_path, tax_path):
    conn = db.connect()
    puuid = db.get_puuid(conn, riot_id)
    if puuid is None:
        raise SystemExit(f"no data for {riot_id} — run `wincon pull` first")
    model = load_model(model_path)
    with open(tax_path) as f:
        tax = json.load(f)

    per_bucket = defaultdict(lambda: {"deaths": 0, "wp": 0.0, "minutes": 0})
    totals = {True: [0.0, 0], False: [0.0, 0]}  # win -> [wp donated, games]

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

        donated = 0.0
        states = list(frame_states(match, timeline))
        if len(states) < 6:
            continue
        frames = timeline["info"]["frames"]
        spawns = objective_spawns(timeline)
        n_games += 1
        for i in range(1, len(states)):
            t_prev, t_cur = frames[i - 1]["timestamp"], frames[i]["timestamp"]
            key = bucket_key(
                t_cur,
                sign * states[i - 1]["gold_diff"],
                transition_pre_obj(t_prev, t_cur, spawns),
            )
            per_bucket[key]["minutes"] += 1
            my_deaths = sum(
                1
                for e in frames[i]["events"]
                if e["type"] == "CHAMPION_KILL" and e.get("victimId") == my_id
            )
            if my_deaths:
                entry = lookup(tax, key)
                if entry:
                    cost = entry["tax"] * my_deaths
                    per_bucket[key]["deaths"] += my_deaths
                    per_bucket[key]["wp"] += cost
                    donated += cost
        totals[me["win"]][0] += donated
        totals[me["win"]][1] += 1

    print(f"death tax for {riot_id} across {n_games} games")
    print(f"(corpus: {tax['matches']} matches, model {tax['model']})\n")
    for win, label in ((True, "wins"), (False, "losses")):
        wp, games = totals[win]
        if games:
            print(f"  {label}: {wp * 100:+.0f} WP points donated over {games} games "
                  f"({wp / games * 100:+.1f}/game)")

    print("\nwhere you donate the most (vs corpus death rate in that situation):")
    ranked = sorted(per_bucket.items(), key=lambda kv: kv[1]["wp"])[:8]
    for key, agg in ranked:
        if agg["deaths"] == 0:
            continue
        entry = lookup(tax, key)
        your_rate = agg["deaths"] / agg["minutes"] if agg["minutes"] else 0
        ratio = your_rate / entry["death_rate"] if entry and entry["death_rate"] else 0
        label = key.replace("|", ", ")
        print(
            f"  {label:<34} {agg['deaths']:>3} deaths  "
            f"{agg['wp'] * 100:+7.1f} WP  your rate {ratio:>4.1f}x corpus"
        )
