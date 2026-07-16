"""Phase 4: price deaths AND kills against the corpus, conditioned on role.

`wincon tax` builds the price table from the corpus. Each team-minute is
labeled with the deaths the team suffered and the kills it scored, then
bucketed by game state (phase x gold state x objective-pending). Against the
quiet-minute baseline (0 deaths, 0 kills), three marginal prices fall out:

  tax    — WP change in a (1 death, 0 kill) minute vs quiet
  credit — WP change in a (0 death, 1 kill) minute vs quiet
  trade  — WP change in a (1 death, 1 kill) minute vs quiet

Tax and credit are additionally split by teamPosition (whose death / whose
kill), because an ADC death does not cost what a support death costs. Thin
role cells fall back to the role-agnostic price, then to coarser state
marginals.

`wincon judge` prices your own games with that table into a net ledger: your
deaths cost your role's tax, your kills and assists earn a share of the
killer's-role credit (split evenly among killer + assisters so a team kill is
never double-counted), and your per-situation rates are compared to what the
corpus expects of a player in YOUR role in that situation.

`wincon prices [--role BOTTOM]` prints the table.
"""

import gzip
import json
import sqlite3
from collections import Counter, defaultdict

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
ROLES = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")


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


def role_map(match):
    """participantId -> teamPosition ("" when Riot didn't assign one)."""
    return {
        p["participantId"]: p.get("teamPosition", "")
        for p in match["info"]["participants"]
    }


def match_transitions(match, timeline, model):
    """Yield per-team-minute rows: (bucket, death_roles, kill_events, delta, ts).

    death_roles: victim teamPosition per death the team suffered that minute.
    kill_events: (killer_role, participant_roles) per kill the team scored,
    participant_roles covering killer + assisters for share accounting.
    """
    teams = team_of(match)
    roles = role_map(match)
    states = list(frame_states(match, timeline))
    if len(states) < 6:
        return
    frames = timeline["info"]["frames"]
    p_blue = model.predict_proba(pd.DataFrame(states)[FEATURES])[:, 1]
    spawns = objective_spawns(timeline)

    for i in range(1, len(states)):
        t_prev, t_cur = frames[i - 1]["timestamp"], frames[i]["timestamp"]
        pre_obj = transition_pre_obj(t_prev, t_cur, spawns)
        deaths = {100: [], 200: []}
        kills = {100: [], 200: []}
        for event in frames[i]["events"]:
            if event["type"] != "CHAMPION_KILL":
                continue
            victim = event.get("victimId")
            if victim in teams:
                deaths[teams[victim]].append(roles.get(victim, ""))
            killer = event.get("killerId")
            if killer in teams:
                helpers = event.get("assistingParticipantIds", [])
                kills[teams[killer]].append(
                    (
                        roles.get(killer, ""),
                        [roles.get(pid, "") for pid in (killer, *helpers)],
                    )
                )
        delta_blue = float(p_blue[i] - p_blue[i - 1])
        for team, sign in ((100, 1), (200, -1)):
            yield (
                bucket_key(t_cur, sign * states[i - 1]["gold_diff"], pre_obj),
                deaths[team],
                kills[team],
                sign * delta_blue,
                t_cur,
            )


def build_tax(model_path, out_path, patches=None, corpus_db=None):
    model = load_model(model_path)
    conn = sqlite3.connect(corpus_db or CORPUS_DB_PATH)
    conn.execute("PRAGMA busy_timeout=10000")

    # acc[bucket][(deaths, kills)] = [sum of wp deltas, minutes]; counts cap at 2.
    acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    # role_acc[bucket][("tax"|"credit", role)] = [sum, minutes] for the pure
    # single-event minutes attributable to one role.
    role_acc = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
    deaths_total = defaultdict(int)
    kills_total = defaultdict(int)
    role_deaths = defaultdict(lambda: defaultdict(int))
    role_shares = defaultdict(lambda: defaultdict(float))

    n_matches = 0
    for mgz, tgz in conn.execute("SELECT match_gz, timeline_gz FROM matches"):
        match = orjson.loads(gzip.decompress(mgz))
        if patches and not any(
            match["info"]["gameVersion"].startswith(p) for p in patches
        ):
            continue
        timeline = orjson.loads(gzip.decompress(tgz))
        for key, death_roles, kill_events, delta, _ in match_transitions(
            match, timeline, model
        ):
            d, k = len(death_roles), len(kill_events)
            slot = acc[key][(min(d, 2), min(k, 2))]
            slot[0] += delta
            slot[1] += 1
            deaths_total[key] += d
            kills_total[key] += k
            for r in death_roles:
                if r:
                    role_deaths[key][r] += 1
            for _, participants in kill_events:
                share = 1.0 / len(participants)
                for r in participants:
                    if r:
                        role_shares[key][r] += share
            if (d, k) == (1, 0) and death_roles[0]:
                slot = role_acc[key][("tax", death_roles[0])]
                slot[0] += delta
                slot[1] += 1
            elif (d, k) == (0, 1) and kill_events[0][0]:
                slot = role_acc[key][("credit", kill_events[0][0])]
                slot[0] += delta
                slot[1] += 1
        n_matches += 1
        if n_matches % 1000 == 0:
            print(f"  {n_matches} matches...")

    def summarize(groups, rgroups, dtotals, ktotals, rdeaths, rshares):
        """Collapse the accumulators into price entries."""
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
            roles = {}
            for r in ROLES:
                rentry = {}
                for name in ("tax", "credit"):
                    s, n = rgroups[key].get((name, r), (0.0, 0))
                    if n >= MIN_MINUTES_PER_CELL:
                        rentry[name] = (s / n) - base
                        rentry[f"n_{name}_minutes"] = n
                if rentry:
                    # per that-role-slot per-minute (one player per role per team)
                    rentry["death_rate"] = rdeaths[key].get(r, 0) / minutes
                    rentry["share_rate"] = rshares[key].get(r, 0.0) / minutes
                    roles[r] = rentry
            if roles:
                entry["roles"] = roles
            if roles or any(name in entry for name, _ in PRICED):
                out[key] = entry
        return out

    # Marginal fallbacks for thin buckets: phase|gold, then phase alone.
    def marginal(reduce_key):
        g = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
        rg = defaultdict(lambda: defaultdict(lambda: [0.0, 0]))
        dt = defaultdict(int)
        kt = defaultdict(int)
        rd = defaultdict(lambda: defaultdict(int))
        rs = defaultdict(lambda: defaultdict(float))
        for key in acc:
            rkey = reduce_key(key)
            dt[rkey] += deaths_total[key]
            kt[rkey] += kills_total[key]
            for cell, (s, n) in acc[key].items():
                g[rkey][cell][0] += s
                g[rkey][cell][1] += n
            for cell, (s, n) in role_acc[key].items():
                rg[rkey][cell][0] += s
                rg[rkey][cell][1] += n
            for r, n in role_deaths[key].items():
                rd[rkey][r] += n
            for r, v in role_shares[key].items():
                rs[rkey][r] += v
        return summarize(g, rg, dt, kt, rd, rs)

    artifact = {
        "model": str(model_path),
        "matches": n_matches,
        "full": summarize(
            acc, role_acc, deaths_total, kills_total, role_deaths, role_shares
        ),
        "phase_gold": marginal(lambda k: "|".join(k.split("|")[:2])),
        "phase": marginal(lambda k: k.split("|")[0]),
    }
    with open(out_path, "w") as f:
        json.dump(artifact, f, indent=1)
    print(
        f"price table from {n_matches} matches -> {out_path} "
        f"({len(artifact['full'])} full buckets, {len(artifact['phase_gold'])} fallbacks)"
    )


def _levels(key):
    return (
        ("full", key),
        ("phase_gold", "|".join(key.split("|")[:2])),
        ("phase", key.split("|")[0]),
    )


def lookup(tax, key, component="tax", role=None):
    """Most specific price available: role-specific across state levels first,
    then role-agnostic, full bucket before marginals at each step."""
    if role:
        for level, k in _levels(key):
            sub = tax[level].get(k, {}).get("roles", {}).get(role)
            if sub and component in sub:
                return sub
    for level, k in _levels(key):
        entry = tax[level].get(k)
        if entry and component in entry:
            return entry
    return None


def corpus_rate(tax, key, kind, role=None):
    """Expected per-minute rate ("death" or "share") for a player of `role`.

    Role rates are per role-slot minute; the team-level fallbacks
    (death_rate / kill_rate) are per player-minute — the same basis."""
    for level, k in _levels(key):
        entry = tax[level].get(k)
        if not entry:
            continue
        sub = entry.get("roles", {}).get(role, {})
        if f"{kind}_rate" in sub:
            return sub[f"{kind}_rate"]
        team_field = "death_rate" if kind == "death" else "kill_rate"
        if team_field in entry:
            return entry[team_field]
    return 0.0


def judge(riot_id, model_path, tax_path):
    conn = db.connect()
    puuid = db.get_puuid(conn, riot_id)
    if puuid is None:
        raise SystemExit(f"no data for {riot_id} — run `wincon pull` first")
    load_model(model_path)  # fail fast if missing; prices come from the table
    with open(tax_path) as f:
        tax = json.load(f)

    per_bucket = defaultdict(
        lambda: {
            "deaths": 0,
            "exp_deaths": 0.0,
            "shares": 0.0,
            "exp_shares": 0.0,
            "donated": 0.0,
            "earned": 0.0,
            "minutes": 0,
        }
    )
    totals = {True: [0.0, 0.0, 0], False: [0.0, 0.0, 0]}  # win -> [donated, earned, games]
    my_roles = Counter()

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
        timeline = orjson.loads(row[0])
        my_id = me["participantId"]
        my_role = me.get("teamPosition", "")
        sign = 1 if me["teamId"] == 100 else -1
        roles = role_map(match)

        states = list(frame_states(match, timeline))
        if len(states) < 6:
            continue
        frames = timeline["info"]["frames"]
        spawns = objective_spawns(timeline)
        n_games += 1
        my_roles[my_role or "?"] += 1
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
            agg["exp_deaths"] += corpus_rate(tax, key, "death", my_role)
            agg["exp_shares"] += corpus_rate(tax, key, "share", my_role)
            my_deaths = 0
            for e in frames[i]["events"]:
                if e["type"] != "CHAMPION_KILL":
                    continue
                if e.get("victimId") == my_id:
                    my_deaths += 1
                helpers = e.get("assistingParticipantIds", [])
                if e.get("killerId") == my_id or my_id in helpers:
                    share = 1.0 / (1 + len(helpers))
                    entry = lookup(tax, key, "credit", roles.get(e.get("killerId"), ""))
                    if entry:
                        gain = entry["credit"] * share
                        agg["shares"] += share
                        agg["earned"] += gain
                        earned += gain
            if my_deaths:
                entry = lookup(tax, key, "tax", my_role)
                if entry:
                    cost = entry["tax"] * my_deaths
                    agg["deaths"] += my_deaths
                    agg["donated"] += cost
                    donated += cost
        totals[me["win"]][0] += donated
        totals[me["win"]][1] += earned
        totals[me["win"]][2] += 1

    role_str = ", ".join(f"{r} {n}" for r, n in my_roles.most_common())
    print(f"net win-probability ledger for {riot_id} across {n_games} games ({role_str})")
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

    print("\nwhere you donate the most (rate vs corpus players in your role):")
    for key, agg in sorted(per_bucket.items(), key=lambda kv: kv[1]["donated"])[:8]:
        if agg["deaths"] == 0:
            continue
        ratio = agg["deaths"] / agg["exp_deaths"] if agg["exp_deaths"] else 0
        print(
            f"  {key.replace('|', ', '):<34} {agg['deaths']:>4} deaths  "
            f"{agg['donated'] * 100:+7.1f} WP  your rate {ratio:>4.1f}x corpus"
        )

    print("\nwhere you earn the most (kill participation vs corpus in your role):")
    for key, agg in sorted(per_bucket.items(), key=lambda kv: -kv[1]["earned"])[:8]:
        if agg["shares"] == 0:
            continue
        ratio = agg["shares"] / agg["exp_shares"] if agg["exp_shares"] else 0
        print(
            f"  {key.replace('|', ', '):<34} {agg['shares']:>4.1f} shares  "
            f"{agg['earned'] * 100:+7.1f} WP  your rate {ratio:>4.1f}x corpus"
        )


def prices(tax_path, role=None):
    """Print the corpus price list: WP value of one death / kill / 1-for-1 trade."""
    with open(tax_path) as f:
        tax = json.load(f)
    if role:
        role = role.upper()
        if role not in ROLES:
            raise SystemExit(f"unknown role {role}; one of {', '.join(ROLES)}")
    scope = f", {role} deaths/kills" if role else ""
    print(f"corpus prices from {tax['matches']} matches (vs a quiet minute{scope})\n")
    print(f"  {'state':<28} {'death':>7} {'kill':>7} {'1-for-1':>8}")
    for ph in ("early", "mid", "late"):
        for gold in GOLD_BUCKETS:
            for obj in ("no-obj", "obj"):
                key = f"{ph}|{gold}|{obj}"
                entry = tax["full"].get(key)
                if not entry:
                    continue
                source = entry.get("roles", {}).get(role, {}) if role else entry
                cells = [
                    f"{source[name] * 100:+.1f}%" if name in source else "--"
                    for name in ("tax", "credit")
                ]
                # trades stay team-level: too thin to split by role
                cells.append(f"{entry['trade'] * 100:+.1f}%" if "trade" in entry else "--")
                print(
                    f"  {key.replace('|', ', '):<28} "
                    f"{cells[0]:>7} {cells[1]:>7} {cells[2]:>8}"
                )
