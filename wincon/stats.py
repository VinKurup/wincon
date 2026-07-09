from collections import Counter

from . import db


def stats(riot_id):
    """Sanity-check stored data against op.gg: games, winrate, top champions."""
    conn = db.connect()
    puuid = db.get_puuid(conn, riot_id)
    if puuid is None:
        raise SystemExit(f"no data for {riot_id} — run `wincon pull` first")

    games = wins = 0
    champs = Counter()
    kills = deaths = assists = 0
    for match in db.iter_matches(conn):
        me = next(
            (p for p in match["info"]["participants"] if p["puuid"] == puuid), None
        )
        if me is None:
            continue
        games += 1
        wins += me["win"]
        champs[me["championName"]] += 1
        kills += me["kills"]
        deaths += me["deaths"]
        assists += me["assists"]

    if games == 0:
        raise SystemExit("no stored matches for this player — run `wincon pull` first")

    print(f"{riot_id}: {games} games, {wins}W {games - wins}L ({wins / games:.1%})")
    print(f"avg KDA: {kills / games:.1f}/{deaths / games:.1f}/{assists / games:.1f}")
    print("top champions:", ", ".join(f"{c} x{n}" for c, n in champs.most_common(5)))
