from . import db
from .config import DB_PATH, RANKED_SOLO_QUEUE
from .riot import RiotClient


def pull(riot_id, count):
    name, _, tag = riot_id.partition("#")
    if not tag:
        raise SystemExit(f"riot id must be name#tag, got {riot_id!r}")

    client = RiotClient()
    conn = db.connect()

    account = client.account_by_riot_id(name, tag)
    puuid = account["puuid"]
    db.save_player(conn, riot_id, puuid)
    print(f"{riot_id} -> puuid {puuid[:12]}...")

    ids = []
    start = 0
    while len(ids) < count:
        page = client.match_ids(
            puuid, start=start, count=min(100, count - len(ids)), queue=RANKED_SOLO_QUEUE
        )
        if not page:
            break
        ids.extend(page)
        start += len(page)
    print(f"{len(ids)} ranked solo-queue match ids found")

    new = 0
    for i, match_id in enumerate(ids, 1):
        if not db.have(conn, "matches", match_id):
            db.store(conn, "matches", match_id, client.match(match_id))
            new += 1
        if not db.have(conn, "timelines", match_id):
            db.store(conn, "timelines", match_id, client.timeline(match_id))
        if i % 10 == 0 or i == len(ids):
            print(f"  {i}/{len(ids)}")

    print(f"done: {new} new matches stored in {DB_PATH}")
