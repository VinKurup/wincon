"""One-command retrain against the newest patch with enough corpus games.

`wincon retrain` scans the corpus for the newest patch with at least
--min-matches games, then runs the full chain for it — feature extraction,
model training, price-table build — into patch-stamped files under data/.
Steps whose outputs already exist are skipped (--force redoes them), so the
command is cheap to run on a schedule: it does real work only when a new
patch crosses the threshold. Finally the data/winprob-current.json and
data/deathtax-current.json files that swings/judge/prices read by default
are repointed at the chosen patch's artifacts.
"""

import gzip
import shutil
import sqlite3
from collections import Counter

import orjson

from .config import CORPUS_DB_PATH, DATA_DIR


def corpus_patches(corpus_db):
    """Counter of (major, minor) patch -> match count over the whole corpus.

    Backed by an incremental patch_cache table in the corpus db: only matches
    not yet cached get decompressed, so a scan with no new matches is a single
    SELECT and the daily cron no-op costs milliseconds.
    """
    conn = sqlite3.connect(corpus_db)
    conn.execute("PRAGMA busy_timeout=10000")
    conn.execute(
        "CREATE TABLE IF NOT EXISTS patch_cache (match_id TEXT PRIMARY KEY, patch TEXT)"
    )
    new = []
    for mid, mgz in conn.execute(
        "SELECT m.match_id, m.match_gz FROM matches m"
        " LEFT JOIN patch_cache c ON c.match_id = m.match_id"
        " WHERE c.match_id IS NULL"
    ):
        ver = orjson.loads(gzip.decompress(mgz))["info"].get("gameVersion", "")
        parts = ver.split(".")[:2]
        ok = len(parts) == 2 and all(p.isdigit() for p in parts)
        # malformed/aborted matches cache as "" so they are never rescanned
        new.append((mid, ".".join(parts) if ok else ""))
    if new:
        conn.executemany("INSERT OR REPLACE INTO patch_cache VALUES (?, ?)", new)
        conn.commit()
        print(f"  cached patch for {len(new)} new matches")

    counts = Counter()
    for patch, n in conn.execute(
        "SELECT patch, COUNT(*) FROM patch_cache WHERE patch != '' GROUP BY patch"
    ):
        maj, mnr = patch.split(".")
        counts[(int(maj), int(mnr))] += n
    return counts


def retrain(min_matches, patch=None, force=False, corpus_db=None, label=""):
    corpus_db = corpus_db or CORPUS_DB_PATH
    if patch is None:
        print(f"scanning {corpus_db} for patch counts...")
        counts = corpus_patches(corpus_db)
        for (maj, mnr), n in sorted(counts.items()):
            print(f"  {maj}.{mnr}: {n} matches")
        eligible = [p for p, n in counts.items() if n >= min_matches]
        if not eligible:
            raise SystemExit(f"no patch has {min_matches}+ matches yet")
        maj, mnr = max(eligible)
        patch = f"{maj}.{mnr}"
        print(f"newest patch with {min_matches}+ matches: {patch}")

    tag = f"{label}-{patch.replace('.', '')}" if label else patch.replace(".", "")
    features_path = DATA_DIR / f"features-{tag}.csv"
    model_path = DATA_DIR / f"winprob-{tag}.json"
    tax_path = DATA_DIR / f"deathtax-{tag}.json"

    if force or not features_path.exists():
        from .features import extract

        print(f"\nextracting features -> {features_path}")
        extract(str(features_path), patches=[patch], corpus_db=corpus_db)
    else:
        print(f"\n{features_path.name} exists, skipping extraction")

    if force or not model_path.exists():
        from .model import train

        print(f"\ntraining model -> {model_path}")
        train(str(features_path), str(model_path))
    else:
        print(f"{model_path.name} exists, skipping training")

    if force or not tax_path.exists():
        from .judge import build_tax

        print(f"\nbuilding price table -> {tax_path}")
        build_tax(str(model_path), str(tax_path), patches=[patch], corpus_db=corpus_db)
    else:
        print(f"{tax_path.name} exists, skipping price table")

    prefix = f"{label}-" if label else ""
    shutil.copyfile(model_path, DATA_DIR / f"winprob-{prefix}current.json")
    shutil.copyfile(tax_path, DATA_DIR / f"deathtax-{prefix}current.json")
    print(
        f"\nwinprob-{prefix}current.json and deathtax-{prefix}current.json "
        f"now point at patch {patch}"
    )
