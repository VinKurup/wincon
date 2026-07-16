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
import json
import shutil
import sqlite3
from collections import Counter

from .config import CORPUS_DB_PATH, DATA_DIR


def corpus_patches():
    """Counter of (major, minor) patch -> match count over the whole corpus."""
    conn = sqlite3.connect(CORPUS_DB_PATH)
    conn.execute("PRAGMA busy_timeout=10000")
    counts = Counter()
    for (mgz,) in conn.execute("SELECT match_gz FROM matches"):
        ver = json.loads(gzip.decompress(mgz))["info"].get("gameVersion", "")
        parts = ver.split(".")[:2]
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            counts[(int(parts[0]), int(parts[1]))] += 1
    return counts


def retrain(min_matches, patch=None, force=False):
    if patch is None:
        print("scanning corpus for patch counts...")
        counts = corpus_patches()
        for (maj, mnr), n in sorted(counts.items()):
            print(f"  {maj}.{mnr}: {n} matches")
        eligible = [p for p, n in counts.items() if n >= min_matches]
        if not eligible:
            raise SystemExit(f"no patch has {min_matches}+ matches yet")
        maj, mnr = max(eligible)
        patch = f"{maj}.{mnr}"
        print(f"newest patch with {min_matches}+ matches: {patch}")

    tag = patch.replace(".", "")
    features_path = DATA_DIR / f"features-{tag}.csv"
    model_path = DATA_DIR / f"winprob-{tag}.json"
    tax_path = DATA_DIR / f"deathtax-{tag}.json"

    if force or not features_path.exists():
        from .features import extract

        print(f"\nextracting features -> {features_path}")
        extract(str(features_path), patches=[patch])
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
        build_tax(str(model_path), str(tax_path), patches=[patch])
    else:
        print(f"{tax_path.name} exists, skipping price table")

    shutil.copyfile(model_path, DATA_DIR / "winprob-current.json")
    shutil.copyfile(tax_path, DATA_DIR / "deathtax-current.json")
    print(f"\nwinprob-current.json and deathtax-current.json now point at patch {patch}")
