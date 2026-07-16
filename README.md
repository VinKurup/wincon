# WinCon

**Win probability added for League of Legends — grade the decision, not the outcome.**

WinCon is what xG is to soccer and Corsi/Fenwick are to hockey, applied to League of
Legends solo queue: an expected-value layer over your match history that separates
decision quality from result. A recall can be correct and get you killed; a coinflip
engage can be wrong and win the game. WinCon judges the call, not the coinflip.

## How it works

1. **Ingest** — pulls your ranked match history and per-match timelines from the
   official [Riot match-v5 API](https://developer.riotgames.com/apis#match-v5)
   (game-state snapshots every 60s plus every discrete event: kills, deaths, item
   purchases, wards, objectives, recalls).
2. **Model** — a win-probability model (gradient-boosted trees) trained on a corpus of
   ranked matches from the same elo band estimates each team's win probability at any
   game state, validated on calibration (reliability diagrams / ECE), not just accuracy.
3. **Win probability added (WPA)** — each decision visible in the timeline is scored by
   how it moved expected win probability, evaluated against the corpus average of
   similar states — i.e. what happened *on average* when players in your situation made
   that choice vs. the alternatives. This is what makes the grading process-based
   rather than results-based: one game's outcome never decides whether the call was right.
4. **Patterns** — recurring leaks are aggregated across your wins and losses
   ("deaths between 20–25 min with dragon spawning inside 60s occur 2.3× more often
   than the corpus baseline") and surfaced as plain-language review notes.

The methodology follows the win-probability-added framework formalized in
*Win probability estimation for strategic decision-making in esports* (M.Sc. thesis,
2024), adapted for personal solo-queue review.

## Status

Early development. Phase 1 (ingest + storage) is functional; the corpus crawler and
model are in progress.

- [x] Phase 1 — pull own match history + timelines into SQLite (`wincon pull`)
- [x] Phase 2 — corpus crawler for same-elo ranked matches (Go, built on
      [gotaskqueue](https://github.com/VinKurup/gotaskqueue) for retries/backoff/DLQ):
      `go run ./crawler -target 20000 -tiers EMERALD,DIAMOND` from the repo root.
      Stores gzipped match+timeline JSON in `data/corpus.db`; safe to kill and
      rerun — SQLite state makes resume automatic.
- [x] Phase 3 — win-probability model + calibration report (`wincon train`:
      XGBoost vs gold+time baseline, match-level split, ECE/reliability/phase
      accuracy; 0.705 acc / 0.025 ECE on the first 7k-match corpus)
- [x] Phase 3.5 — `wincon swings`: per-game win-prob curve from your team's
      perspective; prints the biggest drops with that minute's events
- [x] Phase 4a — price table: `wincon tax` learns the marginal WP value of a
      death, a kill, and a 1-for-1 trade per game-state bucket (phase x gold
      state x objective-pending) from the corpus, each measured against the
      quiet-minute baseline; `wincon prices` prints the table. `wincon judge`
      turns your games into a net WP ledger — deaths cost the tax, kills and
      assists earn a share of the credit — and compares your per-situation
      rates to the corpus baseline
- [x] Phase 4b — role-conditioned prices: tax and credit split by teamPosition
      (an ADC death is not a support death), judge compares your rates to
      corpus players in your role, `wincon prices --role BOTTOM`; crawler
      target raised to 100k matches/patch to feed the finer buckets
- [ ] Phase 4c — more graders (recall timing, objective presence),
      recurring-pattern report, cohort comparison vs same-role winners

## Setup

Requires Python 3.11+ and a Riot API key from
[developer.riotgames.com](https://developer.riotgames.com).

```bash
pip install -e .
cp .env.example .env   # then paste your RIOT_API_KEY into .env
```

## Usage

```bash
# pull your last 200 ranked solo-queue matches + timelines into data/wincon.db
wincon pull --riot-id "name#tag" --count 200

# sanity-check what's stored (games, winrate, top champions) against op.gg
wincon stats --riot-id "name#tag"

# retrain model + price table once a new patch has 5k+ corpus games; no-op otherwise.
# Runs wherever corpus.db lives (e.g. `docker compose run --rm retrain` on the
# crawler box, cron-able); swings/judge/prices read the resulting
# data/winprob-current.json and data/deathtax-current.json.
wincon retrain

# aspirational corpus: the crawler-master compose service fills corpus-master.db
# with Master+ games; retrain it with a label to get a second price table,
# then compare yourself against it instead of your peers
wincon retrain --corpus data/corpus-master.db --label master
wincon judge --tax data/deathtax-master-current.json
```

If the `wincon` command isn't on your PATH, `python -m wincon <command>` is equivalent.

## Data use & API compliance

- Uses only official Riot APIs: `account-v1` (Riot ID → PUUID) and `match-v5`
  (matches + timelines). No replay-file parsing, no game-client scraping, no
  in-game overlay, and nothing that interacts with a live game.
- A client-side sliding-window rate limiter enforces the key's limits
  (20 req/s, 100 req/2 min for development keys) and honors `Retry-After` on 429s.
- Data is stored locally in SQLite for personal analysis only.

WinCon is a personal improvement tool: post-game review only, using data equally
available to every player. It provides no in-game advantage or automation.

## Disclaimer

WinCon isn't endorsed by Riot Games and doesn't reflect the views or opinions of
Riot Games or anyone officially involved in producing or managing Riot Games
properties. Riot Games, and all associated properties are trademarks or registered
trademarks of Riot Games, Inc.
