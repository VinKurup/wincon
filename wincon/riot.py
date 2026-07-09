import time
from collections import deque

import requests

from .config import REGION, RIOT_API_KEY


class RateLimiter:
    """Sliding-window limiter matching dev-key limits (20 req/s, 100 req/2 min)."""

    def __init__(self, windows=((1.0, 20), (120.0, 100))):
        self.windows = [(secs, cap, deque()) for secs, cap in windows]

    def wait(self):
        while True:
            now = time.monotonic()
            delay = 0.0
            for secs, cap, calls in self.windows:
                while calls and now - calls[0] > secs:
                    calls.popleft()
                if len(calls) >= cap:
                    delay = max(delay, secs - (now - calls[0]))
            if delay <= 0:
                break
            time.sleep(delay + 0.01)
        for _, _, calls in self.windows:
            calls.append(time.monotonic())


class RiotClient:
    def __init__(self, api_key=None):
        self.api_key = api_key or RIOT_API_KEY
        if not self.api_key:
            raise SystemExit(
                "RIOT_API_KEY is not set. Copy .env.example to .env and paste your key "
                "from https://developer.riotgames.com"
            )
        self.session = requests.Session()
        self.session.headers["X-Riot-Token"] = self.api_key
        self.limiter = RateLimiter()
        self.base = f"https://{REGION}.api.riotgames.com"

    def _get(self, path, params=None, retries=5):
        url = self.base + path
        for attempt in range(retries):
            self.limiter.wait()
            resp = self.session.get(url, params=params, timeout=30)
            if resp.status_code == 429:
                time.sleep(int(resp.headers.get("Retry-After", "10")))
                continue
            if resp.status_code >= 500:
                time.sleep(2**attempt)
                continue
            if resp.status_code == 403:
                raise SystemExit("403 from Riot API — key expired or invalid. Refresh it in .env.")
            resp.raise_for_status()
            return resp.json()
        raise RuntimeError(f"giving up on {url} after {retries} attempts")

    def account_by_riot_id(self, game_name, tag_line):
        return self._get(f"/riot/account/v1/accounts/by-riot-id/{game_name}/{tag_line}")

    def match_ids(self, puuid, start=0, count=100, queue=None):
        params = {"start": start, "count": count}
        if queue is not None:
            params["queue"] = queue
        return self._get(f"/lol/match/v5/matches/by-puuid/{puuid}/ids", params=params)

    def match(self, match_id):
        return self._get(f"/lol/match/v5/matches/{match_id}")

    def timeline(self, match_id):
        return self._get(f"/lol/match/v5/matches/{match_id}/timeline")
