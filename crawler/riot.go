package main

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strconv"
	"sync"
	"time"
)

// Sliding-window limiter matching dev-key limits (20 req/s, 100 req/2 min),
// shared across all queue workers.
type window struct {
	dur  time.Duration
	cap  int
	hits []time.Time
}

type RateLimiter struct {
	mu      sync.Mutex
	windows []*window
}

func NewRateLimiter() *RateLimiter {
	return &RateLimiter{windows: []*window{
		{dur: time.Second, cap: 20},
		{dur: 2 * time.Minute, cap: 100},
	}}
}

func (r *RateLimiter) Wait() {
	for {
		r.mu.Lock()
		now := time.Now()
		var delay time.Duration
		for _, w := range r.windows {
			i := 0
			for i < len(w.hits) && now.Sub(w.hits[i]) > w.dur {
				i++
			}
			w.hits = w.hits[i:]
			if len(w.hits) >= w.cap {
				if d := w.dur - now.Sub(w.hits[0]); d > delay {
					delay = d
				}
			}
		}
		if delay == 0 {
			for _, w := range r.windows {
				w.hits = append(w.hits, now)
			}
			r.mu.Unlock()
			return
		}
		r.mu.Unlock()
		time.Sleep(delay + 10*time.Millisecond)
	}
}

// fatalKeyError means the API key is expired/invalid; retrying is pointless.
type fatalKeyError struct{ msg string }

func (e fatalKeyError) Error() string { return e.msg }

var errNotFound = fmt.Errorf("not found (404)")

type RiotClient struct {
	key      string
	http     *http.Client
	limiter  *RateLimiter
	region   string // routing region for match-v5 (americas)
	platform string // platform for league/summoner-v4 (na1)
}

func (c *RiotClient) get(url string, out any) error {
	for attempt := 0; attempt < 5; attempt++ {
		c.limiter.Wait()
		req, err := http.NewRequest("GET", url, nil)
		if err != nil {
			return err
		}
		req.Header.Set("X-Riot-Token", c.key)
		resp, err := c.http.Do(req)
		if err != nil {
			time.Sleep(time.Duration(1<<attempt) * time.Second)
			continue
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		switch {
		case resp.StatusCode == http.StatusOK:
			return json.Unmarshal(body, out)
		case resp.StatusCode == http.StatusTooManyRequests:
			wait := 10
			if ra := resp.Header.Get("Retry-After"); ra != "" {
				if n, err := strconv.Atoi(ra); err == nil {
					wait = n
				}
			}
			time.Sleep(time.Duration(wait) * time.Second)
		case resp.StatusCode == http.StatusForbidden:
			return fatalKeyError{"403 from Riot API: key expired or invalid; refresh RIOT_API_KEY in .env and rerun (progress is saved)"}
		case resp.StatusCode == http.StatusNotFound:
			return errNotFound
		case resp.StatusCode >= 500:
			time.Sleep(time.Duration(1<<attempt) * time.Second)
		default:
			return fmt.Errorf("status %d for %s: %s", resp.StatusCode, url, body[:min(200, len(body))])
		}
	}
	return fmt.Errorf("giving up on %s after 5 attempts", url)
}

type leagueEntry struct {
	SummonerID string `json:"summonerId"`
	Puuid      string `json:"puuid"`
}

func (c *RiotClient) LeagueEntries(tier, division string, page int) ([]leagueEntry, error) {
	var out []leagueEntry
	url := fmt.Sprintf("https://%s.api.riotgames.com/lol/league/v4/entries/RANKED_SOLO_5x5/%s/%s?page=%d",
		c.platform, tier, division, page)
	return out, c.get(url, &out)
}

func (c *RiotClient) PuuidBySummonerID(id string) (string, error) {
	var out struct {
		Puuid string `json:"puuid"`
	}
	url := fmt.Sprintf("https://%s.api.riotgames.com/lol/summoner/v4/summoners/%s", c.platform, id)
	return out.Puuid, c.get(url, &out)
}

func (c *RiotClient) MatchIDs(puuid string, count int, sinceUnix int64) ([]string, error) {
	var out []string
	url := fmt.Sprintf("https://%s.api.riotgames.com/lol/match/v5/matches/by-puuid/%s/ids?queue=420&count=%d&startTime=%d",
		c.region, puuid, count, sinceUnix)
	return out, c.get(url, &out)
}

func (c *RiotClient) RawMatch(id string) (json.RawMessage, error) {
	var out json.RawMessage
	url := fmt.Sprintf("https://%s.api.riotgames.com/lol/match/v5/matches/%s", c.region, id)
	return out, c.get(url, &out)
}

func (c *RiotClient) RawTimeline(id string) (json.RawMessage, error) {
	var out json.RawMessage
	url := fmt.Sprintf("https://%s.api.riotgames.com/lol/match/v5/matches/%s/timeline", c.region, id)
	return out, c.get(url, &out)
}
