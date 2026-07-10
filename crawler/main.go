// Corpus crawler: gathers ranked solo-queue matches + timelines from a rank
// band into data/corpus.db, for training the win-probability model.
//
// Work is orchestrated by gotaskqueue (github.com/VinKurup/gotaskqueue):
//
//	seed   league page            -> player tasks
//	player puuid                  -> match tasks (deduped against the store)
//	match  match id               -> fetch match + timeline, store gzipped
//
// Two modes:
//
//	one-shot (default): crawl until -target matches are stored, then exit.
//	-daemon: maintain the invariant "-target matches fetched within the last
//	  -since-days days" forever. League pages are re-seeded every
//	  -seed-interval and players are revisited once their -cooldown-days
//	  cooldown lapses, so supply self-sustains without retuning -pages.
//
// SQLite is the durable state, so killing and rerunning resumes cleanly; the
// memory queue handles in-flight work, retries with backoff, and dead-letters
// anything that keeps failing.
//
// Run from the repo root (reads .env and writes data/ there):
//
//	go run ./crawler -daemon -tiers EMERALD,DIAMOND -pages 4
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"log"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	q "github.com/VinKurup/gotaskqueue"
)

type seedTask struct {
	Tier     string `json:"tier"`
	Division string `json:"division"`
	Page     int    `json:"page"`
}

type playerTask struct {
	Puuid      string `json:"puuid,omitempty"`
	SummonerID string `json:"summonerId,omitempty"`
}

type crawl struct {
	store     *Store
	client    *RiotClient
	queue     q.Queue
	target    int
	perPlayer int
	sinceDays int
	cooldown  time.Duration
	tiers     []string
	divisions []string
	pages     int

	// Match ids enqueued in the current seed cycle; swapped out on re-seed
	// so the daemon doesn't hold every id ever seen.
	enqueued atomic.Pointer[sync.Map]
	done     chan struct{}
	stopOnce sync.Once
}

func main() {
	target := flag.Int("target", 20000, "matches to store (one-shot) or keep fresh (-daemon)")
	daemon := flag.Bool("daemon", false, "run forever, maintaining the freshness target")
	tiers := flag.String("tiers", "DIAMOND", "comma-separated tiers to seed (EMERALD,DIAMOND,...)")
	divisions := flag.String("divisions", "I,II,III,IV", "comma-separated divisions to seed")
	pages := flag.Int("pages", 3, "league pages per tier/division (~205 players each)")
	perPlayer := flag.Int("matches-per-player", 20, "recent matches to take per player visit")
	sinceDays := flag.Int("since-days", 60, "match age cutoff and daemon freshness window")
	cooldownDays := flag.Int("cooldown-days", 5, "days before a player is revisited (-daemon)")
	seedInterval := flag.Duration("seed-interval", 24*time.Hour, "how often league pages are re-seeded (-daemon)")
	dbPath := flag.String("db", "data/corpus.db", "corpus database path")
	platform := flag.String("platform", "na1", "platform routing (league/summoner APIs)")
	region := flag.String("region", "americas", "regional routing (match API)")
	workers := flag.Int("workers", 2, "queue workers")
	flag.Parse()

	store, err := OpenStore(*dbPath)
	if err != nil {
		log.Fatal(err)
	}

	c := &crawl{
		store: store,
		client: &RiotClient{
			key:      loadKey(),
			http:     &http.Client{Timeout: 30 * time.Second},
			limiter:  NewRateLimiter(),
			region:   *region,
			platform: *platform,
		},
		queue: q.NewMemoryQueue("crawl",
			q.WithMaxRetries(3),
			q.WithBackoff(2*time.Second, 2*time.Minute),
			q.WithTaskTTL(10*time.Minute),
			q.WithLogger(slog.Default()),
		),
		target:    *target,
		perPlayer: *perPlayer,
		sinceDays: *sinceDays,
		cooldown:  time.Duration(*cooldownDays) * 24 * time.Hour,
		tiers:     splitUpper(*tiers),
		divisions: splitUpper(*divisions),
		pages:     *pages,
		done:      make(chan struct{}),
	}
	c.enqueued.Store(&sync.Map{})
	c.register()
	c.queue.Start(*workers)

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt, syscall.SIGTERM)

	if *daemon {
		c.runDaemon(sig, *seedInterval)
	} else {
		c.runOnce(sig)
	}
}

func (c *crawl) stop()         { c.stopOnce.Do(func() { close(c.done) }) }
func (c *crawl) stopped() bool { select { case <-c.done: return true; default: return false } }

// sinceUnix is recomputed per call: a daemon runs for weeks, so a cutoff
// captured at startup would go stale.
func (c *crawl) sinceUnix() int64 {
	return time.Now().AddDate(0, 0, -c.sinceDays).Unix()
}

func (c *crawl) seedAll() {
	c.enqueued.Store(&sync.Map{})
	for _, tier := range c.tiers {
		for _, div := range c.divisions {
			for p := 1; p <= c.pages; p++ {
				data, _ := json.Marshal(seedTask{Tier: tier, Division: div, Page: p})
				if _, err := c.queue.Enqueue("seed", data); err != nil {
					log.Fatal(err)
				}
			}
		}
	}
	log.Printf("seeded %d league pages", len(c.tiers)*len(c.divisions)*c.pages)
}

// checkFatal exits on an expired/invalid key: no task can succeed, and
// SQLite already holds everything fetched, so rerunning resumes cleanly.
func checkFatal(err error) {
	var fk fatalKeyError
	if errors.As(err, &fk) {
		log.Println(fk.msg)
		os.Exit(1)
	}
}

func (c *crawl) register() {
	c.queue.Register("seed", func(ctx context.Context, t q.Task) error {
		if c.stopped() {
			return nil
		}
		var s seedTask
		if err := json.Unmarshal(t.Data, &s); err != nil {
			return err
		}
		entries, err := c.client.LeagueEntries(s.Tier, s.Division, s.Page)
		if err != nil {
			checkFatal(err)
			return err
		}
		for _, e := range entries {
			data, _ := json.Marshal(playerTask{Puuid: e.Puuid, SummonerID: e.SummonerID})
			if _, err := c.queue.Enqueue("player", data); err != nil {
				return err
			}
		}
		log.Printf("seed %s %s page %d: %d players", s.Tier, s.Division, s.Page, len(entries))
		return nil
	})

	c.queue.Register("player", func(ctx context.Context, t q.Task) error {
		if c.stopped() {
			return nil
		}
		var p playerTask
		if err := json.Unmarshal(t.Data, &p); err != nil {
			return err
		}
		puuid := p.Puuid
		if puuid == "" {
			var err error
			puuid, err = c.client.PuuidBySummonerID(p.SummonerID)
			if errors.Is(err, errNotFound) {
				return nil
			}
			if err != nil {
				checkFatal(err)
				return err
			}
		}
		due, err := c.store.PlayerDue(puuid, c.cooldown)
		if err != nil || !due {
			return err
		}
		ids, err := c.client.MatchIDs(puuid, c.perPlayer, c.sinceUnix())
		if err != nil {
			checkFatal(err)
			return err
		}
		enqueued := c.enqueued.Load()
		for _, id := range ids {
			if _, dup := enqueued.LoadOrStore(id, true); dup {
				continue
			}
			if have, err := c.store.HaveMatch(id); err != nil || have {
				continue
			}
			if _, err := c.queue.Enqueue("match", []byte(id)); err != nil {
				return err
			}
		}
		return nil
	})

	c.queue.Register("match", func(ctx context.Context, t q.Task) error {
		if c.stopped() {
			return nil
		}
		id := string(t.Data)
		if have, err := c.store.HaveMatch(id); err != nil || have {
			return err
		}
		m, err := c.client.RawMatch(id)
		if errors.Is(err, errNotFound) {
			return c.store.Skip(id)
		}
		if err != nil {
			checkFatal(err)
			return err
		}
		tl, err := c.client.RawTimeline(id)
		if errors.Is(err, errNotFound) {
			return c.store.Skip(id)
		}
		if err != nil {
			checkFatal(err)
			return err
		}
		return c.store.PutMatch(id, m, tl)
	})
}

func (c *crawl) logProgress(fresh int, mode string) {
	st, _ := c.queue.Stats()
	log.Printf("%s %d/%d | queue: %d pending, %d scheduled, %d processing, %d dead-lettered",
		mode, fresh, c.target, st.Pending, st.Scheduled, st.Processing, st.Failed)
}

func (c *crawl) queueIdle() bool {
	st, _ := c.queue.Stats()
	return st.Pending+st.Scheduled+st.Processing == 0
}

// runOnce crawls until -target total matches are stored, then exits.
func (c *crawl) runOnce(sig chan os.Signal) {
	c.seedAll()
	n, _ := c.store.Count()
	log.Printf("one-shot crawl: %d matches already stored, target %d", n, c.target)

	ticker := time.NewTicker(30 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ticker.C:
			n, err := c.store.Count()
			if err != nil {
				log.Fatal(err)
			}
			c.logProgress(n, "stored")
			if n >= c.target {
				log.Println("target reached, stopping")
				c.shutdown()
				return
			}
			if c.queueIdle() {
				log.Println("queue drained before target; increase -pages/-tiers, or run with -daemon")
				c.shutdown()
				return
			}
		case <-sig:
			log.Println("interrupted, stopping (progress is saved; rerun to resume)")
			c.shutdown()
			return
		}
	}
}

// runDaemon keeps the freshness invariant forever: whenever fewer than
// -target matches were fetched inside the -since-days window and the queue
// is idle, it re-seeds (respecting -seed-interval) and lets player cooldowns
// decide who gets revisited.
func (c *crawl) runDaemon(sig chan os.Signal, seedInterval time.Duration) {
	fresh, _ := c.store.CountSince(c.sinceUnix())
	log.Printf("daemon: %d fresh matches in window, maintaining %d (cooldown %s, re-seed every %s)",
		fresh, c.target, c.cooldown, seedInterval)

	var nextSeed time.Time // zero: seed immediately if below target
	ticker := time.NewTicker(30 * time.Second)
	defer ticker.Stop()
	for {
		select {
		case <-ticker.C:
			fresh, err := c.store.CountSince(c.sinceUnix())
			if err != nil {
				log.Fatal(err)
			}
			idle := c.queueIdle()
			if !idle {
				c.logProgress(fresh, "fresh")
				continue
			}
			if fresh >= c.target {
				continue // invariant holds; stay quiet until it doesn't
			}
			if time.Now().Before(nextSeed) {
				log.Printf("fresh %d/%d, players cooling down; next re-seed %s",
					fresh, c.target, nextSeed.Format(time.RFC3339))
				continue
			}
			log.Printf("fresh %d/%d, re-seeding", fresh, c.target)
			c.seedAll()
			nextSeed = time.Now().Add(seedInterval)
		case <-sig:
			log.Println("interrupted, stopping (progress is saved; restart to resume)")
			c.shutdown()
			return
		}
	}
}

func (c *crawl) shutdown() {
	c.stop()
	c.queue.Stop()
	dead, _ := c.queue.DeadLetters()
	if len(dead) > 0 {
		log.Printf("%d tasks dead-lettered after retries (first: type=%s data=%.60s)",
			len(dead), dead[0].Type, dead[0].Data)
	}
}

func splitUpper(s string) []string {
	var out []string
	for _, part := range strings.Split(s, ",") {
		out = append(out, strings.ToUpper(strings.TrimSpace(part)))
	}
	return out
}

func loadKey() string {
	if k := os.Getenv("RIOT_API_KEY"); k != "" {
		return k
	}
	f, err := os.Open(".env")
	if err == nil {
		defer f.Close()
		sc := bufio.NewScanner(f)
		for sc.Scan() {
			line := strings.TrimSpace(sc.Text())
			if v, ok := strings.CutPrefix(line, "RIOT_API_KEY="); ok && v != "" {
				return strings.TrimSpace(v)
			}
		}
	}
	log.Fatal("RIOT_API_KEY not set: export it or run from the repo root where .env lives")
	return ""
}
