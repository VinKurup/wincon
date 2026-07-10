// Corpus crawler: gathers ranked solo-queue matches + timelines from a rank
// band into data/corpus.db, for training the win-probability model.
//
// Work is orchestrated by gotaskqueue (github.com/VinKurup/gotaskqueue):
//
//	seed   league page            -> player tasks
//	player puuid                  -> match tasks (deduped against the store)
//	match  match id               -> fetch match + timeline, store gzipped
//
// SQLite is the durable state, so killing and rerunning the crawler resumes
// where it left off; the memory queue handles in-flight work, retries with
// backoff, and dead-letters anything that keeps failing.
//
// Run from the repo root (reads .env and writes data/ there):
//
//	go run ./crawler -target 20000 -tiers EMERALD,DIAMOND
package main

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"log"
	"log/slog"
	"net/http"
	"os"
	"os/signal"
	"strings"
	"sync"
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

func main() {
	target := flag.Int("target", 20000, "stop after this many matches are stored")
	tiers := flag.String("tiers", "DIAMOND", "comma-separated tiers to seed (EMERALD,DIAMOND,...)")
	divisions := flag.String("divisions", "I,II,III,IV", "comma-separated divisions to seed")
	pages := flag.Int("pages", 3, "league pages per tier/division (~205 players each)")
	perPlayer := flag.Int("matches-per-player", 20, "recent matches to take from each player")
	sinceDays := flag.Int("since-days", 60, "ignore matches older than this (keeps the corpus on recent patches)")
	dbPath := flag.String("db", "data/corpus.db", "corpus database path")
	platform := flag.String("platform", "na1", "platform routing (league/summoner APIs)")
	region := flag.String("region", "americas", "regional routing (match API)")
	workers := flag.Int("workers", 2, "queue workers")
	flag.Parse()

	store, err := OpenStore(*dbPath)
	if err != nil {
		log.Fatal(err)
	}
	client := &RiotClient{
		key:      loadKey(),
		http:     &http.Client{Timeout: 30 * time.Second},
		limiter:  NewRateLimiter(),
		region:   *region,
		platform: *platform,
	}

	queue := q.NewMemoryQueue("crawl",
		q.WithMaxRetries(3),
		q.WithBackoff(2*time.Second, 2*time.Minute),
		q.WithTaskTTL(10*time.Minute),
		q.WithLogger(slog.Default()),
	)

	sinceUnix := time.Now().AddDate(0, 0, -*sinceDays).Unix()
	var enqueuedIDs sync.Map // match ids enqueued this run
	done := make(chan struct{})
	var closeOnce sync.Once
	stop := func() { closeOnce.Do(func() { close(done) }) }
	stopped := func() bool {
		select {
		case <-done:
			return true
		default:
			return false
		}
	}

	// A 403 means the dev key expired; no task can succeed, so bail out.
	// SQLite already holds everything fetched, so rerunning resumes cleanly.
	checkFatal := func(err error) {
		var fk fatalKeyError
		if errors.As(err, &fk) {
			log.Println(fk.msg)
			os.Exit(1)
		}
	}

	queue.Register("seed", func(ctx context.Context, t q.Task) error {
		if stopped() {
			return nil
		}
		var s seedTask
		if err := json.Unmarshal(t.Data, &s); err != nil {
			return err
		}
		entries, err := client.LeagueEntries(s.Tier, s.Division, s.Page)
		if err != nil {
			checkFatal(err)
			return err
		}
		for _, e := range entries {
			data, _ := json.Marshal(playerTask{Puuid: e.Puuid, SummonerID: e.SummonerID})
			if _, err := queue.Enqueue("player", data); err != nil {
				return err
			}
		}
		log.Printf("seed %s %s page %d: %d players", s.Tier, s.Division, s.Page, len(entries))
		return nil
	})

	queue.Register("player", func(ctx context.Context, t q.Task) error {
		if stopped() {
			return nil
		}
		var p playerTask
		if err := json.Unmarshal(t.Data, &p); err != nil {
			return err
		}
		puuid := p.Puuid
		if puuid == "" {
			var err error
			puuid, err = client.PuuidBySummonerID(p.SummonerID)
			if errors.Is(err, errNotFound) {
				return nil
			}
			if err != nil {
				checkFatal(err)
				return err
			}
		}
		isNew, err := store.MarkPlayer(puuid)
		if err != nil || !isNew {
			return err
		}
		ids, err := client.MatchIDs(puuid, *perPlayer, sinceUnix)
		if err != nil {
			checkFatal(err)
			return err
		}
		for _, id := range ids {
			if _, dup := enqueuedIDs.LoadOrStore(id, true); dup {
				continue
			}
			if have, err := store.HaveMatch(id); err != nil || have {
				continue
			}
			if _, err := queue.Enqueue("match", []byte(id)); err != nil {
				return err
			}
		}
		return nil
	})

	queue.Register("match", func(ctx context.Context, t q.Task) error {
		if stopped() {
			return nil
		}
		id := string(t.Data)
		if have, err := store.HaveMatch(id); err != nil || have {
			return err
		}
		m, err := client.RawMatch(id)
		if errors.Is(err, errNotFound) {
			return store.Skip(id)
		}
		if err != nil {
			checkFatal(err)
			return err
		}
		tl, err := client.RawTimeline(id)
		if errors.Is(err, errNotFound) {
			return store.Skip(id)
		}
		if err != nil {
			checkFatal(err)
			return err
		}
		return store.PutMatch(id, m, tl)
	})

	queue.Start(*workers)

	for _, tier := range strings.Split(*tiers, ",") {
		for _, div := range strings.Split(*divisions, ",") {
			for p := 1; p <= *pages; p++ {
				data, _ := json.Marshal(seedTask{
					Tier:     strings.ToUpper(strings.TrimSpace(tier)),
					Division: strings.TrimSpace(div),
					Page:     p,
				})
				if _, err := queue.Enqueue("seed", data); err != nil {
					log.Fatal(err)
				}
			}
		}
	}

	n, _ := store.Count()
	log.Printf("crawl started: %d matches already stored, target %d", n, *target)

	sig := make(chan os.Signal, 1)
	signal.Notify(sig, os.Interrupt)
	ticker := time.NewTicker(30 * time.Second)
	defer ticker.Stop()
	start := time.Now()

	for {
		select {
		case <-ticker.C:
			n, err := store.Count()
			if err != nil {
				log.Fatal(err)
			}
			st, _ := queue.Stats()
			log.Printf("stored %d/%d | queue: %d pending, %d scheduled, %d processing, %d dead-lettered | up %s",
				n, *target, st.Pending, st.Scheduled, st.Processing, st.Failed,
				time.Since(start).Round(time.Second))
			if n >= *target {
				log.Println("target reached, stopping")
				stop()
				queue.Stop()
				reportDeadLetters(queue)
				return
			}
			if st.Pending+st.Scheduled+st.Processing == 0 {
				log.Println("queue drained before target; increase -pages, -tiers, or -matches-per-player")
				queue.Stop()
				reportDeadLetters(queue)
				return
			}
		case <-sig:
			fmt.Println()
			log.Println("interrupted, stopping (progress is saved; rerun to resume)")
			stop()
			queue.Stop()
			return
		}
	}
}

func reportDeadLetters(queue q.Queue) {
	dead, _ := queue.DeadLetters()
	if len(dead) > 0 {
		log.Printf("%d tasks dead-lettered after retries (first: type=%s data=%.60s)",
			len(dead), dead[0].Type, dead[0].Data)
	}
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
