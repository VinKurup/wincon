package main

import (
	"bytes"
	"compress/gzip"
	"database/sql"
	"time"

	_ "modernc.org/sqlite"
)

// Timelines are ~1-2 MB of JSON each, so both payloads are stored gzipped
// (roughly 10x smaller). Python side: gzip.decompress(blob).
const schema = `
CREATE TABLE IF NOT EXISTS players (
    puuid TEXT PRIMARY KEY,
    crawled_at INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,
    fetched_at INTEGER NOT NULL,
    match_gz BLOB NOT NULL,
    timeline_gz BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS skipped (
    match_id TEXT PRIMARY KEY
);
`

type Store struct{ db *sql.DB }

func OpenStore(path string) (*Store, error) {
	db, err := sql.Open("sqlite", path)
	if err != nil {
		return nil, err
	}
	db.SetMaxOpenConns(1)
	if _, err := db.Exec("PRAGMA busy_timeout=10000"); err != nil {
		return nil, err
	}
	if _, err := db.Exec(schema); err != nil {
		return nil, err
	}
	return &Store{db}, nil
}

// MarkPlayer records a puuid; reports whether it was new (i.e. not yet crawled).
func (s *Store) MarkPlayer(puuid string) (bool, error) {
	res, err := s.db.Exec(
		"INSERT OR IGNORE INTO players (puuid, crawled_at) VALUES (?, ?)",
		puuid, time.Now().Unix())
	if err != nil {
		return false, err
	}
	n, err := res.RowsAffected()
	return n > 0, err
}

func (s *Store) HaveMatch(id string) (bool, error) {
	var one int
	err := s.db.QueryRow(
		"SELECT 1 FROM matches WHERE match_id=? UNION SELECT 1 FROM skipped WHERE match_id=?",
		id, id).Scan(&one)
	if err == sql.ErrNoRows {
		return false, nil
	}
	return err == nil, err
}

func (s *Store) PutMatch(id string, match, timeline []byte) error {
	mgz, err := gz(match)
	if err != nil {
		return err
	}
	tgz, err := gz(timeline)
	if err != nil {
		return err
	}
	_, err = s.db.Exec(
		"INSERT OR IGNORE INTO matches (match_id, fetched_at, match_gz, timeline_gz) VALUES (?, ?, ?, ?)",
		id, time.Now().Unix(), mgz, tgz)
	return err
}

func (s *Store) Skip(id string) error {
	_, err := s.db.Exec("INSERT OR IGNORE INTO skipped (match_id) VALUES (?)", id)
	return err
}

func (s *Store) Count() (int, error) {
	var n int
	err := s.db.QueryRow("SELECT COUNT(*) FROM matches").Scan(&n)
	return n, err
}

func gz(b []byte) ([]byte, error) {
	var buf bytes.Buffer
	w := gzip.NewWriter(&buf)
	if _, err := w.Write(b); err != nil {
		return nil, err
	}
	if err := w.Close(); err != nil {
		return nil, err
	}
	return buf.Bytes(), nil
}
