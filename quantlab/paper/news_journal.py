"""Content-version journal for prospectively observed public announcements."""
import hashlib
import sqlite3
from datetime import datetime, timezone

SCHEMA='''
CREATE TABLE IF NOT EXISTS versions (
 symbol TEXT NOT NULL, source_id TEXT NOT NULL, sha256 TEXT NOT NULL,
 first_seen_utc TEXT NOT NULL, source_date TEXT NOT NULL,
 title TEXT NOT NULL, url TEXT NOT NULL, body BLOB NOT NULL,
 PRIMARY KEY(symbol, source_id, sha256));
CREATE TABLE IF NOT EXISTS observations (
 sequence INTEGER PRIMARY KEY, symbol TEXT NOT NULL, source_id TEXT NOT NULL,
 sha256 TEXT NOT NULL, observed_utc TEXT NOT NULL);
'''

def observe(database, record, body, observed_at):
    assert observed_at.tzinfo is not None
    timestamp=observed_at.astimezone(timezone.utc).isoformat()
    digest=hashlib.sha256(body).hexdigest()
    with sqlite3.connect(database) as connection:
        connection.executescript(SCHEMA)
        connection.execute('INSERT OR IGNORE INTO versions VALUES (?,?,?,?,?,?,?,?)',
            (record['symbol'],record['source_id'],digest,timestamp,record['source_date'],record['title'],record['url'],body))
        connection.execute('INSERT INTO observations(symbol,source_id,sha256,observed_utc) VALUES (?,?,?,?)',
            (record['symbol'],record['source_id'],digest,timestamp))
    return digest

def visible_versions(database, decision_at):
    assert decision_at.tzinfo is not None
    timestamp=decision_at.astimezone(timezone.utc).isoformat()
    with sqlite3.connect(database) as connection:
        connection.row_factory=sqlite3.Row
        rows=connection.execute('''SELECT symbol,source_id,sha256,first_seen_utc,source_date,title,url
            FROM versions WHERE first_seen_utc <= ? ORDER BY first_seen_utc, symbol, source_id''',(timestamp,)).fetchall()
    return [dict(row) for row in rows]
