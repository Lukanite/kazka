"""
SQLite memory store (memory design, phase 2).

One file, kazka_memory.db, holds what used to live in assistant_memories.json
and more:

- fact: standalone facts (the old memories), with validity dates, salience,
  stability for fading, and the archive fields
- episode: scenes from past sessions, encoded during sleep; they replace
  the old conversation summaries
- entity and alias: people, places, pets, projects and topics, and the
  words that name them ("mum", "my mother")
- edge: links between episodes, facts and entities (mentions, about,
  co_occurs)
- evidence: which episode and exchange a fact came from
- vector: embeddings, stored with the model that made them
- recall_log: what per-turn recall surfaced and whether it was used
- self_version: every version of Kazka's self-model (phase 3), with what
  changed and why; self_model.md beside the database is the live one
- sleep_queue: the sessions waiting to be consolidated, so a sleep that
  fails or is interrupted is picked up by the next one

The raw conversation logs stay the ground truth. utils/export_memory.py
writes the whole store back out as readable JSON, and the old memory file
is imported the first time the store is opened empty.

Only the standard library's sqlite3 is used. The store is opened in WAL
mode and shared between the engine thread, the turn worker and sleep, so
every call takes one lock, and a sleep's writes go through transaction()
so a failure leaves nothing half-written.
"""

import json
import math
import os
import re
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from typing import Any, Dict, Iterable, Iterator, List, Optional, Sequence, Set, Tuple

import numpy as np

from core.memory_manager import Memory

SCHEMA_VERSION = 2

SCHEMA = """
CREATE TABLE IF NOT EXISTS fact (
  id                 TEXT PRIMARY KEY,
  content            TEXT NOT NULL,
  kind               TEXT NOT NULL,        -- user_fact | preference | event | project | self_fact
  valid_from         TEXT,
  valid_to           TEXT,                 -- null = still true
  recorded_at        TEXT NOT NULL,        -- when it was observed (the old timestamp)
  confidence         REAL DEFAULT 0.8,
  salience           REAL DEFAULT 0.5,
  importance_score   REAL,
  personality_impact REAL DEFAULT 0,
  impact_kind        TEXT,
  recall_count       INTEGER DEFAULT 0,
  last_recalled      TEXT,
  stability          REAL,                 -- days; null = the default
  pinned             INTEGER DEFAULT 0,
  state              TEXT DEFAULT 'active',-- active | faded | archived
  archived_at        TEXT,
  archived_reason    TEXT,
  superseded_by      TEXT,
  source             TEXT                  -- "<log file>:<line>"
);

CREATE TABLE IF NOT EXISTS episode (
  id                 TEXT PRIMARY KEY,
  log_file           TEXT,
  first_line         INTEGER,
  last_line          INTEGER,
  started_at         TEXT,
  ended_at           TEXT,
  title              TEXT,
  summary            TEXT NOT NULL,
  valence            REAL DEFAULT 0,
  arousal            REAL DEFAULT 0,
  salience           REAL DEFAULT 0.5,
  personality_impact REAL DEFAULT 0,
  impact_kind        TEXT,
  impact_source      TEXT,                 -- observed (how she behaved) | asserted (the user said so)
  recall_count       INTEGER DEFAULT 0,
  last_recalled      TEXT,
  stability          REAL,
  level              INTEGER DEFAULT 0,    -- 0 scene, 1 day, 2 week, 3 month gist
  parent_id          TEXT,
  state              TEXT DEFAULT 'active' -- active | faded | archived
);

CREATE TABLE IF NOT EXISTS evidence (
  item_id TEXT, episode_id TEXT, exchange INTEGER,
  PRIMARY KEY (item_id, episode_id, exchange)
);

CREATE TABLE IF NOT EXISTS entity (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, type TEXT,
  salience REAL DEFAULT 0.5, first_seen TEXT, last_seen TEXT
);

CREATE TABLE IF NOT EXISTS alias (
  alias TEXT, entity_id TEXT, PRIMARY KEY (alias, entity_id)
);

CREATE TABLE IF NOT EXISTS edge (
  src TEXT, dst TEXT, rel TEXT,
  weight REAL DEFAULT 1.0, updated_at TEXT,
  PRIMARY KEY (src, dst, rel)
);
CREATE INDEX IF NOT EXISTS edge_dst ON edge (dst, rel);

CREATE TABLE IF NOT EXISTS vector (
  item_id TEXT, item_type TEXT, model TEXT, dim INTEGER,
  hash TEXT,                               -- of the text the vector was made from
  v BLOB,
  PRIMARY KEY (item_id, model)
);

CREATE TABLE IF NOT EXISTS recall_log (
  turn_at TEXT, item_id TEXT, score REAL,
  used INTEGER                             -- 1 used, 0 ignored, -1 contradicted, null unknown
);

CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS self_version (
  version    INTEGER PRIMARY KEY,
  created_at TEXT,
  body       TEXT,                         -- self_model.md as written for this version
  items      TEXT,                         -- JSON: each line with its section, status and evidence
  diff       TEXT,                         -- JSON: what changed from the live version, and what was turned down
  status     TEXT,                         -- live | past | proposed | rejected | rolled_back
  live_from  TEXT,
  live_to    TEXT
);

CREATE TABLE IF NOT EXISTS sleep_queue (
  log_file  TEXT PRIMARY KEY,              -- path of the session's conversation log
  queued_at TEXT,
  state     TEXT DEFAULT 'pending',        -- pending | done | failed
  attempts  INTEGER DEFAULT 0,
  last_error TEXT,
  done_at   TEXT
);
"""

# Columns added after schema 1, for databases written by an older Kazka
_ADDED_COLUMNS = (('episode', 'impact_source', 'TEXT'),)

# Self-model version states
LIVE, PAST, PROPOSED, REJECTED, ROLLED_BACK = 'live', 'past', 'proposed', 'rejected', 'rolled_back'

# A session that failed this many sleeps in a row is left alone
MAX_SLEEP_ATTEMPTS = 3

ENTITY_TYPES = ('person', 'place', 'project', 'pet', 'org', 'topic', 'thing')

# Edge kinds
MENTIONS = 'mentions'    # episode -> entity
ABOUT = 'about'          # fact -> entity
CO_OCCURS = 'co_occurs'  # entity <-> entity, in the same episode

# Words that never work as an alias on their own: matching them would tie
# every "he" or "it" to one entity.
ALIAS_STOPWORDS = {
    'i', 'me', 'my', 'mine', 'you', 'your', 'yours', 'he', 'him', 'his', 'she', 'her', 'hers',
    'it', 'its', 'we', 'us', 'our', 'they', 'them', 'their', 'the', 'a', 'an', 'this', 'that',
    'user', 'assistant', 'someone', 'something', 'thing', 'things', 'one', 'today', 'yesterday',
}

MAX_ALIAS_WORDS = 4


# ----------------------------------------------------------------------
# Records
# ----------------------------------------------------------------------

@dataclass
class Episode:
    """A scene from a past session."""
    id: str
    summary: str
    log_file: Optional[str] = None
    first_line: Optional[int] = None   # 0-based exchange index in the log
    last_line: Optional[int] = None
    started_at: Optional[str] = None
    ended_at: Optional[str] = None
    title: Optional[str] = None
    valence: float = 0.0
    arousal: float = 0.0
    salience: float = 0.5
    personality_impact: float = 0.0
    impact_kind: Optional[str] = None
    impact_source: Optional[str] = None   # observed | asserted
    recall_count: int = 0
    last_recalled: Optional[str] = None
    stability: Optional[float] = None
    level: int = 0
    parent_id: Optional[str] = None
    state: str = 'active'
    # Entities named by the encoder: {"name", "type", "aliases"}; not a column
    entities: List[Dict] = field(default_factory=list, compare=False, repr=False)

    def __post_init__(self):
        if not self.id:
            self.id = str(uuid.uuid4())

    @property
    def timestamp(self) -> str:
        return self.ended_at or self.started_at or ""

    @property
    def text(self) -> str:
        """What the episode reads as in recall, the memory bank and the index."""
        summary = " ".join(line.strip().lstrip("-•*").strip()
                           for line in self.summary.splitlines() if line.strip())
        return f"{self.title}: {summary}" if self.title else summary


@dataclass
class Entity:
    id: str
    name: str
    type: str = 'thing'
    salience: float = 0.5
    first_seen: Optional[str] = None
    last_seen: Optional[str] = None
    aliases: List[str] = field(default_factory=list)


# ----------------------------------------------------------------------
# Text helpers
# ----------------------------------------------------------------------

_WORD = re.compile(r"[\w]+(?:'[\w]+)?", re.UNICODE)


def normalise_alias(text: str) -> str:
    """Lower-case words joined by single spaces, with possessive 's dropped."""
    text = (text or "").lower().replace("’", "'")
    words = [w[:-2] if w.endswith("'s") else w for w in _WORD.findall(text)]
    return " ".join(w for w in words if w)


def usable_alias(alias: str) -> bool:
    return (len(alias) >= 2 and alias not in ALIAS_STOPWORDS
            and len(alias.split()) <= MAX_ALIAS_WORDS)


def text_ngrams(text: str, max_words: int = MAX_ALIAS_WORDS) -> Set[str]:
    """Every run of 1 to max_words words in the text, normalised like aliases."""
    words = normalise_alias(text).split()
    grams = set()
    for n in range(1, max_words + 1):
        for i in range(len(words) - n + 1):
            grams.add(" ".join(words[i:i + n]))
    return grams


def match_aliases(text: str, aliases: Dict[str, Set[str]]) -> Dict[str, str]:
    """
    Entities named in the text, found by alias lookup (no LLM).

    Returns:
        {entity_id: the alias that matched}; the longest alias wins
    """
    found: Dict[str, str] = {}
    for gram in sorted(text_ngrams(text), key=len, reverse=True):
        for entity_id in aliases.get(gram, ()):
            found.setdefault(entity_id, gram)
    return found


def strength(salience: float, last_seen: Optional[str], stability: float,
             now: datetime) -> float:
    """salience x exp(-days since last recall or recording / stability)."""
    try:
        when = datetime.fromisoformat(last_seen) if last_seen else None
    except (TypeError, ValueError):
        when = None
    if when is None:
        return salience
    if when.tzinfo is not None and now.tzinfo is None:
        now = now.astimezone(when.tzinfo)
    elif when.tzinfo is None and now.tzinfo is not None:
        when = when.replace(tzinfo=now.tzinfo)
    days = max(0.0, (now - when).total_seconds() / 86400)
    return salience * math.exp(-days / max(stability, 1e-6))


# ----------------------------------------------------------------------
# The store
# ----------------------------------------------------------------------

_FACT_COLUMNS = ('id', 'content', 'kind', 'valid_from', 'valid_to', 'recorded_at', 'salience',
                 'importance_score', 'recall_count', 'last_recalled', 'stability', 'pinned',
                 'state', 'archived_at', 'archived_reason', 'superseded_by', 'source')

_EPISODE_COLUMNS = tuple(f.name for f in fields(Episode) if f.name != 'entities')


def _fact_row(memory: Memory, archived: bool) -> Tuple:
    state = 'archived' if archived else (memory.state if memory.state in ('active', 'faded') else 'active')
    return (memory.id, memory.content, memory.category, memory.valid_from, memory.valid_to,
            memory.timestamp, memory.salience, memory.importance_score, memory.access_count,
            memory.last_recalled, memory.stability, int(bool(memory.pinned)), state,
            memory.archived_at, memory.archived_reason, memory.superseded_by, memory.source)


def _fact_from_row(row: sqlite3.Row) -> Memory:
    state = row['state']
    return Memory(
        id=row['id'], content=row['content'], category=row['kind'], timestamp=row['recorded_at'],
        importance_score=row['importance_score'], access_count=row['recall_count'] or 0,
        source=row['source'], last_recalled=row['last_recalled'], valid_from=row['valid_from'],
        valid_to=row['valid_to'], salience=row['salience'] if row['salience'] is not None else 0.5,
        stability=row['stability'], pinned=bool(row['pinned']),
        state='active' if state == 'archived' else state,
        archived_at=row['archived_at'], archived_reason=row['archived_reason'],
        superseded_by=row['superseded_by'])


class MemoryStore:
    """The SQLite memory store. See the module docstring."""

    def __init__(self, path: str):
        self.path = path
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        self._lock = threading.RLock()
        self._depth = 0
        self.conn = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        try:
            self.conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.DatabaseError:
            pass  # e.g. a file system without shared memory; the default journal still works
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"{path} was written by a newer Kazka (schema {version})")
        self.conn.executescript(SCHEMA)
        if version < SCHEMA_VERSION:
            for table, column, kind in _ADDED_COLUMNS:
                known = {r['name'] for r in self.conn.execute(f"PRAGMA table_info({table})")}
                if column not in known:
                    self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {kind}")
            self.conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")

    def close(self):
        with self._lock:
            self.conn.close()

    # ------------------------------------------------------------------
    # Transactions
    # ------------------------------------------------------------------

    @contextmanager
    def transaction(self) -> Iterator['MemoryStore']:
        """
        All writes inside commit together or not at all. Nested uses join
        the outermost transaction.
        """
        with self._lock:
            outer = self._depth == 0
            if outer:
                self.conn.execute("BEGIN IMMEDIATE")
            self._depth += 1
            try:
                yield self
            except BaseException:
                self._depth -= 1
                if outer:
                    self.conn.execute("ROLLBACK")
                raise
            else:
                self._depth -= 1
                if outer:
                    self.conn.execute("COMMIT")

    def _execute(self, sql: str, params: Sequence = ()) -> sqlite3.Cursor:
        with self._lock:
            return self.conn.execute(sql, params)

    def _query(self, sql: str, params: Sequence = ()) -> List[sqlite3.Row]:
        with self._lock:
            return self.conn.execute(sql, params).fetchall()

    # ------------------------------------------------------------------
    # Meta
    # ------------------------------------------------------------------

    def get_meta(self, key: str) -> Optional[str]:
        rows = self._query("SELECT value FROM meta WHERE key = ?", (key,))
        return rows[0]['value'] if rows else None

    def set_meta(self, key: str, value: str):
        self._execute("INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)", (key, value))

    def is_empty(self) -> bool:
        return not self._query("SELECT 1 FROM fact LIMIT 1") and \
            not self._query("SELECT 1 FROM episode LIMIT 1")

    def counts(self) -> Dict[str, int]:
        result = {}
        for table in ('fact', 'episode', 'entity', 'alias', 'edge', 'evidence', 'vector', 'recall_log',
                      'self_version', 'sleep_queue'):
            result[table] = self._query(f"SELECT COUNT(*) AS n FROM {table}")[0]['n']
        for state in ('active', 'faded', 'archived'):
            result[f'fact_{state}'] = self._query(
                "SELECT COUNT(*) AS n FROM fact WHERE state = ?", (state,))[0]['n']
        return result

    # ------------------------------------------------------------------
    # Facts
    # ------------------------------------------------------------------

    def load_facts(self) -> Tuple[List[Memory], List[Memory]]:
        """(live facts, active and faded; archived facts), each oldest first."""
        live, archived = [], []
        for row in self._query("SELECT * FROM fact ORDER BY recorded_at, rowid"):
            (archived if row['state'] == 'archived' else live).append(_fact_from_row(row))
        return live, archived

    def save_facts(self, live: Iterable[Memory], archived: Iterable[Memory]):
        """Insert or replace these facts. Facts are never deleted, only archived."""
        placeholders = ", ".join("?" * len(_FACT_COLUMNS))
        sql = f"INSERT OR REPLACE INTO fact ({', '.join(_FACT_COLUMNS)}) VALUES ({placeholders})"
        rows = [_fact_row(m, False) for m in live] + [_fact_row(m, True) for m in archived]
        with self.transaction():
            self.conn.executemany(sql, rows)

    # ------------------------------------------------------------------
    # Episodes
    # ------------------------------------------------------------------

    def load_episodes(self) -> List[Episode]:
        """Every episode, oldest first."""
        episodes = []
        for row in self._query("SELECT * FROM episode ORDER BY COALESCE(ended_at, started_at), rowid"):
            data = {name: row[name] for name in _EPISODE_COLUMNS}
            for name in ('valence', 'arousal', 'personality_impact'):
                data[name] = data[name] or 0.0
            data['salience'] = data['salience'] if data['salience'] is not None else 0.5
            data['recall_count'] = data['recall_count'] or 0
            data['level'] = data['level'] or 0
            episodes.append(Episode(**data))
        return episodes

    def save_episodes(self, episodes: Iterable[Episode]):
        placeholders = ", ".join("?" * len(_EPISODE_COLUMNS))
        sql = f"INSERT OR REPLACE INTO episode ({', '.join(_EPISODE_COLUMNS)}) VALUES ({placeholders})"
        rows = [tuple(getattr(e, name) for name in _EPISODE_COLUMNS) for e in episodes]
        with self.transaction():
            self.conn.executemany(sql, rows)

    # ------------------------------------------------------------------
    # Evidence
    # ------------------------------------------------------------------

    def add_evidence(self, item_id: str, episode_id: str, exchange: Optional[int]):
        self._execute("INSERT OR IGNORE INTO evidence (item_id, episode_id, exchange) VALUES (?, ?, ?)",
                      (item_id, episode_id, -1 if exchange is None else exchange))

    def evidence_for(self, item_id: str) -> List[Tuple[str, Optional[int]]]:
        return [(r['episode_id'], None if r['exchange'] < 0 else r['exchange'])
                for r in self._query("SELECT episode_id, exchange FROM evidence WHERE item_id = ? "
                                     "ORDER BY episode_id, exchange", (item_id,))]

    # ------------------------------------------------------------------
    # Entities and aliases
    # ------------------------------------------------------------------

    def entities(self) -> Dict[str, Entity]:
        result = {r['id']: Entity(id=r['id'], name=r['name'], type=r['type'] or 'thing',
                                  salience=r['salience'] if r['salience'] is not None else 0.5,
                                  first_seen=r['first_seen'], last_seen=r['last_seen'])
                  for r in self._query("SELECT * FROM entity")}
        for r in self._query("SELECT alias, entity_id FROM alias ORDER BY alias"):
            if r['entity_id'] in result:
                result[r['entity_id']].aliases.append(r['alias'])
        return result

    def alias_map(self) -> Dict[str, Set[str]]:
        """{normalised alias: entity ids}"""
        aliases: Dict[str, Set[str]] = {}
        for r in self._query("SELECT alias, entity_id FROM alias"):
            aliases.setdefault(r['alias'], set()).add(r['entity_id'])
        return aliases

    def find_entities(self, names: Iterable[str], entity_type: Optional[str] = None) -> List[str]:
        """Entity ids any of these names is an alias of, of this type first."""
        keys = [k for k in (normalise_alias(n) for n in names) if usable_alias(k)]
        if not keys:
            return []
        rows = self._query(
            f"SELECT DISTINCT a.entity_id, e.type FROM alias a JOIN entity e ON e.id = a.entity_id "
            f"WHERE a.alias IN ({', '.join('?' * len(keys))})", keys)
        same = [r['entity_id'] for r in rows if entity_type and r['type'] == entity_type]
        return same or [r['entity_id'] for r in rows]

    def upsert_entity(self, name: str, entity_type: Optional[str] = None,
                      aliases: Iterable[str] = (), seen_at: Optional[str] = None) -> Optional[str]:
        """
        The entity this name and these aliases refer to, created if new.

        An existing entity is found by any of the names among its aliases,
        preferring one of the same type; its new aliases are added, it's
        marked seen, and its salience rises a little.

        Returns:
            The entity id, or None if no usable name was given
        """
        name = (name or "").strip()
        entity_type = entity_type if entity_type in ENTITY_TYPES else 'thing'
        keys = [k for k in dict.fromkeys(normalise_alias(n) for n in [name, *aliases]) if usable_alias(k)]
        if not name or not keys:
            return None
        seen_at = seen_at or datetime.now().isoformat()
        with self.transaction():
            matches = self.find_entities(keys, entity_type)
            if matches:
                entity_id = matches[0]
                self.conn.execute(
                    "UPDATE entity SET last_seen = MAX(COALESCE(last_seen, ''), ?), "
                    "salience = MIN(1.0, COALESCE(salience, 0.5) + 0.05) WHERE id = ?",
                    (seen_at, entity_id))
            else:
                entity_id = str(uuid.uuid4())
                self.conn.execute(
                    "INSERT INTO entity (id, name, type, salience, first_seen, last_seen) "
                    "VALUES (?, ?, ?, 0.5, ?, ?)", (entity_id, name, entity_type, seen_at, seen_at))
            self.conn.executemany("INSERT OR IGNORE INTO alias (alias, entity_id) VALUES (?, ?)",
                                  [(k, entity_id) for k in keys])
        return entity_id

    # ------------------------------------------------------------------
    # Edges
    # ------------------------------------------------------------------

    def add_edge(self, src: str, dst: str, rel: str, weight: float = 1.0,
                 increment: bool = False, at: Optional[str] = None):
        at = at or datetime.now().isoformat()
        if increment:
            self._execute(
                "INSERT INTO edge (src, dst, rel, weight, updated_at) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT (src, dst, rel) DO UPDATE SET weight = weight + excluded.weight, "
                "updated_at = excluded.updated_at", (src, dst, rel, weight, at))
        else:
            self._execute("INSERT OR REPLACE INTO edge (src, dst, rel, weight, updated_at) "
                          "VALUES (?, ?, ?, ?, ?)", (src, dst, rel, weight, at))

    def delete_edges(self, rel: str, srcs: Optional[Iterable[str]] = None):
        if srcs is None:
            self._execute("DELETE FROM edge WHERE rel = ?", (rel,))
            return
        srcs = list(srcs)
        for start in range(0, len(srcs), 500):
            chunk = srcs[start:start + 500]
            self._execute(f"DELETE FROM edge WHERE rel = ? AND src IN ({', '.join('?' * len(chunk))})",
                          (rel, *chunk))

    def edges(self, rel: Optional[str] = None) -> List[Tuple[str, str, str, float]]:
        if rel is None:
            rows = self._query("SELECT src, dst, rel, weight FROM edge")
        else:
            rows = self._query("SELECT src, dst, rel, weight FROM edge WHERE rel = ?", (rel,))
        return [(r['src'], r['dst'], r['rel'], r['weight']) for r in rows]

    # ------------------------------------------------------------------
    # Vectors
    # ------------------------------------------------------------------

    def load_vectors(self, model: str) -> Dict[str, Tuple[str, np.ndarray]]:
        """{item id: (content hash, vector)} for one embedding model."""
        result = {}
        for r in self._query("SELECT item_id, hash, dim, v FROM vector WHERE model = ?", (model,)):
            result[r['item_id']] = (r['hash'], np.frombuffer(r['v'], dtype=np.float32, count=r['dim']).copy())
        return result

    def save_vectors(self, model: str, rows: Iterable[Tuple[str, str, str, np.ndarray]],
                     keep: Optional[Iterable[str]] = None):
        """
        Store (item id, item type, content hash, vector) rows for a model.
        With keep, vectors of this model for any other item are removed.
        """
        rows = [(item_id, item_type, model, int(v.shape[0]), digest, np.asarray(v, dtype=np.float32).tobytes())
                for item_id, item_type, digest, v in rows]
        with self.transaction():
            self.conn.executemany(
                "INSERT OR REPLACE INTO vector (item_id, item_type, model, dim, hash, v) "
                "VALUES (?, ?, ?, ?, ?, ?)", rows)
            if keep is not None:
                keep = set(keep)
                stale = [r['item_id'] for r in self.conn.execute(
                    "SELECT item_id FROM vector WHERE model = ?", (model,)) if r['item_id'] not in keep]
                self.conn.executemany("DELETE FROM vector WHERE item_id = ? AND model = ?",
                                      [(i, model) for i in stale])

    # ------------------------------------------------------------------
    # Recall log
    # ------------------------------------------------------------------

    def log_recall(self, rows: Iterable[Tuple[Optional[str], str, Optional[float], Optional[int]]]):
        """(turn time, item id, score, used) rows; used is 1, 0, -1 or None."""
        with self.transaction():
            self.conn.executemany("INSERT INTO recall_log (turn_at, item_id, score, used) VALUES (?, ?, ?, ?)",
                                  list(rows))

    # ------------------------------------------------------------------
    # Self-model versions
    # ------------------------------------------------------------------

    def add_self_version(self, body: str, items: List[Dict], diff: Dict, status: str,
                         created_at: Optional[str] = None) -> int:
        """Store a self-model version (not yet live, whatever its status says; see make_live)."""
        created_at = created_at or datetime.now().isoformat()
        cursor = self._execute(
            "INSERT INTO self_version (created_at, body, items, diff, status) VALUES (?, ?, ?, ?, ?)",
            (created_at, body, json.dumps(items, ensure_ascii=False), json.dumps(diff, ensure_ascii=False),
             PROPOSED if status == LIVE else status))
        return cursor.lastrowid

    def self_versions(self) -> List[Dict[str, Any]]:
        """Every self-model version, oldest first, as dicts (items and diff still JSON text)."""
        return [dict(r) for r in self._query("SELECT * FROM self_version ORDER BY version")]

    def self_version(self, version: Optional[int] = None) -> Optional[Dict[str, Any]]:
        """One version as a dict, or the live one when version is None."""
        if version is None:
            rows = self._query("SELECT * FROM self_version WHERE status = ? ORDER BY version DESC LIMIT 1",
                               (LIVE,))
        else:
            rows = self._query("SELECT * FROM self_version WHERE version = ?", (version,))
        return dict(rows[0]) if rows else None

    def live_self_version_at(self, when: str) -> Optional[Dict[str, Any]]:
        """The version that was live at this time, if any was."""
        rows = self._query(
            "SELECT * FROM self_version WHERE live_from IS NOT NULL AND live_from <= ? "
            "AND (live_to IS NULL OR live_to > ?) ORDER BY version DESC LIMIT 1", (when, when))
        return dict(rows[0]) if rows else None

    def make_live(self, version: int, at: Optional[str] = None, previous_status: str = PAST):
        """Make one version live; the one live before it gets previous_status."""
        at = at or datetime.now().isoformat()
        with self.transaction():
            self.conn.execute("UPDATE self_version SET status = ?, live_to = ? WHERE status = ? AND version != ?",
                              (previous_status, at, LIVE, version))
            self.conn.execute("UPDATE self_version SET status = ?, live_from = ?, live_to = NULL "
                              "WHERE version = ?", (LIVE, at, version))

    def set_self_version_status(self, version: int, status: str):
        """Mark a version that isn't live (proposed, rejected); use make_live to make one live."""
        if status == LIVE:
            raise ValueError("use make_live")
        self._execute("UPDATE self_version SET status = ? WHERE version = ? AND status != ?",
                      (status, version, LIVE))

    # ------------------------------------------------------------------
    # Sleep queue
    # ------------------------------------------------------------------

    def queue_session(self, log_file: str, at: Optional[str] = None):
        """Note a saved session as waiting to be consolidated (once)."""
        self._execute("INSERT OR IGNORE INTO sleep_queue (log_file, queued_at, state) VALUES (?, ?, 'pending')",
                      (log_file, at or datetime.now().isoformat()))

    def pending_sessions(self) -> List[Dict[str, Any]]:
        """Sessions still waiting, oldest first."""
        return [dict(r) for r in self._query(
            "SELECT * FROM sleep_queue WHERE state = 'pending' ORDER BY queued_at, log_file")]

    def finish_session(self, log_file: str, ok: bool, error: Optional[str] = None,
                       at: Optional[str] = None, give_up: bool = False) -> str:
        """
        Record how consolidating a session went. A failure leaves it pending
        for the next sleep until it has failed MAX_SLEEP_ATTEMPTS times (or
        at once with give_up, when it can never work, such as a missing log).

        Returns:
            The session's state now: done, pending or failed
        """
        at = at or datetime.now().isoformat()
        with self.transaction():
            self.conn.execute("INSERT OR IGNORE INTO sleep_queue (log_file, queued_at, state) "
                              "VALUES (?, ?, 'pending')", (log_file, at))
            if ok:
                self.conn.execute("UPDATE sleep_queue SET state = 'done', done_at = ?, attempts = attempts + 1, "
                                  "last_error = NULL WHERE log_file = ?", (at, log_file))
                return 'done'
            self.conn.execute("UPDATE sleep_queue SET attempts = attempts + 1, last_error = ?, "
                              "state = CASE WHEN attempts + 1 >= ? THEN 'failed' ELSE 'pending' END "
                              "WHERE log_file = ?", (error, 1 if give_up else MAX_SLEEP_ATTEMPTS, log_file))
            return self.conn.execute("SELECT state FROM sleep_queue WHERE log_file = ?",
                                     (log_file,)).fetchone()['state']

    # ------------------------------------------------------------------
    # Clearing
    # ------------------------------------------------------------------

    def clear(self):
        """Remove every memory, episode, entity and link (vectors, self-model and sleep queue too)."""
        with self.transaction():
            for table in ('fact', 'episode', 'evidence', 'entity', 'alias', 'edge', 'vector', 'recall_log',
                          'self_version', 'sleep_queue'):
                self.conn.execute(f"DELETE FROM {table}")

    # ------------------------------------------------------------------
    # Import and export
    # ------------------------------------------------------------------

    def import_json(self, path: str) -> Dict[str, int]:
        """
        Import an assistant_memories.json file.

        - Active facts become live facts. access_count carries over as the
          recall count, and importance_score, if set, as their salience.
        - Facts archived only for being over a category limit were still
          true, so they come back as live facts; fading now decides what
          stays in front of Kazka, not a cap.
        - Updated, merged and retired facts stay archived, with their
          reasons and what replaced them.
        - Conversation summaries become episodes of their session's log.

        Items already in the store (same id) are skipped, so importing the
        same file twice adds nothing.

        Returns:
            Counts: facts, restored (over-the-limit facts brought back),
            archived, episodes, skipped
        """
        with open(path, encoding='utf-8') as f:
            data = json.load(f)
        known_facts = {r['id'] for r in self._query("SELECT id FROM fact")}
        known_episodes = {r['id'] for r in self._query("SELECT id FROM episode")}
        counts = {'facts': 0, 'restored': 0, 'archived': 0, 'episodes': 0, 'skipped': 0}
        live: List[Memory] = []
        archived: List[Memory] = []
        episodes: List[Episode] = []

        def over_limit(m: Memory) -> bool:
            return (m.archived_reason or "").startswith("over the ") and not m.superseded_by

        for group, items in (('memories', data.get('memories', [])), ('archived', data.get('archived', []))):
            for item in items:
                if not isinstance(item, dict) or not item.get('content'):
                    continue
                memory = Memory.from_dict(item)
                if memory.id in known_facts or memory.id in known_episodes:
                    counts['skipped'] += 1
                    continue
                if memory.category == 'conversation':
                    if group == 'archived' and not over_limit(memory):
                        counts['skipped'] += 1
                        continue
                    episodes.append(Episode(
                        id=memory.id, summary=memory.content, log_file=memory.source,
                        started_at=memory.timestamp, ended_at=memory.timestamp,
                        recall_count=memory.access_count, last_recalled=memory.last_recalled))
                    counts['episodes'] += 1
                    continue
                if memory.importance_score is not None and memory.salience == 0.5:
                    memory.salience = max(0.0, min(1.0, float(memory.importance_score)))
                if memory.valid_from is None and memory.source and ':' in memory.source:
                    memory.valid_from = memory.timestamp
                if group == 'memories':
                    live.append(memory)
                    counts['facts'] += 1
                elif over_limit(memory):
                    memory.archived_at = memory.archived_reason = None
                    live.append(memory)
                    counts['restored'] += 1
                else:
                    archived.append(memory)
                    counts['archived'] += 1

        with self.transaction():
            self.save_facts(live, archived)
            self.save_episodes(episodes)
            self.set_meta('imported_from', os.path.abspath(path))
            self.set_meta('imported_at', datetime.now().isoformat())
        return counts

    def export(self) -> Dict[str, Any]:
        """Everything but the vectors, as plain JSON-ready data."""
        live, archived = self.load_facts()

        def fact_dict(m: Memory) -> Dict[str, Any]:
            d = asdict(m)
            d['kind'] = d.pop('category')
            d['recorded_at'] = d.pop('timestamp')
            d['recall_count'] = d.pop('access_count')
            d['evidence'] = [{'episode': e, 'exchange': x} for e, x in self.evidence_for(m.id)]
            return d

        entities = self.entities()
        edges = self.edges()
        return {
            'exported_at': datetime.now().isoformat(),
            'schema_version': SCHEMA_VERSION,
            'facts': [fact_dict(m) for m in live],
            'archived_facts': [fact_dict(m) for m in archived],
            'episodes': [{k: v for k, v in asdict(e).items() if k != 'entities'}
                         for e in self.load_episodes()],
            'entities': [asdict(e) for e in sorted(entities.values(), key=lambda e: e.name.lower())],
            'edges': [{'src': s, 'dst': d, 'rel': r, 'weight': w} for s, d, r, w in edges],
            'recall_log': [dict(r) for r in self._query(
                "SELECT turn_at, item_id, score, used FROM recall_log ORDER BY turn_at")],
            'meta': {r['key']: r['value'] for r in self._query("SELECT key, value FROM meta")},
            'self_versions': [{**{k: v for k, v in row.items() if k not in ('items', 'diff')},
                               'items': json.loads(row['items'] or '[]'),
                               'diff': json.loads(row['diff'] or '{}')}
                              for row in self.self_versions()],
            'sleep_queue': [dict(r) for r in self._query("SELECT * FROM sleep_queue ORDER BY queued_at")],
        }

    def write_export(self, path: str) -> str:
        """Write export() to a JSON file (atomically) and return its path."""
        directory = os.path.dirname(os.path.abspath(path))
        os.makedirs(directory, exist_ok=True)
        temp_path = f"{path}.tmp"
        with open(temp_path, 'w', encoding='utf-8') as f:
            json.dump(self.export(), f, indent=2, ensure_ascii=False)
        os.replace(temp_path, path)
        return path
