"""The SQLite files that hold what the pet remembers: one per person, per place and for the pet itself.

The file is the scope (AGENTS.md rule 5): what is about one person, one place or the pet never shares a
file with anything else, so a query can only reach what its door opens.
  people/<id>/memory.db    what the pet knows about one enrolled person (people.py keeps the folder)
  places/<place>/memory.db what it knows about one place, and the conversations said there (talk.py)
  pet/memory.db            what it knows about itself, and how long it has been around
Every file has the same tables (most stay empty in most files): facts and their full-text index,
tombstones of forgotten facts, stats, conversation lines and the conversation state.

A connection lives for one operation, so several processes (two cameras of one place, the MCP server, the
CLI) share a file safely: WAL, a busy timeout and BEGIN IMMEDIATE for every write. secure_delete overwrites
what is deleted, so a forgotten text does not survive in free pages.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

from . import paths
from .errors import ConfigError
from .files import exclusive_lock

STORE_FILE = "memory.db"
PLACES_DIR = "places"
PET_DIR = "pet"
STORE_VERSION = 1
BUSY_SECONDS = 10.0

SCHEMA = """
CREATE TABLE facts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    key TEXT NOT NULL,
    explicit INTEGER NOT NULL,
    source_id TEXT,
    source_role TEXT NOT NULL,
    place TEXT NOT NULL,
    camera TEXT NOT NULL,
    conversation TEXT,
    lines TEXT NOT NULL,
    said_at TEXT NOT NULL,
    status TEXT NOT NULL,
    superseded_by INTEGER,
    uses INTEGER NOT NULL DEFAULT 0,
    last_used_at TEXT
);
CREATE INDEX facts_key ON facts (key);
CREATE VIRTUAL TABLE facts_text USING fts5(text, tokenize = 'unicode61 remove_diacritics 2');
CREATE TABLE tombstones (hash TEXT PRIMARY KEY, at TEXT NOT NULL);
CREATE TABLE stats (name TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE lines (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    at TEXT NOT NULL,
    conversation TEXT NOT NULL,
    camera TEXT NOT NULL,
    role TEXT NOT NULL,
    text TEXT NOT NULL,
    speaker TEXT,
    learn INTEGER NOT NULL
);
CREATE TABLE talk_state (id INTEGER PRIMARY KEY CHECK (id = 1), data TEXT NOT NULL);
"""


def place_path(place: str) -> Path:
    return paths.home() / PLACES_DIR / place / STORE_FILE


def pet_path() -> Path:
    return paths.home() / PET_DIR / STORE_FILE


def exists(path: Path) -> bool:
    """Reading a store that was never written needs no file: there is nothing in it."""
    return path.is_file()


def _private_file(path: Path) -> None:
    """A new store is private to this user from the start; SQLite gives its WAL files the same mode."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        pass


@contextmanager
def connect(path: Path) -> Iterator[sqlite3.Connection]:
    """One connection for one operation; the tables are made the first time."""
    _private_file(path)
    db = sqlite3.connect(path, timeout=BUSY_SECONDS, isolation_level=None)
    try:
        db.row_factory = sqlite3.Row
        if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
            # Switching journal mode takes an exclusive SQLite lock and does not
            # reliably honor busy_timeout when two new connections attempt it.
            # Serialize only first initialization; ordinary WAL readers/writers
            # keep using SQLite's own transactions and existing busy timeout.
            with exclusive_lock(
                path.with_suffix(".init.lock"),
                BUSY_SECONDS,
                lambda: RuntimeError(f"Memory store initialization is busy: {path}"),
            ):
                if db.execute("PRAGMA journal_mode").fetchone()[0] != "wal":
                    mode = db.execute("PRAGMA journal_mode = WAL").fetchone()[0]
                    if mode != "wal":
                        raise RuntimeError(f"Memory store could not enable WAL: {path}")
        db.execute("PRAGMA secure_delete = ON")
        version = db.execute("PRAGMA user_version").fetchone()[0]
        if version != STORE_VERSION:
            with write(db):
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version == 0:
                    # One statement at a time: executescript would commit the transaction first.
                    for statement in SCHEMA.split(";"):
                        if statement.strip():
                            db.execute(statement)
                    db.execute(f"PRAGMA user_version = {STORE_VERSION}")
                elif version != STORE_VERSION:
                    raise ConfigError(f"{path} is a memory store of version {version}; this bridge reads version {STORE_VERSION}")
        yield db
    finally:
        db.close()


@contextmanager
def write(db: sqlite3.Connection) -> Iterator[None]:
    """One transaction that takes the write lock at once, so two writers never interleave."""
    db.execute("BEGIN IMMEDIATE")
    try:
        yield
    except BaseException:
        db.execute("ROLLBACK")
        raise
    db.execute("COMMIT")


def wipe_wal(db: sqlite3.Connection) -> bool:
    """After a deletion: move the WAL into the file (whose deleted cells secure_delete zeroed) and empty it.
    False when another connection reads the store right now: the old pages stay in the WAL until it is
    done (SQLite checkpoints again when the last connection closes)."""
    busy = db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]
    return busy == 0


def wipe_free_pages(db: sqlite3.Connection) -> bool:
    """After deleting facts: fold the full-text index into one segment (dropping the deleted entries), then
    wipe_wal: the deleted text is left neither in the index nor in the log."""
    db.execute("INSERT INTO facts_text(facts_text) VALUES ('optimize')")
    return wipe_wal(db)
