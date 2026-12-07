"""SQLite storage for chat sessions and their messages.

Sessions are identified only by their id (no users). Messages are never deleted when the
conversation is compacted; they are flagged `compacted` so the UI can still show the full
transcript while the model only sees the summary plus the recent messages.
"""

import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

DB_PATH = Path(__file__).parent.parent / "sessions.db"
SCHEMA_VERSION = 1

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id              TEXT PRIMARY KEY,
    title           TEXT NOT NULL,
    title_generated INTEGER NOT NULL DEFAULT 0,
    summary         TEXT NOT NULL DEFAULT '',
    created_at      TEXT NOT NULL,
    updated_at      TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id   TEXT NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    role         TEXT NOT NULL,
    content      TEXT NOT NULL,
    sources_json TEXT,
    token_count  INTEGER NOT NULL DEFAULT 0,
    compacted    INTEGER NOT NULL DEFAULT 0,
    is_error     INTEGER NOT NULL DEFAULT 0,
    created_at   TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC);
"""


def _now():
    return datetime.now(timezone.utc).isoformat()


@contextmanager
def connect():
    """One short-lived connection per call; Gradio runs handlers in separate threads."""
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    try:
        with conn:  # commit on success, roll back on error
            yield conn
    finally:
        conn.close()


def init_db():
    with connect() as conn:
        conn.executescript(SCHEMA)
        conn.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")


def create_session(title="New chat"):
    session_id = uuid.uuid4().hex
    now = _now()
    with connect() as conn:
        conn.execute(
            "INSERT INTO sessions (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (session_id, title, now, now),
        )
    return session_id


def get_session(session_id):
    if not session_id:
        return None
    with connect() as conn:
        row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return dict(row) if row else None


def list_sessions(limit=200):
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, title, updated_at FROM sessions ORDER BY updated_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def delete_session(session_id):
    with connect() as conn:
        conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))


def set_title(session_id, title, generated=False):
    with connect() as conn:
        conn.execute(
            "UPDATE sessions SET title = ?, title_generated = ? WHERE id = ?",
            (title, int(generated), session_id),
        )


def add_message(session_id, role, content, sources=None, token_count=0, is_error=False):
    with connect() as conn:
        cur = conn.execute(
            "INSERT INTO messages (session_id, role, content, sources_json, token_count,"
            " is_error, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                session_id,
                role,
                content,
                json.dumps(sources) if sources else None,
                token_count,
                int(is_error),
                _now(),
            ),
        )
        conn.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (_now(), session_id))
    return cur.lastrowid


def get_messages(session_id):
    """Every message in the session, oldest first (compacted ones included)."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT * FROM messages WHERE session_id = ? ORDER BY id", (session_id,)
        ).fetchall()
    messages = []
    for row in rows:
        message = dict(row)
        message["sources"] = json.loads(row["sources_json"]) if row["sources_json"] else []
        messages.append(message)
    return messages


def apply_compaction(session_id, summary, message_ids):
    """Store the new rolling summary and flag the messages it now covers."""
    with connect() as conn:
        conn.execute("UPDATE sessions SET summary = ? WHERE id = ?", (summary, session_id))
        conn.executemany(
            "UPDATE messages SET compacted = 1 WHERE id = ?", [(i,) for i in message_ids]
        )
