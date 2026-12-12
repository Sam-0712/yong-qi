"""Cross-session belief persistence (SQLite).

Follows the old version's common SQLite approach: store each opponent's BeliefTracker state
as one JSON row, so after switching programs or machines it still "remembers" the opponent
(one of the long-term solutions for cold start).
"""

from __future__ import annotations

import json
import os
import sqlite3

from ..learning.belief import BeliefTracker

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DB_PATH = os.path.join(_ROOT, "data", "belief.db")


def _conn():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    c = sqlite3.connect(DB_PATH)
    c.row_factory = sqlite3.Row
    return c


def _init():
    c = _conn()
    c.execute("""
        CREATE TABLE IF NOT EXISTS beliefs (
            opp     TEXT PRIMARY KEY,
            data    TEXT NOT NULL,
            updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )""")
    c.commit()
    c.close()


def save_belief(opp: str, tracker: BeliefTracker) -> None:
    _init()
    c = _conn()
    c.execute("""
        INSERT INTO beliefs(opp, data) VALUES (?,?)
        ON CONFLICT(opp) DO UPDATE SET data=excluded.data, updated=CURRENT_TIMESTAMP
    """, (opp, json.dumps(tracker.to_dict(), ensure_ascii=False)))
    c.commit()
    c.close()


def load_belief(opp: str):
    if not os.path.exists(DB_PATH):
        return None
    _init()
    c = _conn()
    row = c.execute("SELECT data FROM beliefs WHERE opp=?", (opp,)).fetchone()
    c.close()
    return BeliefTracker.from_dict(json.loads(row["data"])) if row else None


def list_opponents():
    if not os.path.exists(DB_PATH):
        return []
    _init()
    c = _conn()
    rows = c.execute("SELECT opp, updated FROM beliefs ORDER BY updated DESC").fetchall()
    c.close()
    return [(r["opp"], r["updated"]) for r in rows]
