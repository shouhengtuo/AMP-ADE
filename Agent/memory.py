


import json
import os
import sqlite3
import time
from typing import Dict, List, Optional

_MEMORY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
DB_PATH = os.path.join(_MEMORY_DIR, "memory.db")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    created_at REAL,
    user_intent_text TEXT,
    structured_intent_json TEXT
);
CREATE TABLE IF NOT EXISTS generation_data (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    stage TEXT,
    sequence TEXT,
    scores_json TEXT,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS filter_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    sequence TEXT,
    filter_type TEXT,
    passed INTEGER,
    reason TEXT,
    created_at REAL
);
"""


def _connect() -> sqlite3.Connection:
    
    os.makedirs(_MEMORY_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.executescript(_SCHEMA)
    return conn


def create_session(session_id: str) -> None:
    
    conn = _connect()
    try:
        conn.execute(
            "INSERT OR REPLACE INTO sessions (session_id, created_at) VALUES (?, ?)",
            (session_id, time.time()),
        )
        conn.execute("DELETE FROM generation_data WHERE session_id = ?", (session_id,))
        conn.execute("DELETE FROM filter_records WHERE session_id = ?", (session_id,))
        conn.commit()
    finally:
        conn.close()


def save_user_intent(session_id: str, text: str) -> None:
    
    conn = _connect()
    try:
        conn.execute(
            "UPDATE sessions SET user_intent_text = ? WHERE session_id = ?",
            (text, session_id),
        )
        conn.commit()
    finally:
        conn.close()


def save_structured_intent(session_id: str, structured: Dict) -> None:
    
    conn = _connect()
    try:
        conn.execute(
            "UPDATE sessions SET structured_intent_json = ? WHERE session_id = ?",
            (json.dumps(structured, ensure_ascii=False), session_id),
        )
        conn.commit()
    finally:
        conn.close()


def load_session(session_id: str) -> Dict:
    
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT user_intent_text, structured_intent_json FROM sessions "
            "WHERE session_id = ?",
            (session_id,),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return {}
    structured = {}
    if row[1]:
        try:
            structured = json.loads(row[1])
        except json.JSONDecodeError:
            structured = {}
    return {"user_intent": row[0] or "", "structured_intent": structured}


def save_generation_data(session_id: str, stage: str,
                         sequences: List[str], scores: Optional[Dict] = None) -> None:
    
    scores = scores or {}
    conn = _connect()
    try:
        for seq in sequences:
            conn.execute(
                "INSERT INTO generation_data "
                "(session_id, stage, sequence, scores_json, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (session_id, stage, seq,
                 json.dumps(scores.get(seq, {}), ensure_ascii=False), time.time()),
            )
        conn.commit()
    finally:
        conn.close()


def load_generation_data(session_id: str, stage: Optional[str] = None) -> List[Dict]:
    
    conn = _connect()
    try:
        if stage:
            rows = conn.execute(
                "SELECT sequence, scores_json FROM generation_data "
                "WHERE session_id = ? AND stage = ?",
                (session_id, stage),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT sequence, scores_json FROM generation_data "
                "WHERE session_id = ?",
                (session_id,),
            ).fetchall()
    finally:
        conn.close()
    records = []
    for seq, scores_json in rows:
        try:
            scores = json.loads(scores_json) if scores_json else {}
        except json.JSONDecodeError:
            scores = {}
        records.append({"sequence": seq, "scores": scores})
    return records


def list_sessions(limit: int = 50) -> List[Dict]:
    
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT session_id, created_at, user_intent_text FROM sessions "
            "ORDER BY created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
    finally:
        conn.close()
    sessions = []
    for sid, created_at, intent in rows:
        sessions.append({
            "session_id": sid,
            "created_at": created_at,
            "user_intent": (intent or "")[:60],
        })
    return sessions


def load_filter_reasons(session_id: str, filter_type: str,
                        limit: int = 20) -> List[Dict]:
    
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT sequence, reason FROM filter_records "
            "WHERE session_id = ? AND filter_type = ? AND passed = 0 "
            "ORDER BY id DESC LIMIT ?",
            (session_id, filter_type, limit),
        ).fetchall()
    finally:
        conn.close()
    return [{"sequence": seq, "reason": reason} for seq, reason in rows]
