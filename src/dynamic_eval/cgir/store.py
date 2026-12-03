from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


class StateStore:

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA foreign_keys=ON")
        self.db.executescript("""
        CREATE TABLE IF NOT EXISTS streams (
          stream TEXT PRIMARY KEY, identity TEXT NOT NULL,
          state TEXT, symbols TEXT NOT NULL DEFAULT '[]',
          next_round INTEGER NOT NULL DEFAULT 0,
          received_epoch INTEGER NOT NULL DEFAULT -1,
          certified_epoch INTEGER NOT NULL DEFAULT -1);
        CREATE TABLE IF NOT EXISTS premises (
          stream TEXT NOT NULL, pid TEXT NOT NULL, round_index INTEGER NOT NULL,
          text TEXT NOT NULL, ast TEXT, status TEXT NOT NULL DEFAULT 'pending',
          PRIMARY KEY(stream,pid), FOREIGN KEY(stream) REFERENCES streams(stream));
        CREATE TABLE IF NOT EXISTS rounds (
          stream TEXT NOT NULL, round_index INTEGER NOT NULL, result TEXT NOT NULL,
          PRIMARY KEY(stream,round_index), FOREIGN KEY(stream) REFERENCES streams(stream));
        """)

    def ensure(self, stream: str, identity: dict[str, Any]) -> None:
        existing = self.db.execute("SELECT identity FROM streams WHERE stream=?", (stream,)).fetchone()
        value = _json(identity)
        if existing and existing[0] != value:
            raise ValueError("Checkpoint identity mismatch; use a new run directory")
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO streams(stream,identity) VALUES (?,?)", (stream, value))

    def load(self, stream: str) -> dict[str, Any]:
        row = self.db.execute(
            "SELECT state,symbols,next_round,received_epoch,certified_epoch FROM streams WHERE stream=?",
            (stream,),
        ).fetchone()
        if row is None:
            raise KeyError(stream)
        return {"engine": json.loads(row[0]) if row[0] else None, "symbols": json.loads(row[1]),
                "next_round": row[2], "received_epoch": row[3], "certified_epoch": row[4]}

    def receive(self, stream: str, round_index: int, premises: list[dict[str, str]]) -> None:
        with self.db:
            for p in premises:
                previous = self.db.execute(
                    "SELECT text,round_index FROM premises WHERE stream=? AND pid=?", (stream, p["pid"])
                ).fetchone()
                if previous and previous != (p["text"], round_index):
                    raise ValueError("A stable premise ID was reused with changed content")
                self.db.execute(
                    "INSERT OR IGNORE INTO premises(stream,pid,round_index,text) VALUES (?,?,?,?)",
                    (stream, p["pid"], round_index, p["text"]),
                )
            self.db.execute("UPDATE streams SET received_epoch=MAX(received_epoch,?) WHERE stream=?",
                            (round_index, stream))

    def pending(self, stream: str) -> list[dict[str, str]]:
        return [{"pid": row[0], "text": row[1]} for row in self.db.execute(
            "SELECT pid,text FROM premises WHERE stream=? AND status='pending' ORDER BY round_index,rowid",
            (stream,),
        )]

    def finish_round(self, stream: str, round_index: int, result: dict[str, Any],
                     *, engine: dict[str, Any] | None, symbols: list[dict[str, Any]],
                     accepted: list[dict[str, Any]], certified: bool) -> None:
        with self.db:
            for p in accepted:
                changed = self.db.execute(
                    "UPDATE premises SET ast=?,status='encoded' WHERE stream=? AND pid=? AND status='pending'",
                    (_json(p["ast"]), stream, p["pid"]),
                ).rowcount
                if changed != 1:
                    raise ValueError("Accepted premise is missing or already encoded")
            if certified and self.pending(stream):
                raise ValueError("Cannot certify a round while earlier input remains pending")
            self.db.execute(
                "UPDATE streams SET state=?,symbols=?,next_round=?,certified_epoch=CASE WHEN ? "
                "THEN ? ELSE certified_epoch END WHERE stream=?",
                (_json(engine) if engine is not None else None, _json(symbols), round_index + 1,
                 certified, round_index, stream),
            )
            self.db.execute("INSERT OR REPLACE INTO rounds(stream,round_index,result) VALUES (?,?,?)",
                            (stream, round_index, _json(result)))

    def rounds(self, stream: str) -> list[dict[str, Any]]:
        return [json.loads(row[0]) for row in self.db.execute(
            "SELECT result FROM rounds WHERE stream=? ORDER BY round_index", (stream,))]

    def update_round_metrics(self, stream: str, round_index: int, result: dict[str, Any]) -> None:
        with self.db:
            self.db.execute("UPDATE rounds SET result=? WHERE stream=? AND round_index=?",
                            (_json(result), stream, round_index))

    def close(self) -> None:
        self.db.close()
