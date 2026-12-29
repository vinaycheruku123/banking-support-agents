"""SQLite storage: support tickets, interaction logs and classifier corrections."""
import json
import os
import random
import re
import sqlite3
from contextlib import closing
from datetime import datetime

STATUSES = ["Unresolved", "In Progress", "Resolved"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_number TEXT PRIMARY KEY CHECK (length(ticket_number) = 6),
    customer_name TEXT NOT NULL,
    issue         TEXT NOT NULL,
    status        TEXT NOT NULL DEFAULT 'Unresolved',
    created_at    TEXT NOT NULL,
    updated_at    TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS interaction_logs (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    customer_name TEXT,
    message       TEXT,
    category      TEXT,
    agent_path    TEXT,
    ticket_number TEXT,
    ticket_action TEXT,
    response      TEXT,
    success       INTEGER,
    used_fallback INTEGER,
    latency_ms    INTEGER,
    model         TEXT,
    trace         TEXT,
    rating        TEXT
);
CREATE TABLE IF NOT EXISTS corrections (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    message    TEXT NOT NULL,
    category   TEXT NOT NULL
);
"""

SAMPLE_TICKETS = [
    ("650932", "Priya Nair", "Net banking password reset not working", "Resolved"),
    ("784520", "Daniel Kim", "Debit card replacement delayed", "In Progress"),
    ("412087", "Maria Lopez", "Duplicate charge on credit card", "Unresolved"),
]


def now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def redact(text: str) -> str:
    """Mask card and account numbers (8+ digits) before anything is stored."""
    return re.sub(r"\b\d(?:[ -]?\d){7,}\b", "[REDACTED NUMBER]", text)


class SupportDB:
    def __init__(self, path: str | None = None):
        self.path = path or os.getenv("SUPPORT_DB", "banking_support.db")
        with closing(self._connect()) as con, con:
            con.executescript(SCHEMA)
            for number, name, issue, status in SAMPLE_TICKETS:
                con.execute(
                    "INSERT OR IGNORE INTO support_tickets VALUES (?,?,?,?,?,?)",
                    (number, name, issue, status, now(), now()),
                )

    def _connect(self):
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        return con

    def _run(self, sql: str, params=()) -> int:
        with closing(self._connect()) as con, con:
            cur = con.execute(sql, params)
            return cur.lastrowid if sql.startswith("INSERT") else cur.rowcount

    def _rows(self, sql: str, params=()) -> list[dict]:
        with closing(self._connect()) as con:
            return [dict(row) for row in con.execute(sql, params)]

    # --- tickets ---------------------------------------------------------
    def create_ticket(self, customer_name: str, issue: str) -> str:
        """Insert an unresolved ticket under a new unique 6-digit number."""
        for _ in range(50):
            number = str(random.randint(100000, 999999))
            try:
                self._run(
                    "INSERT INTO support_tickets VALUES (?,?,?,?,?,?)",
                    (number, customer_name, redact(issue), "Unresolved", now(), now()),
                )
                return number
            except sqlite3.IntegrityError:
                continue  # number already taken: the primary key rejected it
        raise RuntimeError("Could not generate a unique ticket number")

    def get_ticket(self, number: str) -> dict | None:
        rows = self._rows(
            "SELECT * FROM support_tickets WHERE ticket_number = ?", (number,)
        )
        return rows[0] if rows else None

    def update_status(self, number: str, status: str) -> bool:
        if status not in STATUSES:
            raise ValueError(f"Status must be one of {STATUSES}")
        return self._run(
            "UPDATE support_tickets SET status = ?, updated_at = ? "
            "WHERE ticket_number = ?",
            (status, now(), number),
        ) == 1

    def list_tickets(self) -> list[dict]:
        return self._rows("SELECT * FROM support_tickets ORDER BY created_at DESC, rowid DESC")

    # --- logs ------------------------------------------------------------
    def log_interaction(self, entry: dict) -> int:
        entry = {**entry, "created_at": now()}
        entry["message"] = redact(entry["message"])
        entry["trace"] = redact(json.dumps(entry["trace"], ensure_ascii=False))
        columns = ", ".join(entry)
        marks = ", ".join("?" * len(entry))
        return self._run(
            f"INSERT INTO interaction_logs ({columns}) VALUES ({marks})",
            tuple(entry.values()),
        )

    def list_logs(self) -> list[dict]:
        return self._rows("SELECT * FROM interaction_logs ORDER BY id DESC")

    def rate(self, log_id: int, rating: str) -> None:
        self._run("UPDATE interaction_logs SET rating = ? WHERE id = ?", (rating, log_id))

    # --- improvement loop --------------------------------------------------
    def add_correction(self, message: str, category: str) -> None:
        self._run(
            "INSERT INTO corrections (created_at, message, category) VALUES (?,?,?)",
            (now(), redact(message), category),
        )

    def recent_corrections(self, limit: int = 5) -> list[dict]:
        return self._rows(
            "SELECT message, category FROM corrections ORDER BY id DESC LIMIT ?", (limit,)
        )
