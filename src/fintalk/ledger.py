"""The transaction store: one SQLite file, amounts in integer paise, nothing ever physically deleted.

Every change (create, update, delete, restore) is written to an append-only `events` table together with the row before and
after, in the same database transaction as the change itself. That log is what makes undo possible and what an audit reads.
All totals are computed here in SQL from active rows; no caller does arithmetic on amounts outside this module.
"""
import dataclasses
import datetime as dt
import decimal
import json
import sqlite3

TYPES = ("expense", "income", "transfer", "savings")
PRECISIONS = ("day", "week", "month")
FIELDS = ("type", "amount_paise", "category", "merchant", "date", "date_precision")

SCHEMA = f"""
CREATE TABLE IF NOT EXISTS transactions (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    type           TEXT NOT NULL CHECK (type IN {TYPES}),
    amount_paise   INTEGER NOT NULL CHECK (amount_paise > 0),
    category       TEXT,
    merchant       TEXT,
    date           TEXT NOT NULL,
    date_precision TEXT NOT NULL DEFAULT 'day' CHECK (date_precision IN {PRECISIONS}),
    source_text    TEXT,
    status         TEXT NOT NULL DEFAULT 'active' CHECK (status IN ('active', 'deleted')),
    created_at     TEXT NOT NULL,
    updated_at     TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    at          TEXT NOT NULL,
    op          TEXT NOT NULL CHECK (op IN ('create', 'update', 'delete', 'restore')),
    txn_id      INTEGER NOT NULL REFERENCES transactions(id),
    before      TEXT,
    after       TEXT,
    source_text TEXT,
    undone      INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_txn_date ON transactions(status, date);
"""


class LedgerError(ValueError):
    """An invalid value or an impossible operation. Nothing was written."""


def to_paise(amount):
    """Rupees (int, float, str or Decimal) to integer paise, exactly. Rejects non-numbers, non-positive and sub-paise values."""
    if isinstance(amount, bool) or amount is None:
        raise LedgerError(f"not an amount: {amount!r}")
    try:
        d = decimal.Decimal(str(amount))
    except decimal.InvalidOperation:
        raise LedgerError(f"not an amount: {amount!r}") from None
    if not d.is_finite() or d <= 0:
        raise LedgerError(f"an amount must be a positive number, got {amount!r}")
    paise = d * 100
    if paise != paise.to_integral_value():
        raise LedgerError(f"an amount cannot be finer than one paisa, got {amount!r}")
    return int(paise)


@dataclasses.dataclass(frozen=True)
class Transaction:
    id: int
    type: str
    amount_paise: int
    category: str | None
    merchant: str | None
    date: dt.date
    date_precision: str
    source_text: str | None
    status: str
    created_at: dt.datetime
    updated_at: dt.datetime

    def snapshot(self):
        return {"type": self.type, "amount_paise": self.amount_paise, "category": self.category, "merchant": self.merchant,
                "date": self.date.isoformat(), "date_precision": self.date_precision, "status": self.status}


def _row(r):
    return Transaction(r["id"], r["type"], r["amount_paise"], r["category"], r["merchant"], dt.date.fromisoformat(r["date"]),
                       r["date_precision"], r["source_text"], r["status"], dt.datetime.fromisoformat(r["created_at"]),
                       dt.datetime.fromisoformat(r["updated_at"]))


def _validate(values):
    if "type" in values and values["type"] not in TYPES:
        raise LedgerError(f"unknown transaction type {values['type']!r}")
    if "amount_paise" in values and (isinstance(values["amount_paise"], bool) or not isinstance(values["amount_paise"], int)
                                     or values["amount_paise"] <= 0):
        raise LedgerError(f"amount_paise must be a positive integer, got {values['amount_paise']!r}")
    if "date" in values and not isinstance(values["date"], dt.date):
        raise LedgerError(f"date must be a date, got {values['date']!r}")
    if "date_precision" in values and values["date_precision"] not in PRECISIONS:
        raise LedgerError(f"unknown date precision {values['date_precision']!r}")
    for key in ("category", "merchant"):
        if values.get(key) is not None and not str(values[key]).strip():
            raise LedgerError(f"{key} cannot be blank")


class Ledger:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA foreign_keys = ON")
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    # ------------------------------------------------------------------ changes (each one atomic, each one logged)

    def _event(self, now, op, txn_id, before, after, source_text):
        cur = self.db.execute("INSERT INTO events (at, op, txn_id, before, after, source_text) VALUES (?, ?, ?, ?, ?, ?)",
                              (now.isoformat(), op, txn_id, json.dumps(before) if before else None,
                               json.dumps(after) if after else None, source_text))
        return cur.lastrowid

    def add(self, *, type, amount_paise, date, now, category=None, merchant=None, date_precision="day", source_text=None):
        values = {"type": type, "amount_paise": amount_paise, "category": category, "merchant": merchant, "date": date,
                  "date_precision": date_precision}
        _validate(values)
        with self.db:
            cur = self.db.execute(
                "INSERT INTO transactions (type, amount_paise, category, merchant, date, date_precision, source_text, created_at, "
                "updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (type, amount_paise, category, merchant, date.isoformat(), date_precision, source_text, now.isoformat(),
                 now.isoformat()))
            txn = self.get(cur.lastrowid)
            self._event(now, "create", txn.id, None, txn.snapshot(), source_text)
        return txn

    def update(self, txn_id, changes, *, now, source_text=None):
        unknown = set(changes) - set(FIELDS)
        if unknown:
            raise LedgerError(f"cannot change {sorted(unknown)}")
        _validate(changes)
        before = self.get(txn_id)
        if before.status != "active":
            raise LedgerError(f"transaction {txn_id} is deleted")
        stored = {k: (v.isoformat() if isinstance(v, dt.date) else v) for k, v in changes.items()}
        if not stored:
            return before
        with self.db:
            sets = ", ".join(f"{k} = ?" for k in stored)
            self.db.execute(f"UPDATE transactions SET {sets}, updated_at = ? WHERE id = ?",
                            (*stored.values(), now.isoformat(), txn_id))
            after = self.get(txn_id)
            self._event(now, "update", txn_id, before.snapshot(), after.snapshot(), source_text)
        return after

    def _set_status(self, txn_id, status, op, now, source_text):
        before = self.get(txn_id)
        if before.status == status:
            raise LedgerError(f"transaction {txn_id} is already {status}")
        with self.db:
            self.db.execute("UPDATE transactions SET status = ?, updated_at = ? WHERE id = ?", (status, now.isoformat(), txn_id))
            after = self.get(txn_id)
            self._event(now, op, txn_id, before.snapshot(), after.snapshot(), source_text)
        return after

    def delete(self, txn_id, *, now, source_text=None):
        """Soft delete: the row stays, marked deleted, and can be restored."""
        return self._set_status(txn_id, "deleted", "delete", now, source_text)

    def restore(self, txn_id, *, now, source_text=None):
        return self._set_status(txn_id, "active", "restore", now, source_text)

    def last_event(self, since=None):
        """The newest event that has not been undone (optionally only those at or after `since`)."""
        row = self.db.execute("SELECT * FROM events WHERE undone = 0 AND at >= ? ORDER BY id DESC LIMIT 1",
                              (since.isoformat() if since else "",)).fetchone()
        return dict(row) if row else None

    def undo(self, event_id, *, now):
        """Reverses one event. Refuses when the row has changed since (the event is not the row's latest live change)."""
        ev = self.db.execute("SELECT * FROM events WHERE id = ?", (event_id,)).fetchone()
        if ev is None or ev["undone"]:
            raise LedgerError("nothing to undo")
        newer = self.db.execute("SELECT 1 FROM events WHERE txn_id = ? AND id > ? AND undone = 0", (ev["txn_id"], event_id)).fetchone()
        if newer:
            raise LedgerError("that entry has been changed since")
        with self.db:
            if ev["op"] == "create":
                self.db.execute("UPDATE transactions SET status = 'deleted', updated_at = ? WHERE id = ?", (now.isoformat(), ev["txn_id"]))
            else:
                b = json.loads(ev["before"])
                self.db.execute("UPDATE transactions SET type = ?, amount_paise = ?, category = ?, merchant = ?, date = ?, "
                                "date_precision = ?, status = ?, updated_at = ? WHERE id = ?",
                                (b["type"], b["amount_paise"], b["category"], b["merchant"], b["date"], b["date_precision"],
                                 b["status"], now.isoformat(), ev["txn_id"]))
            self.db.execute("UPDATE events SET undone = 1 WHERE id = ?", (event_id,))
        return ev["op"], self.get(ev["txn_id"])

    # ------------------------------------------------------------------ reads

    def get(self, txn_id):
        row = self.db.execute("SELECT * FROM transactions WHERE id = ?", (txn_id,)).fetchone()
        if row is None:
            raise LedgerError(f"no transaction {txn_id}")
        return _row(row)

    @staticmethod
    def _where(type=None, category=None, start=None, end=None, amount_paise=None, merchant=None, created_since=None,
               uncategorised=False):
        cond, args = ["status = 'active'"], []
        for col, val in (("type", type), ("amount_paise", amount_paise)):
            if val is not None:
                cond.append(f"{col} = ?")
                args.append(val)
        if uncategorised:
            cond.append("category IS NULL")
        elif category is not None:
            cond.append("category = ?")
            args.append(category)
        if merchant is not None:
            cond.append("lower(merchant) = lower(?)")
            args.append(merchant)
        if start is not None:
            cond.append("date >= ?")
            args.append(start.isoformat())
        if end is not None:
            cond.append("date <= ?")
            args.append(end.isoformat())
        if created_since is not None:
            cond.append("created_at >= ?")
            args.append(created_since.isoformat())
        return " AND ".join(cond), args

    def find(self, limit=None, **filters):
        """Active transactions matching the filters, newest first (by date, then by entry order)."""
        where, args = self._where(**filters)
        sql = f"SELECT * FROM transactions WHERE {where} ORDER BY date DESC, id DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        return [_row(r) for r in self.db.execute(sql, args)]

    def latest(self):
        """The most recently entered active transaction."""
        row = self.db.execute("SELECT * FROM transactions WHERE status = 'active' ORDER BY id DESC LIMIT 1").fetchone()
        return _row(row) if row else None

    def total(self, **filters):
        """(sum in paise, number of entries) over active transactions."""
        where, args = self._where(**filters)
        s, n = self.db.execute(f"SELECT COALESCE(SUM(amount_paise), 0), COUNT(*) FROM transactions WHERE {where}", args).fetchone()
        return s, n

    def by_category(self, **filters):
        """[(category or None, sum in paise, count)], largest first."""
        where, args = self._where(**filters)
        rows = self.db.execute(f"SELECT category, SUM(amount_paise) AS s, COUNT(*) AS n FROM transactions WHERE {where} "
                               "GROUP BY category ORDER BY s DESC, category", args)
        return [(r["category"], r["s"], r["n"]) for r in rows]
