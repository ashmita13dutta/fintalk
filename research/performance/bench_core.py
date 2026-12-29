"""Latency and memory of the FinTalk text pipeline (understand -> session -> SQLite ledger), measured, not assumed.

    ..\\.venv\\Scripts\\python.exe bench_core.py [--turns 2000] [--db PATH]

A fixed script of realistic turns (new entries, corrections, questions, deletes with confirmation, non-events) is replayed
until `--turns` turns have been handled, against an on-disk SQLite file by default (the realistic case: every change is
committed to disk). Reported: cold start (import + first turn), per-turn latency percentiles overall and per kind of turn, and
the process's resident memory. Speech recognition and any language model are NOT part of this measurement.
"""
import argparse
import datetime as dt
import os
import statistics
import sys
import tempfile
import time

T_IMPORT = time.perf_counter()
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src"))
from fintalk import Ledger, Session  # noqa: E402

T_IMPORT = time.perf_counter() - T_IMPORT

SCRIPT = [
    "I spent 200 rupees on groceries", "No, it was 250", "Actually, that was transport", "How much did I spend today?",
    "I received 5000 rupees from my client", "Spent two hundred and fifty rupees on vegetables yesterday",
    "Show my expenses from last week", "I paid 380 for dinner at Swiggy last night", "What did I spend the most on this month?",
    "Delete the last transaction", "yes", "undo", "I walked 5000 steps today", "How much did I spend on food this month?",
    "paid 1,350 for the electricity bill", "Change the amount to 1400", "What is my balance this month?", "I spent on lunch", "120",
    "Show my transaction history",
]


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--turns", type=int, default=2000)
    ap.add_argument("--db", help="ledger file (default: a temporary file on disk; use :memory: to exclude disk commits)")
    args = ap.parse_args()
    tmp = None
    path = args.db
    if path is None:
        tmp = tempfile.TemporaryDirectory()
        path = os.path.join(tmp.name, "bench.db")

    class Clock:                      # ten minutes per turn, so each replay of the script is new data, not duplicates
        now = dt.datetime(2026, 11, 13, 8, 0, 0)

        def __call__(self):
            return self.now

    clock = Clock()
    t0 = time.perf_counter()
    session = Session(Ledger(path), clock=clock)
    first = session.handle(SCRIPT[0])
    cold = time.perf_counter() - t0
    assert first.action == "created"
    times, by_action = [], {}
    i = 1
    while len(times) < args.turns:
        text = SCRIPT[i % len(SCRIPT)]
        clock.now += dt.timedelta(seconds=20 if text in ("yes", "120", "undo") or i % len(SCRIPT) in (1, 2, 15) else 600)
        t = time.perf_counter()
        reply = session.handle(text)
        d = (time.perf_counter() - t) * 1000
        times.append(d)
        by_action.setdefault(reply.action, []).append(d)
        i += 1
    total, n = session.ledger.total()
    print(f"import {T_IMPORT * 1000:.0f} ms; cold start (open ledger, load rules, first turn) {cold * 1000:.0f} ms")
    print(f"{len(times)} turns against {'memory' if path == ':memory:' else 'an on-disk SQLite file'}; ledger now holds {n} active entries")
    print(f"per turn: mean {statistics.mean(times):.2f} ms, p50 {pct(times, 50):.2f}, p95 {pct(times, 95):.2f}, p99 {pct(times, 99):.2f}, max {max(times):.2f}")
    for action, xs in sorted(by_action.items(), key=lambda kv: -len(kv[1])):
        print(f"   {action:22s} n={len(xs):5d}  p50 {pct(xs, 50):6.2f} ms  p95 {pct(xs, 95):6.2f} ms")
    try:
        import psutil
        print(f"resident memory {psutil.Process().memory_info().rss / 2**20:.0f} MB")
    except ImportError:
        print("resident memory: psutil not installed")
    session.ledger.close()
    if tmp:
        tmp.cleanup()


if __name__ == "__main__":
    main()
