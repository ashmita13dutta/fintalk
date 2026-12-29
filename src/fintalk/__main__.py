"""Command line for the FinTalk core.

    python run_fintalk.py                         interactive conversation (type what you would say; "quit" to leave)
    python run_fintalk.py "I spent 200 on tea"    one or more utterances, handled in order as one conversation
    python run_fintalk.py --db my.db --today 2026-11-13 ...

The ledger is a local SQLite file (default: fintalk.db in the current folder). Nothing leaves this computer.
"""
import argparse
import datetime as dt
import sys

from .ledger import Ledger
from .session import Session


def main(argv=None):
    ap = argparse.ArgumentParser(prog="fintalk", description="FinTalk core: record and query personal finances in plain language.")
    ap.add_argument("utterances", nargs="*", help="utterances to handle in order; none starts an interactive conversation")
    ap.add_argument("--db", default="fintalk.db", help="SQLite ledger file (use :memory: for a throwaway ledger)")
    ap.add_argument("--today", help="pretend today is this date (YYYY-MM-DD), for testing")
    args = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")            # the rupee sign on a Windows console
    clock = dt.datetime.now
    if args.today:
        day = dt.date.fromisoformat(args.today)
        clock = lambda: dt.datetime.combine(day, dt.datetime.now().time())
    session = Session(Ledger(args.db), clock=clock)
    if args.utterances:
        for u in args.utterances:
            print(f"> {u}\n{session.handle(u).text}")
        return 0
    print('FinTalk. Say what you spent or received, ask about it, or correct it. "quit" to leave.')
    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if line.lower() in ("quit", "exit", "bye"):
            return 0
        if line:
            print(session.handle(line).text)


if __name__ == "__main__":
    sys.exit(main())
