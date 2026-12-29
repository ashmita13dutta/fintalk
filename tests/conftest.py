import datetime as dt
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

from fintalk import Ledger, Session  # noqa: E402

TODAY = dt.date(2026, 11, 13)            # a Friday


class Clock:
    """A clock the test moves by hand."""

    def __init__(self):
        self.now = dt.datetime.combine(TODAY, dt.time(10, 0, 0))

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += dt.timedelta(seconds=seconds)


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def ledger():
    return Ledger(":memory:")


@pytest.fixture
def session(ledger, clock):
    return Session(ledger, clock=clock)


@pytest.fixture
def say(session, clock):
    """say("...") -> Reply, one second of conversation time per turn."""
    def _say(text):
        clock.advance(1)
        return session.handle(text)
    return _say
