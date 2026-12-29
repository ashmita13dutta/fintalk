import datetime as dt

import pytest

from fintalk import dates
from fintalk.nlu import load_rules

TODAY = dt.date(2026, 11, 13)            # a Friday
D = dt.date
rules = load_rules()


@pytest.mark.parametrize("phrase, expected", [
    ("today", (D(2026, 11, 13), "day")),
    ("yesterday", (D(2026, 11, 12), "day")),
    ("day before yesterday", (D(2026, 11, 11), "day")),
    ("last Monday", (D(2026, 11, 9), "day")),
    ("last Friday", (D(2026, 11, 6), "day")),              # strictly before today
    ("last week", (D(2026, 11, 2), "week")),               # Monday of the previous week
    ("last month", (D(2026, 10, 1), "month")),
    ("March", (D(2026, 3, 1), "month")),
    ("December", (D(2025, 12, 1), "month")),               # has not started this year
    ("November 5", (D(2026, 11, 5), "day")),
    ("November 20", (D(2025, 11, 20), "day")),             # would be in the future this year
    ("February 30", None),
    ("someday", None),
    (None, None),
])
def test_resolve(phrase, expected):
    assert dates.resolve(phrase, TODAY) == expected


def test_resolve_last_month_in_january_goes_to_the_previous_year():
    assert dates.resolve("last month", D(2026, 1, 15)) == (D(2025, 12, 1), "month")


@pytest.mark.parametrize("text, expected", [
    ("paid 300 for a cab 3 days ago", (D(2026, 11, 10), "day")),
    ("spent 50 two days back", (D(2026, 11, 11), "day")),
    ("spent 200 on groceries", (D(2026, 11, 13), "day")),
    ("spent 200 on groceries yesterday", (D(2026, 11, 12), "day")),
    ("spent 200 on groceries this week", None),            # the extractor abstains: the app must ask
])
def test_parse_date(text, expected):
    assert dates.parse_date(text, TODAY, rules.find_date) == expected


def test_explicit_date_is_none_when_no_date_is_spoken():
    assert dates.explicit_date("no, it was 250", TODAY, rules.find_date) is None
    assert dates.explicit_date("it was yesterday", TODAY, rules.find_date) == (D(2026, 11, 12), "day")


@pytest.mark.parametrize("text, start, end", [
    ("how much did i spend today", D(2026, 11, 13), D(2026, 11, 13)),
    ("show yesterday's expenses", D(2026, 11, 12), D(2026, 11, 12)),
    ("expenses this week", D(2026, 11, 9), D(2026, 11, 15)),
    ("my weekly spending", D(2026, 11, 9), D(2026, 11, 15)),
    ("show my expenses from last week", D(2026, 11, 2), D(2026, 11, 8)),
    ("monthly spending", D(2026, 11, 1), D(2026, 11, 30)),
    ("how much did i spend last month", D(2026, 10, 1), D(2026, 10, 31)),
    ("groceries in february", D(2026, 2, 1), D(2026, 2, 28)),
    ("spending in december", D(2025, 12, 1), D(2025, 12, 31)),
    ("spending in march 2025", D(2025, 3, 1), D(2025, 3, 31)),
    ("what did i spend on 5 november", D(2026, 11, 5), D(2026, 11, 5)),
    ("expenses in the last 7 days", D(2026, 11, 7), D(2026, 11, 13)),
    ("spending this year", D(2026, 1, 1), D(2026, 12, 31)),
])
def test_parse_period(text, start, end):
    assert dates.parse_period(text, TODAY)[:2] == (start, end)


def test_parse_period_none_when_no_period_is_named():
    assert dates.parse_period("how much did i spend on groceries", TODAY) is None
    assert dates.parse_period("how much may i have spent", TODAY) is None      # "may" the verb is not the month
