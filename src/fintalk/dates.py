"""Calendar arithmetic: turning the extractor's date phrases into dates, and query wording into periods.

Conventions (weeks start on Monday):
  * a transaction dated to a whole period ("last week", "last month", "in March") is stored on the FIRST day of that period with
    date_precision "week" or "month", so a query for that period includes it and no day is invented silently;
  * a month or a day-and-month without a year means its most recent occurrence that is not in the future;
  * anything that cannot be resolved returns None, and the caller asks instead of guessing.
"""
import calendar
import datetime as dt
import re

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
          "december"]
MONTH_ABBR = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "sept": 9, "oct": 10, "nov": 11,
              "dec": 12}
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
SMALL = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
         "a": 1, "couple of": 2}
_MONTH_RE = "|".join(MONTHS + sorted(MONTH_ABBR, key=len, reverse=True))
_N = r"(\d{1,3}|one|two|three|four|five|six|seven|eight|nine|ten|a|couple of)"
DAYS_AGO = re.compile(rf"\b{_N}\s+days?\s+(?:ago|back|before)\b")
# words that show the speaker actually named a date (the extractor's find_date defaults to "today" when none is spoken)
EXPLICIT = re.compile(
    rf"\b(?:today|tonight|yesterday|last night|this (?:morning|afternoon|evening)|just now|last (?:week|month|{'|'.join(WEEKDAYS)})|"
    rf"{_MONTH_RE})\b|\bdays?\s+(?:ago|back|before)\b")


def _month_number(token):
    token = token.lower().rstrip(".")
    return MONTHS.index(token) + 1 if token in MONTHS else MONTH_ABBR.get(token)


def month_start(d):
    return d.replace(day=1)


def month_end(d):
    return d.replace(day=calendar.monthrange(d.year, d.month)[1])


def prev_month_start(d):
    return month_start(month_start(d) - dt.timedelta(days=1))


def week_start(d):
    return d - dt.timedelta(days=d.weekday())


def _recent_month(month, today):
    """First day of the most recent such month that has started."""
    year = today.year if month <= today.month else today.year - 1
    return dt.date(year, month, 1)


def resolve(phrase, today):
    """(date, precision) for one of the extractor's date phrases, or None if it cannot be placed on the calendar."""
    if not phrase:
        return None
    p = phrase.strip().lower()
    if p == "today":
        return today, "day"
    if p == "yesterday":
        return today - dt.timedelta(days=1), "day"
    if p == "day before yesterday":
        return today - dt.timedelta(days=2), "day"
    if p == "last week":
        return week_start(today) - dt.timedelta(days=7), "week"
    if p == "last month":
        return prev_month_start(today), "month"
    m = re.fullmatch(r"last (\w+)", p)
    if m and m.group(1) in WEEKDAYS:
        back = (today.weekday() - WEEKDAYS.index(m.group(1))) % 7 or 7     # strictly before today
        return today - dt.timedelta(days=back), "day"
    m = re.fullmatch(r"(\w+)\.?(?: (\d{1,2}))?", p)
    if m and _month_number(m.group(1)):
        month = _month_number(m.group(1))
        if m.group(2) is None:
            return _recent_month(month, today), "month"
        for year in (today.year, today.year - 1):
            try:
                d = dt.date(year, month, int(m.group(2)))
            except ValueError:
                return None                                      # "February 30"
            if d <= today:
                return d, "day"
    return None


def parse_date(low, today, find_date):
    """(date, precision) for the date an utterance names; None when it names one this module cannot resolve.
    `find_date` is the extractor's phrase finder (it answers "today" when no date is spoken)."""
    m = DAYS_AGO.search(low)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else SMALL[m.group(1)]
        return today - dt.timedelta(days=n), "day"
    return resolve(find_date(low), today)


def explicit_date(low, today, find_date):
    """(date, precision) only when the utterance really names a date (used for corrections, slot answers and descriptions of an
    existing entry). Unlike the extractor's phrase finder it does not depend on the preposition ("from March 2025") and it never
    falls back to today."""
    if not EXPLICIT.search(low):
        return None
    period = parse_period(low, today)
    if period is None:
        return None
    start, end, label = period
    if start == end:
        return start, "day"
    if label == "last week":
        return start, "week"
    if start.day == 1 and end == month_end(start):
        return start, "month"
    return None


def parse_period(low, today):
    """(start, end, label) for the period a question asks about, or None when it names no period (the caller then uses all time)."""
    m = re.search(rf"\b(?:last|past|previous)\s+{_N}\s+days\b", low)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else SMALL[m.group(1)]
        return today - dt.timedelta(days=n - 1), today, f"in the last {n} days"
    m = DAYS_AGO.search(low)
    if m:
        n = int(m.group(1)) if m.group(1).isdigit() else SMALL[m.group(1)]
        d = today - dt.timedelta(days=n)
        return d, d, f"on {fmt_day(d)}"
    if re.search(r"\bday before yesterday\b", low):
        d = today - dt.timedelta(days=2)
        return d, d, "the day before yesterday"
    if re.search(r"\byesterday\b|\blast night\b", low):
        d = today - dt.timedelta(days=1)
        return d, d, "yesterday"
    if re.search(r"\b(?:today|tonight|so far today|this (?:morning|afternoon|evening))\b", low):
        return today, today, "today"
    if re.search(r"\b(?:last|previous) week\b", low):
        s = week_start(today) - dt.timedelta(days=7)
        return s, s + dt.timedelta(days=6), "last week"
    if re.search(r"\b(?:this|current) week\b|\bweekly\b", low):
        s = week_start(today)
        return s, s + dt.timedelta(days=6), "this week"
    if re.search(r"\b(?:last|previous) month\b", low):
        s = prev_month_start(today)
        return s, month_end(s), "last month"
    if re.search(r"\b(?:this|current) month\b|\bmonthly\b", low):
        return month_start(today), month_end(today), "this month"
    if re.search(r"\b(?:this|current) year\b|\byearly\b", low):
        return dt.date(today.year, 1, 1), dt.date(today.year, 12, 31), "this year"
    m = re.search(rf"\blast ({'|'.join(WEEKDAYS)})\b", low)
    if m:
        d, _ = resolve("last " + m.group(1), today)
        return d, d, f"last {m.group(1).capitalize()}"
    m = (re.search(rf"\b({_MONTH_RE})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?\b", low)
         or re.search(rf"\b(\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?({_MONTH_RE})\b", low))
    if m:
        a, b = m.group(1), m.group(2)
        month, day = (a, b) if _month_number(a) else (b, a)
        r = resolve(f"{month} {day}", today)
        if r:
            return r[0], r[0], f"on {fmt_day(r[0])}"
    m = re.search(rf"\b({_MONTH_RE})\b(?:\s+(\d{{4}}))?", low)
    if m and not (m.group(1) == "may" and not re.search(r"\b(?:in|during|of|for)\s+may\b", low)):
        month = _month_number(m.group(1))
        s = dt.date(int(m.group(2)), month, 1) if m.group(2) else _recent_month(month, today)
        return s, month_end(s), f"in {MONTHS[month - 1].capitalize()} {s.year}"
    return None


def fmt_day(d, today=None):
    if today is not None:
        if d == today:
            return "today"
        if d == today - dt.timedelta(days=1):
            return "yesterday"
    return f"{d.day} {MONTHS[d.month - 1][:3].capitalize()} {d.year}"


def describe(d, precision, today):
    """How a stored date is read back to the user."""
    if precision == "week":
        return "last week" if d == week_start(today) - dt.timedelta(days=7) else f"the week of {fmt_day(d)}"
    if precision == "month":
        return f"{MONTHS[d.month - 1].capitalize()} {d.year}"
    return fmt_day(d, today)
