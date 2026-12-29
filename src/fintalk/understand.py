"""Turns one utterance into one intent, deterministically. No state, no side effects: session.py decides what to do with it.

    understand(text, today, rules) -> {"kind": ..., ...}

kinds: yes, no, undo, cancel, choice, delete, edit, query, correction, create, unknown.

The order matters and is the safety policy: explicit commands on existing entries (delete, change) and questions are recognised
before anything can be read as a new transaction, and an utterance that opens like a correction ("no, it was 250") is never
turned into a new entry here; the session decides, knowing whether there is an entry it could refer to.
"""
import re

from . import dates
from .nlu import CATEGORIES

_STRIP = re.compile(r"[\s.,!?]+")
_POLITE = re.compile(r"\b(?:please|pls|thanks|thank you)\b")
YES = re.compile(r"(?:yes|yeah|yep|yup|ya|haan|ha|ji|ok|okay|sure|correct|right|confirm|confirmed|go ahead|do it|"
                 r"yes do it|yes go ahead|that'?s right|that is right|yes that'?s right|yes correct)")
NO = re.compile(r"(?:no|nope|nah|nahi|nahin|na|don'?t|do not|stop|wrong|not that|no don'?t|no do not)")
UNDO = re.compile(r"(?:undo|undo (?:that|it|this)|undo the last (?:one|change|entry)|revert (?:that|it)|take (?:that|it) back)")
CANCEL = re.compile(r"\b(?:cancel(?: (?:that|it|this))?|never ?mind|forget (?:it|that|this)(?: \w+)?|leave it|"
                    r"ignore (?:it|that|this)(?: \w+)?|stop saving(?: (?:it|that|this))?|skip (?:it|that|this)(?: \w+)?|"
                    r"(?:don'?t|do not) (?:save|add|record|log|note)(?: (?:this|that|it)(?: \w+)?)?)")
DELETE = re.compile(r"\b(?:delete|remove|erase|scrap|clear|drop|discard|get rid of|cancel)\b")
_LEAD_IN = (r"^(?:(?:please|pls|kindly|ok|okay|so|now|and|then|just|no|wait|actually|hey|can you|could you|will you|"
            r"would you|i want to|i need to|i would like to|i'd like to|let's|go ahead and)\s+)*")
DELETE_LEAD = re.compile(_LEAD_IN + r"(?:delete|remove|erase|scrap|clear|drop|discard|get rid of|cancel)\b")
CHANGE_LEAD = re.compile(_LEAD_IN + r"(?:change|update|edit|correct|fix|modify|set|make|put|replace|move)\b")
DIRECT_EDIT = re.compile(r"\b(?:set|make|change|put|update|correct|fix|move)\s+(?:it|that|this)\b")
SAID_BUT = re.compile(r"\bi said\b.*\bbut\b")
CATEGORY_STATEMENT = re.compile(r"\bwrong (?:category|amount|date)\b|\bbelongs? (?:to|in|under)\b")
# a category the speaker names outright, possibly one the app does not have ("under Savings", "and Bills")
CATEGORY_NAMED = re.compile(r"\b(?:category\s+(?:to|as|is|should be)|belongs? (?:to|in|under)|under|use|and|"
                            r"(?:make|set|mark|call) (?:it|that|this)(?: as| to)?)\s+([a-z][a-z ]{1,20}?)\s*$")
CATEGORY_ALIASES = {"bills": "utilities", "bill": "utilities", "travel": "transport", "grocery": "groceries"}
LOG_COMMAND = re.compile(r"^(?:please\s+)?(?:add|log|record|note)\s+(?:an?\s+|my\s+)?(expense|income)\b")
CHANGE = re.compile(r"\b(?:change|update|edit|correct|fix|modify|set|make|put|replace|move)\b")
LAST = re.compile(r"\b(?:last|previous|latest|recent|just now)\b")
ENTRY = re.compile(r"\b(?:transaction|expense|income|entry|payment|record|one|it|that|this)\b")
LEAD_CORRECTION = re.compile(r"^(?:no|nope|actually|sorry|wait|oops|oh|i meant|i mean|it was|that was|it should|that should|"
                             r"it is|it's|that's|that is|make (?:it|that)|not \S+)\b")
FIELD_WORDS = re.compile(r"\b(?:amount|price|cost|category|date|day)\b")
SPLIT_TO = re.compile(r"\b(?:to|as|into|under|should be|should have been|with)\b")
NEGATED_VALUE = re.compile(r",?\s*\b(?:not|instead of|rather than)\s+(?:₹\s*)?(?:rs\.?\s*)?[\w.,]+?(?:\s+rupees?)?(?=[\s,.!?]|$)")
ORDINALS = {"1": 1, "one": 1, "first": 1, "2": 2, "two": 2, "second": 2, "3": 3, "three": 3, "third": 3, "4": 4, "four": 4,
            "fourth": 4, "5": 5, "five": 5, "fifth": 5}
CHOICE = re.compile(r"(?:the |number |option )?(" + "|".join(ORDINALS) + r")(?: one)?")
TYPE_VALUE = re.compile(r"\b(?:an?\s+|my\s+)?(income|earning|expense|spending)\b(?!\s+(?:amount|category|date|entry))|\bi (received) (?:it|that)\b")
PRONOUN = re.compile(r"\b(?:it|that|this)\b")
PLAIN_NUMBER =re.compile(r"(?<![\w.])(\d[\d,]*(?:\.\d{1,2})?)(?![\w.]*\d)")
# numbers that belong to a date, not to an amount: "5th", "3 days", "March 2025", "5 March", "in 2025"
_MON = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*"
DATE_NUMBER = re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)\b|\b\d{{1,3}}\s+days?\b|\b{_MON}\.?\s+\d{{1,4}}\b|\b\d{{1,2}}\s+(?:of\s+)?{_MON}\b|"
                         r"\b(?:in|year)\s+(?:19|20)\d{2}\b")
TYPE_WORDS = [("income", re.compile(r"\b(?:income|earning|earnings|salary|credit)\b")),
              ("expense", re.compile(r"\b(?:expense|expenses|spending|purchase|payment)\b"))]


def delete_command(low):
    """True only for an instruction to delete an entry: the delete verb must open a clause (after at most a polite lead-in) and
    that clause must mention an entry. "My son drop it" and "I had to remove the old cover" are narration, not commands."""
    for clause in re.split(r"[.,;!?]+", low):
        clause = clause.strip()
        if DELETE_LEAD.match(clause) and (ENTRY.search(clause) or LAST.search(clause)):
            return True
    return False


def change_clause(low):
    """Index of the first clause that opens with a change verb (after at most a polite lead-in), or None."""
    for i, clause in enumerate(re.split(r"[.,;!?]+", low)):
        if CHANGE_LEAD.match(clause.strip()):
            return i
    return None


def _bare(low):
    return _STRIP.sub(" ", _POLITE.sub(" ", low)).strip()


def category_in(low, rules):
    """A category the text names: one of the closed list by name, else the extractor's item vocabulary."""
    for c in CATEGORIES:
        if re.search(rf"\b{c}\b", low):
            return c
    for alias, c in CATEGORY_ALIASES.items():
        if re.search(rf"\b{alias}\b", low):
            return c
    return rules.find_category(low, "expense")


def amount_in(low, rules):
    """The amount a command or correction states. The extractor's reading comes first; when it abstains because of the words
    around the number ("my 300 expense", "1500 under medicine"), a plain number that is not part of a date is accepted, since in
    a command about an existing entry a bare number can only be an amount."""
    amount = rules.find_amount(low)
    if amount is None:
        m = PLAIN_NUMBER.search(DATE_NUMBER.sub(" ", low))
        if m:
            amount = float(m.group(1).replace(",", ""))
            amount = int(amount) if amount == int(amount) else amount
    return amount


def values_in(low, today, rules):
    """The new values a correction states: {"amount": rupees, "category": ..., "date": (date, precision)}, only those present.
    A value the speaker negates ("not 200", "not today") is removed first, so only the intended value is read."""
    kept = NEGATED_VALUE.sub(" ", low)
    out = {}
    amount = amount_in(kept, rules)
    if amount is not None:
        out["amount"] = amount
    category = category_in(kept, rules)
    if category:
        out["category"] = category
    else:
        m = CATEGORY_NAMED.search(kept.strip(" .,!?"))
        if m and amount_in(m.group(1), rules) is None and m.group(1).strip() not in ("it", "that", "this"):
            out["category_raw"] = m.group(1).strip()        # named, but not a category the app has: the session says so
    date = dates.explicit_date(kept, today, rules.find_date)
    if date:
        out["date"] = date
    m = TYPE_VALUE.search(kept)
    if m:
        out["type"] = "income" if m.group(1) in ("income", "earning", "received") else "expense"
    return out


def target_in(low, today, rules):
    """Which entry a command is about: {"last": True} or descriptive filters (amount, category, date, type)."""
    filters = {}
    amount = amount_in(low, rules)
    if amount is not None:
        filters["amount"] = amount
    category = category_in(low, rules)
    if category:
        filters["category"] = category
    date = dates.explicit_date(low, today, rules.find_date)
    if date:
        filters["date"] = date
    for name, rx in TYPE_WORDS:
        if rx.search(low) and name != "expense":            # "expense" is also the generic word for an entry
            filters["type"] = name
    return filters or {"last": True}


def _query(low, today, rules):
    if re.search(r"\b(?:balance|net|left over|left with|saved|savings|save)\b", low):
        kind = "net"
    elif re.search(r"\b(?:most|highest|top|biggest|largest|maximum|max)\b|\bon what\b|\bwhich (?:category|thing)\b|\bwhere did\b", low):
        kind = "top_category"
    elif re.search(r"\bhow many\b", low):
        kind = "count"
    elif re.search(r"\bhow much\b|\btotal\b|\bsum\b|\bspending\b|\bspent\b|\bspend\b|\bearn(?:ed|ings)?\b", low) and not re.search(
            r"\b(?:list|history|transactions|entries)\b", low):
        kind = "total"
    else:
        kind = "list"
    txn_type = None
    if re.search(r"\b(?:earn\w*|income|receiv\w*|got paid|credited|salary)\b", low):
        txn_type = "income"
    elif re.search(r"\b(?:spen[dt]\w*|expens\w*|paid|pay|bought|buy|purchas\w*|cost)\b", low):
        txn_type = "expense"
    if kind in ("total", "top_category", "count") and txn_type is None:
        txn_type = "expense" if kind != "count" else None
    category = category_in(low, rules)
    if category == "salary":
        txn_type = "income"
    return {"kind": "query", "query": kind, "type": txn_type, "category": category, "period": dates.parse_period(low, today)}


def understand(text, today, rules):
    low = " ".join(text.lower().split())
    bare = _bare(low)
    if not bare:
        return {"kind": "unknown", "reason": "empty"}
    if YES.fullmatch(bare):
        return {"kind": "yes"}
    if NO.fullmatch(bare):
        return {"kind": "no"}
    if UNDO.fullmatch(bare):
        return {"kind": "undo"}
    m = CHOICE.fullmatch(bare)
    if m:
        return {"kind": "choice", "n": ORDINALS[m.group(1)], "values": values_in(low, today, rules)}
    cancel = CANCEL.search(low)
    if cancel and not LAST.search(low) and not rules.find_amount(low) and len(bare.split()) <= 6:
        return {"kind": "cancel"}
    if cancel and cancel.start() == 0 and not LAST.search(low) and rules.find_amount(low[cancel.end():]) is not None:
        return {"kind": "correction", "values": values_in(low[cancel.end():], today, rules), "creation": None}   # "cancel that, I spent 200"
    if delete_command(low) and re.search(r"\bthis\b", low) and not LAST.search(low) and target_in(low, today, rules) == {"last": True}:
        return {"kind": "cancel"}                            # "remove this expense": the one being talked about right now

    reason = rules.veto_reason(low)
    if reason == "query":
        return _query(low, today, rules)
    if delete_command(low):
        return {"kind": "delete", "target": target_in(low, today, rules)}
    if SAID_BUT.search(low):
        return {"kind": "correction", "values": values_in(low[low.rindex("but"):], today, rules), "creation": None}
    if CATEGORY_STATEMENT.search(low):
        return {"kind": "edit", "target": {"last": True}, "values": values_in(low, today, rules)}

    creation = rules.extract(text)
    reports = creation["is_transaction"] and rules.analyze(text)["type_explicit"]      # the utterance itself reports a payment
    # A change is a command only in a command's form: a clause that opens with a change verb, or "make it / set that ...".
    # "Paid 80 for the auto, oh actually make that 100" reports its own entry and corrects itself, so it is one new entry;
    # an utterance that reports a payment is read as a command only when the command comes first.
    clause = change_clause(low)
    direct = DIRECT_EDIT.search(low)
    commands = (clause is not None and (reason == "edit_delete" or FIELD_WORDS.search(low) or PRONOUN.search(low))) or direct
    opens = clause == 0 or (direct is not None and direct.start() == 0)
    if commands and (opens or not reports):
        parts = SPLIT_TO.split(low)
        head, tail = (parts[0], " ".join(parts[1:])) if len(parts) > 1 else ("", low)
        values = values_in(tail, today, rules)
        if "category" not in values and "category_raw" not in values:
            named = CATEGORY_NAMED.search(low.strip(" .,!?"))
            if named and amount_in(named.group(1), rules) is None and named.group(1).strip() not in ("it", "that", "this"):
                values["category_raw"] = named.group(1).strip()
        target = target_in(head, today, rules) if head else {"last": True}
        return {"kind": "edit", "target": target, "values": values}

    m = LOG_COMMAND.match(low)
    if m and not creation["is_transaction"] and reason is None:     # "add expense 1500 cab": an explicit command the extractor misses
        amount = target_in(low, today, rules).get("amount")
        if amount is not None:
            return {"kind": "create", "creation": {"is_transaction": True, "type": m.group(1), "amount": amount,
                                                   "category": category_in(low, rules) if m.group(1) == "expense" else None,
                                                   "date": rules.find_date(low), "merchant": rules.find_merchant(text, low)}}
    if LEAD_CORRECTION.match(low):
        return {"kind": "correction", "values": values_in(low, today, rules), "creation": creation if reports else None}
    if creation["is_transaction"]:
        return {"kind": "create", "creation": creation}
    # Words like "remove" or "change" inside a story are not a command: nothing is created, changed or deleted.
    return {"kind": "unknown", "reason": reason or "no_event"}
