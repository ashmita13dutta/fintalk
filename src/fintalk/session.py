"""The dialogue manager: one user, one conversation, one ledger.

    reply = session.handle("I spent 200 rupees on groceries")
    reply.text    what to say back
    reply.action  what happened, as a stable code (tests and a future API read this, not the wording)

Safety policy, in one place:
  * a new entry needs a stated amount; a missing amount or an unresolvable date is asked for, never guessed;
  * the entry just made in this conversation can be corrected directly for a short window (the change is echoed old -> new and
    can be undone); changing any other entry, and every delete, needs an explicit yes;
  * a question waiting for an answer expires; a late "yes" changes nothing;
  * an input that is neither an answer nor a cancel drops the waiting request (nothing is changed) and is then handled normally;
  * an identical entry made moments ago, and an unusually large amount, are confirmed before saving;
  * a correction with nothing to refer to, or with several candidates, is asked about; deletes are soft and restorable.
The three time limits and the amount limit are placeholders: choosing them is an open research question, not a tuned result.
"""
import dataclasses
import datetime as dt

from . import dates, understand
from .ledger import Ledger, LedgerError, to_paise
from .nlu import CATEGORIES, load_rules


@dataclasses.dataclass
class Settings:
    pending_ttl_s: int = 60              # how long a question waits for its answer
    correction_window_s: int = 300       # how long "the entry I just made" can be corrected without a confirmation
    duplicate_window_s: int = 120        # an identical entry made within this time is confirmed first
    large_amount_paise: int = 10_00_000 * 100      # amounts above 10 lakh rupees are confirmed first
    list_limit: int = 10


@dataclasses.dataclass
class Reply:
    text: str
    action: str
    txn: object = None
    data: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass
class Pending:
    kind: str                # "confirm", "slot", "choose", "replace_or_new"
    data: dict
    expires_at: dt.datetime


def inr(paise):
    """Indian digit grouping: 12345678 paise -> ₹1,23,456.78 (paise shown only when not zero)."""
    rupees, rest = divmod(int(paise), 100)
    s = str(rupees)
    if len(s) > 3:
        head, tail = s[:-3], s[-3:]
        groups = []
        while len(head) > 2:
            groups.insert(0, head[-2:])
            head = head[:-2]
        s = ",".join([head] + groups + [tail])
    return f"₹{s}" + (f".{rest:02d}" if rest else "")


class Session:
    def __init__(self, ledger=None, *, clock=dt.datetime.now, settings=None, rules=None):
        self.ledger = ledger or Ledger()
        self.clock = clock
        self.settings = settings or Settings()
        self.rules = rules or load_rules()
        self.pending = None
        self.last_txn_id = None          # the entry this conversation last created or changed
        self.last_txn_at = None
        self.started_at = self.clock()

    # ------------------------------------------------------------------ wording

    def describe(self, txn):
        today = self.clock().date()
        what = f" for {txn.category}" if txn.category else ""
        where = f" at {txn.merchant}" if txn.merchant else ""
        return f"{txn.type} of {inr(txn.amount_paise)}{what}{where}, {dates.describe(txn.date, txn.date_precision, today)}"

    # ------------------------------------------------------------------ entry point

    def handle(self, text):
        now = self.clock()
        intent = understand.understand(text, now.date(), self.rules)
        prefix = ""
        if self.pending is not None:
            if now > self.pending.expires_at:
                expired, self.pending = self.pending, None
                if intent["kind"] in ("yes", "no", "choice") or (expired.kind == "slot" and intent["kind"] == "unknown"):
                    return Reply("That request has expired, so nothing was changed. Please say it again.", "expired")
            else:
                reply = self._answer_pending(intent, text, now)
                if reply is not None:
                    return reply
                self.pending = None
                prefix = "Okay, I have left that as it was. "
        reply = self._dispatch(intent, text, now)
        reply.text = prefix + reply.text
        return reply

    def _dispatch(self, intent, text, now):
        kind = intent["kind"]
        if kind == "create":
            return self._create(intent["creation"], text, now)
        if kind == "query":
            return self._query(intent, now)
        if kind == "delete":
            return self._delete(intent, text, now)
        if kind == "edit":
            return self._edit(intent["target"], intent["values"], text, now)
        if kind == "correction":
            return self._correction(intent, text, now)
        if kind == "undo":
            return self._undo(now)
        if kind == "cancel":
            return self._cancel_recent(now)
        if kind in ("yes", "no", "choice"):
            return Reply("There is nothing waiting for an answer.", "nothing_pending")
        return Reply("I did not record anything. I can note an expense or income, answer questions about your entries, "
                     "or change or delete an entry.", "not_understood", data={"reason": intent.get("reason")})

    def _ask(self, kind, data, question, action, now, txn=None):
        self.pending = Pending(kind, data, now + dt.timedelta(seconds=self.settings.pending_ttl_s))
        return Reply(question, action, txn=txn)

    # ------------------------------------------------------------------ answers to a waiting question

    def _answer_pending(self, intent, text, now):
        """A Reply when the input answers the waiting question, None when it is about something else."""
        p, kind = self.pending, intent["kind"]
        if kind == "cancel" or (kind == "no" and p.kind != "replace_or_new"):
            self.pending = None
            return Reply("Okay, nothing was changed.", "cancelled")
        if p.kind == "confirm" and kind == "yes":
            self.pending = None
            return self._apply(p.data, now)
        if p.kind == "slot":
            return self._fill_slot(p, intent, text, now)
        if p.kind == "choose" and kind == "choice":
            cands = p.data["candidates"]
            if not 1 <= intent["n"] <= len(cands):
                return Reply(f"Please say a number from 1 to {len(cands)}, or cancel.", "ask_choice")
            self.pending = None
            return self._act_on(self.ledger.get(cands[intent["n"] - 1]), p.data["action"], p.data.get("values"), p.data["text"],
                                now, confirm=True)
        if p.kind == "replace_or_new":
            low = text.lower()
            if kind == "yes" or any(w in low for w in ("change", "replace", "correct", "update", "fix")):
                self.pending = None
                return self._edit({"last": True}, p.data["values"], p.data["text"], now)
            if kind == "no" or any(w in low for w in ("new", "add", "another", "separate")):
                self.pending = None
                return self._create(p.data["creation"], p.data["text"], now)
        return None

    def _fill_slot(self, p, intent, text, now):
        draft, slot = p.data["draft"], p.data["slot"]
        low = text.lower()
        if intent["kind"] in ("query", "delete", "edit", "undo"):
            return None                                   # about something else: not an answer
        if intent["kind"] == "create":
            c = intent["creation"]
            if c.get("category") or c.get("merchant") or self.rules.analyze(text)["type_explicit"]:
                return None                               # a whole new entry, not the missing value
        if slot == "amount":
            amount = self.rules.find_amount(low)
            if amount is None:
                return None if intent["kind"] != "unknown" else Reply("I did not catch an amount. How much was it?", "ask_amount")
            draft["amount"] = amount
        else:
            date = dates.explicit_date(low, now.date(), self.rules.find_date)
            if date is None:
                return None if intent["kind"] != "unknown" else Reply("I did not catch the day. When was it?", "ask_date")
            draft["date_resolved"] = date
        self.pending = None
        return self._create(draft, p.data["text"], now)

    # ------------------------------------------------------------------ create

    def _create(self, creation, text, now, confirmed=False):
        draft = dict(creation)
        if draft.get("amount") is None:
            return self._ask("slot", {"draft": draft, "slot": "amount", "text": text}, "How much was it?", "ask_amount", now)
        try:
            paise = to_paise(draft["amount"])
        except LedgerError:
            return Reply("That amount does not look right, so I did not record it. Please say it again.", "invalid_amount")
        date = draft.get("date_resolved") or dates.parse_date(text.lower(), now.date(), self.rules.find_date)
        if date is None:
            return self._ask("slot", {"draft": draft, "slot": "date", "text": text},
                             "Which day was it? For example: today, yesterday, or 5 November.", "ask_date", now)
        draft["date_resolved"] = date
        values = {"type": draft["type"], "amount_paise": paise, "category": draft.get("category"), "merchant": draft.get("merchant"),
                  "date": date[0], "date_precision": date[1]}
        if not confirmed:
            since = now - dt.timedelta(seconds=self.settings.duplicate_window_s)
            same = self.ledger.find(type=values["type"], amount_paise=paise, category=values["category"], start=date[0], end=date[0],
                                    created_since=since, uncategorised=values["category"] is None)
            same = [t for t in same if t.merchant == values["merchant"]]
            if same:
                return self._ask("confirm", {"action": "create", "values": values, "text": text},
                                 f"You just added the same entry ({self.describe(same[0])}). Add it again?", "confirm_duplicate", now)
            if paise > self.settings.large_amount_paise:
                return self._ask("confirm", {"action": "create", "values": values, "text": text},
                                 f"That is a large amount: {inr(paise)}. Save it?", "confirm_large_amount", now)
        txn = self.ledger.add(now=now, source_text=text, **values)
        self._touch(txn, now)
        return Reply(f"Saved: {self.describe(txn)}.", "created", txn=txn)

    def _touch(self, txn, now):
        self.last_txn_id, self.last_txn_at = txn.id, now

    # ------------------------------------------------------------------ targets

    def _recent(self, now):
        """The entry this conversation just made or changed, if it is still inside the correction window and active."""
        if self.last_txn_id is None or (now - self.last_txn_at).total_seconds() > self.settings.correction_window_s:
            return None
        txn = self.ledger.get(self.last_txn_id)
        return txn if txn.status == "active" else None

    def _resolve(self, target, now):
        """([candidates], was it named by description)."""
        if target.get("last"):
            txn = self._recent(now) or self.ledger.latest()
            return ([txn] if txn else []), False
        f = {}
        if "amount" in target:
            try:
                f["amount_paise"] = to_paise(target["amount"])
            except LedgerError:
                return [], True
        if "category" in target:
            f["category"] = target["category"]
        if "type" in target:
            f["type"] = target["type"]
        if "date" in target:
            d, precision = target["date"]
            f["start"] = d
            f["end"] = d if precision == "day" else (d + dt.timedelta(days=6) if precision == "week" else dates.month_end(d))
        return self.ledger.find(limit=6, **f), True

    def _pick(self, target, action, values, text, now):
        """Resolve a target, then act, ask which one, or report that nothing matches."""
        cands, described = self._resolve(target, now)
        if not cands:
            return Reply("I could not find a matching entry, so nothing was changed.", "no_target")
        if len(cands) > 1:
            shown = cands[:5]
            lines = "; ".join(f"{i}) {self.describe(t)}" for i, t in enumerate(shown, 1))
            return self._ask("choose", {"candidates": [t.id for t in shown], "action": action, "values": values, "text": text},
                             f"I found more than one matching entry: {lines}. Which one? Say the number, or cancel.", "ask_choice", now)
        return self._act_on(cands[0], action, values, text, now, confirm=described)

    # ------------------------------------------------------------------ delete, edit, correction

    def _delete(self, intent, text, now):
        return self._pick(intent["target"], "delete", None, text, now)

    def _changes(self, txn, values):
        """Ledger changes for the stated values, keeping only those that differ from the entry."""
        changes = {}
        if "amount" in values:
            paise = to_paise(values["amount"])
            if paise != txn.amount_paise:
                changes["amount_paise"] = paise
        if "category" in values and values["category"] != txn.category:
            changes["category"] = values["category"]
        if "type" in values and values["type"] != txn.type:
            changes["type"] = values["type"]
        if "date" in values:
            d, precision = values["date"]
            if (d, precision) != (txn.date, txn.date_precision):
                changes["date"], changes["date_precision"] = d, precision
        return changes

    def _edit(self, target, values, text, now):
        if not values:
            return Reply("What should I change: the amount, the category, the date, or whether it was income or an expense? "
                         "Nothing was changed.", "ask_what_to_change")
        if "category_raw" in values:
            return Reply(f"I do not have a category called {values['category_raw']}, so nothing was changed. The categories are: "
                         f"{', '.join(CATEGORIES)}.", "unknown_category")
        return self._pick(target, "update", values, text, now)

    def _correction(self, intent, text, now):
        recent = self._recent(now)
        creation = intent["creation"]
        if recent is None:
            if creation:
                return self._create(creation, text, now)
            return Reply("I do not have a recent entry to correct, so nothing was changed. "
                         "Tell me which entry, for example: change yesterday's grocery expense to 300.", "no_target")
        if creation:
            return self._ask("replace_or_new", {"creation": creation, "values": intent["values"], "text": text},
                             f"Should I change the last entry ({self.describe(recent)}), or add this as a new one? Say change or new.",
                             "ask_replace_or_new", now)
        return self._edit({"last": True}, intent["values"], text, now)

    def _act_on(self, txn, action, values, text, now, confirm):
        """Delete or update one resolved entry, asking first unless it is a direct correction of the entry just made."""
        if action == "delete":
            return self._ask("confirm", {"action": "delete", "txn_id": txn.id, "text": text},
                             f"Delete this entry: {self.describe(txn)}? Say yes or no.", "confirm_delete", now, txn=txn)
        try:
            changes = self._changes(txn, values)
        except LedgerError:
            return Reply("That amount does not look right, so nothing was changed.", "invalid_amount")
        if not changes:
            return Reply(f"That entry already says so: {self.describe(txn)}. Nothing was changed.", "no_change", txn=txn)
        recent = self._recent(now)
        if confirm or recent is None or recent.id != txn.id:
            after = dataclasses.replace(txn, **changes)
            return self._ask("confirm", {"action": "update", "txn_id": txn.id, "changes": changes, "text": text},
                             f"Change {self.describe(txn)} to {self.describe(after)}? Say yes or no.", "confirm_update", now, txn=txn)
        return self._apply({"action": "update", "txn_id": txn.id, "changes": changes, "text": text}, now)

    def _apply(self, op, now):
        """Carry out a confirmed operation. The entry is re-read, so a stale confirmation cannot overwrite a newer state."""
        if op["action"] == "create":
            txn = self.ledger.add(now=now, source_text=op["text"], **op["values"])
            self._touch(txn, now)
            return Reply(f"Saved: {self.describe(txn)}.", "created", txn=txn)
        try:
            before = self.ledger.get(op["txn_id"])
            if op["action"] == "delete":
                self.ledger.delete(before.id, now=now, source_text=op["text"])
                return Reply(f"Deleted: {self.describe(before)}. Say undo to bring it back.", "deleted", txn=before)
            after = self.ledger.update(before.id, op["changes"], now=now, source_text=op["text"])
        except LedgerError as e:
            return Reply(f"I could not do that ({e}), so nothing was changed.", "failed")
        self._touch(after, now)
        return Reply(f"Changed {self.describe(before)} to {self.describe(after)}.", "updated", txn=after)

    # ------------------------------------------------------------------ undo and cancel

    def _undo(self, now):
        ev = self.ledger.last_event(since=self.started_at)
        if ev is None:
            return Reply("There is nothing to undo in this conversation.", "nothing_to_undo")
        try:
            op, txn = self.ledger.undo(ev["id"], now=now)
        except LedgerError as e:
            return Reply(f"I could not undo that ({e}).", "failed")
        done = {"create": "Removed", "update": "Restored", "delete": "Brought back", "restore": "Removed again"}[op]
        return Reply(f"{done}: {self.describe(txn)}.", "undone", txn=txn)

    def _cancel_recent(self, now):
        """"Cancel that" / "don't save this" with no question waiting: take back what this conversation just did to its latest
        entry (creating it or changing it), while that entry is still inside the correction window."""
        ev = self.ledger.last_event(since=self.started_at)
        recent = self._recent(now)
        if recent is None or ev is None or ev["op"] not in ("create", "update") or ev["txn_id"] != recent.id:
            return Reply("There is nothing to cancel.", "nothing_to_cancel")
        return self._undo(now)

    # ------------------------------------------------------------------ questions (every figure comes from the ledger)

    def _query(self, q, now):
        start, end, label = q["period"] or (None, None, "so far")
        f = {"start": start, "end": end, "category": q["category"]}
        what = f" on {q['category']}" if q["category"] else ""
        if q["query"] == "net":
            income, _ = self.ledger.total(type="income", start=start, end=end)
            expense, _ = self.ledger.total(type="expense", start=start, end=end)
            net = income - expense
            word = "more than you received" if net < 0 else "left over"
            return Reply(f"Income {inr(income)} and expenses {inr(expense)} {label}: {inr(abs(net))} {word}.", "answer",
                         data={"query": "net", "income_paise": income, "expense_paise": expense, "net_paise": net})
        if q["query"] == "top_category":
            rows = self.ledger.by_category(type=q["type"], start=start, end=end)
            if not rows:
                return Reply(f"I have no {q['type']} entries {label}.", "answer", data={"query": "top_category", "rows": []})
            name, paise, n = rows[0]
            total = sum(r[1] for r in rows)
            return Reply(f"Your biggest {q['type']} category {label} is {name or 'uncategorised'}: {inr(paise)} of {inr(total)}.",
                         "answer", data={"query": "top_category", "rows": rows, "total_paise": total})
        noun = {"expense": "expenses", "income": "income", None: "entries"}[q["type"]]
        if q["query"] == "list":
            txns = self.ledger.find(limit=self.settings.list_limit + 1, type=q["type"], **f)
            if not txns:
                return Reply(f"I have no {noun}{what} recorded {label}.", "answer", data={"query": "list", "ids": []})
            more = len(txns) > self.settings.list_limit
            txns = txns[:self.settings.list_limit]
            body = "; ".join(self.describe(t) for t in txns)
            head = f"Your latest {len(txns)} {noun}{what} {label}" if more else f"Your {noun}{what} {label}"
            return Reply(f"{head}: {body}.", "answer", data={"query": "list", "ids": [t.id for t in txns]})
        paise, n = self.ledger.total(type=q["type"], **f)
        data = {"query": q["query"], "total_paise": paise, "count": n, "type": q["type"], "category": q["category"],
                "start": start, "end": end}
        if n == 0:
            return Reply(f"I have no {noun}{what} recorded {label}.", "answer", data=data)
        entries = "1 entry" if n == 1 else f"{n} entries"
        if q["query"] == "count":
            return Reply(f"You have {entries}{what} {label}, {inr(paise)} in total.", "answer", data=data)
        verb = {"expense": "spent", "income": "received", None: "recorded"}[q["type"]]
        return Reply(f"You {verb} {inr(paise)}{what} {label} ({entries}).", "answer", data=data)
