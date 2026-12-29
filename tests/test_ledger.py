import datetime as dt
import json

import pytest

from fintalk.ledger import Ledger, LedgerError, to_paise

NOW = dt.datetime(2026, 11, 13, 10, 0, 0)
DAY = dt.date(2026, 11, 13)


def add(ledger, amount=200, **kw):
    kw.setdefault("type", "expense")
    kw.setdefault("date", DAY)
    return ledger.add(amount_paise=to_paise(amount), now=NOW, **kw)


@pytest.mark.parametrize("value, paise", [(200, 20000), (199.99, 19999), ("82.5", 8250), (0.01, 1), (150000, 15000000)])
def test_to_paise_is_exact(value, paise):
    assert to_paise(value) == paise


@pytest.mark.parametrize("bad", [0, -5, None, True, "abc", float("nan"), float("inf"), 1.005, ""])
def test_to_paise_rejects_invalid_amounts(bad):
    with pytest.raises(LedgerError):
        to_paise(bad)


def test_add_and_read_back(ledger):
    t = add(ledger, 200, category="groceries", merchant="Big Bazaar", source_text="spent 200")
    assert (t.type, t.amount_paise, t.category, t.merchant, t.date, t.status) == ("expense", 20000, "groceries", "Big Bazaar", DAY, "active")
    assert ledger.get(t.id) == t


@pytest.mark.parametrize("kw", [{"type": "gift"}, {"amount_paise": 0}, {"amount_paise": -1}, {"amount_paise": 10.5},
                                {"date": "2026-11-13"}, {"date_precision": "year"}, {"category": "  "}])
def test_add_rejects_invalid_rows_and_writes_nothing(ledger, kw):
    values = {"type": "expense", "amount_paise": 100, "date": DAY, "now": NOW, **kw}
    with pytest.raises(LedgerError):
        ledger.add(**values)
    assert ledger.total() == (0, 0)
    assert ledger.last_event() is None


def test_all_four_transaction_types_are_storable(ledger):
    for t in ("expense", "income", "transfer", "savings"):
        add(ledger, 100, type=t)
    assert ledger.total() == (40000, 4)
    assert ledger.total(type="savings") == (10000, 1)


def test_update_changes_only_named_fields_and_logs_before_and_after(ledger):
    t = add(ledger, 200, category="groceries")
    after = ledger.update(t.id, {"amount_paise": 25000}, now=NOW)
    assert (after.amount_paise, after.category) == (25000, "groceries")
    ev = ledger.last_event()
    assert ev["op"] == "update"
    assert json.loads(ev["before"])["amount_paise"] == 20000 and json.loads(ev["after"])["amount_paise"] == 25000


def test_update_refuses_unknown_fields_invalid_values_and_deleted_rows(ledger):
    t = add(ledger)
    with pytest.raises(LedgerError):
        ledger.update(t.id, {"status": "deleted"}, now=NOW)
    with pytest.raises(LedgerError):
        ledger.update(t.id, {"amount_paise": 0}, now=NOW)
    ledger.delete(t.id, now=NOW)
    with pytest.raises(LedgerError):
        ledger.update(t.id, {"amount_paise": 500}, now=NOW)
    assert ledger.get(t.id).amount_paise == 20000


def test_delete_is_soft_and_restorable(ledger):
    t = add(ledger)
    ledger.delete(t.id, now=NOW)
    assert ledger.get(t.id).status == "deleted"
    assert ledger.total() == (0, 0) and ledger.find() == []
    with pytest.raises(LedgerError):
        ledger.delete(t.id, now=NOW)
    ledger.restore(t.id, now=NOW)
    assert ledger.total() == (20000, 1)


def test_undo_reverses_create_update_and_delete(ledger):
    t = add(ledger, 200)
    ledger.update(t.id, {"amount_paise": 30000}, now=NOW)
    ledger.delete(t.id, now=NOW)
    assert ledger.undo(ledger.last_event()["id"], now=NOW)[0] == "delete"
    assert ledger.get(t.id).status == "active"
    ledger.undo(ledger.last_event()["id"], now=NOW)
    assert ledger.get(t.id).amount_paise == 20000
    ledger.undo(ledger.last_event()["id"], now=NOW)
    assert ledger.get(t.id).status == "deleted"
    assert ledger.last_event() is None


def test_undo_refuses_an_event_that_is_not_the_rows_latest_change(ledger):
    t = add(ledger, 200)
    create_event = ledger.last_event()["id"]
    ledger.update(t.id, {"amount_paise": 30000}, now=NOW)
    with pytest.raises(LedgerError):
        ledger.undo(create_event, now=NOW)
    assert ledger.get(t.id).amount_paise == 30000


def test_totals_and_filters(ledger):
    add(ledger, 200, category="groceries", date=dt.date(2026, 11, 13))
    add(ledger, 300, category="food", date=dt.date(2026, 11, 12))
    add(ledger, 50, category="food", date=dt.date(2026, 10, 30))
    add(ledger, 5000, type="income", category="salary", date=dt.date(2026, 11, 1))
    assert ledger.total(type="expense") == (55000, 3)
    assert ledger.total(type="expense", start=dt.date(2026, 11, 1), end=dt.date(2026, 11, 30)) == (50000, 2)
    assert ledger.total(type="expense", category="food") == (35000, 2)
    assert ledger.by_category(type="expense") == [("food", 35000, 2), ("groceries", 20000, 1)]
    assert [t.amount_paise for t in ledger.find(type="expense")] == [20000, 30000, 5000]
    assert ledger.latest().type == "income"


def test_the_ledger_persists_on_disk(tmp_path):
    path = str(tmp_path / "ledger.db")
    first = Ledger(path)
    add(first, 200)
    first.close()
    assert Ledger(path).total() == (20000, 1)
