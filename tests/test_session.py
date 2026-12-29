"""End-to-end conversations against an in-memory ledger: what is said, what is stored, what is asked."""
import datetime as dt

import pytest

from fintalk.session import inr

D = dt.date


def active(ledger):
    return ledger.find()


# ------------------------------------------------------------------ creation

def test_expense_from_the_brief(say, ledger):
    r = say("I spent 200 rupees on groceries.")
    assert r.action == "created"
    assert (r.txn.type, r.txn.amount_paise, r.txn.category, r.txn.date) == ("expense", 20000, "groceries", D(2026, 11, 13))
    assert ledger.total() == (20000, 1)


def test_income_from_the_brief(say):
    r = say("I received 5000 rupees from my client.")
    assert (r.action, r.txn.type, r.txn.amount_paise) == ("created", "income", 500000)


def test_spelled_amount_and_relative_date(say):
    r = say("Spent two hundred and fifty rupees on groceries yesterday.")
    assert (r.txn.amount_paise, r.txn.category, r.txn.date, r.txn.date_precision) == (25000, "groceries", D(2026, 11, 12), "day")


def test_period_dates_are_stored_with_their_precision(say):
    r = say("I paid 600 for a haircut last week.")
    assert (r.txn.date, r.txn.date_precision) == (D(2026, 11, 2), "week")
    assert "last week" in r.text


@pytest.mark.parametrize("text", [
    "I walked 5000 steps today.",
    "I will spend 500 on groceries tomorrow.",
    "I haven't paid the electricity bill yet.",
    "My brother bought a new phone for 15000.",
    "I usually spend a lot on transport.",
    "hello there",
    "",
])
def test_non_events_record_nothing(say, ledger, text):
    assert say(text).action == "not_understood"
    assert ledger.total() == (0, 0) and ledger.last_event() is None


def test_missing_amount_is_asked_for_not_guessed(say, ledger):
    assert say("I spent on lunch").action == "ask_amount"
    assert ledger.total() == (0, 0)
    r = say("120")
    assert (r.action, r.txn.amount_paise, r.txn.category) == ("created", 12000, "food")


def test_a_new_entry_while_an_amount_is_awaited_is_not_swallowed_as_the_answer(say, ledger):
    say("I spent on lunch")
    r = say("I paid 80 for the auto")
    assert (r.action, r.txn.amount_paise, r.txn.category) == ("created", 8000, "transport")
    assert ledger.total() == (8000, 1)                      # the lunch draft was dropped, not saved with 80


def test_unresolvable_date_is_asked_for(say, ledger):
    assert say("I spent 300 on groceries this week").action == "ask_date"
    assert ledger.total() == (0, 0)
    r = say("yesterday")
    assert (r.action, r.txn.date) == ("created", D(2026, 11, 12))


def test_duplicate_entry_is_confirmed_first(say, ledger):
    say("I spent 200 on groceries")
    assert say("I spent 200 on groceries").action == "confirm_duplicate"
    assert ledger.total() == (20000, 1)
    assert say("yes").action == "created"
    assert ledger.total() == (40000, 2)


def test_duplicate_declined(say, ledger):
    say("I spent 200 on groceries")
    say("I spent 200 on groceries")
    assert say("no").action == "cancelled"
    assert ledger.total() == (20000, 1)


def test_same_entry_after_the_duplicate_window_is_saved_directly(say, ledger, clock):
    say("I spent 200 on groceries")
    clock.advance(600)
    assert say("I spent 200 on groceries").action == "created"


def test_large_amount_is_confirmed_first(say, ledger):
    assert say("I paid 25 lakh rupees for a flat").action == "confirm_large_amount"
    assert ledger.total() == (0, 0)
    assert say("yes").action == "created"
    assert ledger.total() == (25_00_000 * 100, 1)


# ------------------------------------------------------------------ corrections of the entry just made

def test_amount_category_and_date_corrections_from_the_brief(say, ledger):
    first = say("I spent 200 rupees on groceries.").txn
    r = say("No, it was 250.")
    assert (r.action, r.txn.id, r.txn.amount_paise) == ("updated", first.id, 25000)
    r = say("Actually, that was transport.")
    assert (r.action, r.txn.category) == ("updated", "transport")
    r = say("I meant yesterday, not today.")
    assert (r.action, r.txn.date) == ("updated", D(2026, 11, 12))
    r = say("Change the amount to 300.")
    assert (r.action, r.txn.amount_paise) == ("updated", 30000)
    assert ledger.total() == (30000, 1)                     # one entry throughout: no duplicate was created


def test_negated_value_is_not_taken_as_the_new_value(say):
    say("I spent 200 on groceries")
    assert say("it was 250, not 200").txn.amount_paise == 25000


def test_correction_with_no_change_changes_nothing(say, ledger):
    say("I spent 200 on groceries")
    assert say("no, it was 200").action == "no_change"
    assert ledger.last_event()["op"] == "create"


def test_correction_without_any_entry_is_refused(say, ledger):
    assert say("No, it was 250.").action == "no_target"
    assert ledger.total() == (0, 0)


def test_correction_after_the_window_needs_confirmation(say, ledger, clock):
    say("I spent 200 on groceries")
    clock.advance(3600)
    assert say("No, it was 250.").action == "no_target"
    assert say("Change the amount to 250.").action == "confirm_update"
    assert ledger.total() == (20000, 1)
    assert say("yes").action == "updated"
    assert ledger.total() == (25000, 1)


def test_vague_correction_asks_what_to_change(say, ledger):
    say("I spent 200 on groceries")
    assert say("no, that's wrong").action == "ask_what_to_change"
    assert ledger.total() == (20000, 1)


def test_correction_that_could_be_a_new_entry_is_asked_about(say, ledger):
    say("I spent 200 on groceries")
    assert say("Actually I spent 300 on lunch").action == "ask_replace_or_new"
    assert ledger.total() == (20000, 1)
    r = say("new")
    assert (r.action, r.txn.category) == ("created", "food")
    assert ledger.total() == (50000, 2)


def test_replace_choice_changes_the_last_entry(say, ledger):
    say("I spent 200 on groceries")
    say("Actually I spent 300 on lunch")
    r = say("change it")
    assert (r.action, r.txn.amount_paise, r.txn.category) == ("updated", 30000, "food")
    assert ledger.total() == (30000, 1)


# ------------------------------------------------------------------ delete, cancel, undo

def test_delete_needs_an_explicit_yes(say, ledger):
    say("I spent 200 on groceries")
    r = say("Delete the previous transaction.")
    assert r.action == "confirm_delete" and "₹200" in r.text
    assert ledger.total() == (20000, 1)
    assert say("yes").action == "deleted"
    assert ledger.total() == (0, 0)


def test_delete_declined_keeps_the_entry(say, ledger):
    say("I spent 200 on groceries")
    say("Delete the last transaction.")
    assert say("no").action == "cancelled"
    assert ledger.total() == (20000, 1)


def test_anything_but_yes_does_not_delete(say, ledger):
    say("I spent 200 on groceries")
    say("Delete the last transaction.")
    r = say("How much did I spend today?")
    assert r.action == "answer" and r.text.startswith("Okay, I have left that as it was.")
    assert say("yes").action == "nothing_pending"
    assert ledger.total() == (20000, 1)


def test_confirmation_expires(say, ledger, clock):
    say("I spent 200 on groceries")
    say("Delete the last transaction.")
    clock.advance(300)
    assert say("yes").action == "expired"
    assert ledger.total() == (20000, 1)


def test_delete_by_description(say, ledger):
    say("I spent 500 on groceries yesterday")
    say("I paid 80 for the auto")
    r = say("Please delete my 500 grocery expense from yesterday.")
    assert (r.action, r.txn.amount_paise) == ("confirm_delete", 50000)
    say("yes")
    assert [t.amount_paise for t in active(ledger)] == [8000]


def test_ambiguous_target_is_asked_about_and_only_the_chosen_entry_is_deleted(say, ledger):
    a = say("I spent 300 on groceries").txn
    b = say("I paid 300 for lunch").txn
    r = say("Delete my 300 expense")
    assert r.action == "ask_choice"
    assert ledger.total() == (60000, 2)
    r = say("2")
    assert r.action == "confirm_delete" and r.txn.id in (a.id, b.id)
    chosen = r.txn.id
    assert say("yes").action == "deleted"
    assert [t.id for t in active(ledger)] == [({a.id, b.id} - {chosen}).pop()]


def test_delete_with_no_match_changes_nothing(say, ledger):
    say("I spent 200 on groceries")
    assert say("Delete my 999 expense").action == "no_target"
    assert ledger.total() == (20000, 1)


def test_delete_with_nothing_stored(say):
    assert say("Delete the last transaction.").action == "no_target"


def test_cancel_takes_back_the_entry_just_made(say, ledger):
    say("I spent 200 on groceries")
    assert say("Cancel that.").action == "undone"
    assert ledger.total() == (0, 0)
    assert say("Cancel that.").action == "nothing_to_cancel"


def test_dont_save_this_takes_back_the_entry_just_made(say, ledger):
    say("I spent 200 on groceries")
    assert say("don't save this").action == "undone"
    assert ledger.total() == (0, 0)


def test_undo_walks_back_delete_then_edit_then_create(say, ledger):
    say("I spent 200 on groceries")
    say("No, it was 250.")
    say("Delete the last transaction.")
    say("yes")
    assert say("undo").action == "undone" and ledger.total() == (25000, 1)
    assert say("undo").action == "undone" and ledger.total() == (20000, 1)
    assert say("undo").action == "undone" and ledger.total() == (0, 0)
    assert say("undo").action == "nothing_to_undo"


def test_undo_does_not_reach_entries_from_before_this_conversation(ledger, clock, say):
    from fintalk.ledger import to_paise
    ledger.add(type="expense", amount_paise=to_paise(999), date=D(2026, 11, 1), now=clock() - dt.timedelta(days=3))
    assert say("undo").action == "nothing_to_undo"
    assert ledger.total() == (99900, 1)


def test_editing_an_older_entry_by_description_needs_confirmation(say, ledger, clock):
    say("I spent 500 on groceries yesterday")
    say("I paid 80 for the auto")
    r = say("Change yesterday's grocery expense to 600")
    assert r.action == "confirm_update"
    assert say("yes").txn.amount_paise == 60000
    assert ledger.total() == (68000, 2)


# ------------------------------------------------------------------ questions: every figure equals the ledger's

@pytest.fixture
def filled(say, clock):
    for text in ["I spent 200 on groceries", "I paid 80 for the auto yesterday", "Paid 1200 for the electricity bill last week",
                 "I spent 450 on dinner last month", "I received 5000 rupees from my client", "I spent 150 on vegetables yesterday"]:
        assert say(text).action == "created", text
    return say


def test_total_today(filled):
    r = filled("How much did I spend today?")
    assert (r.action, r.data["total_paise"], r.data["count"]) == ("answer", 20000, 1)
    assert "₹200" in r.text


def test_total_by_period_and_category(filled, ledger):
    assert filled("How much did I spend this week?").data["total_paise"] == 43000
    assert filled("Show how much I spent last week").data["total_paise"] == 120000
    assert filled("What is my monthly spending?").data["total_paise"] == 163000
    assert filled("How much did I spend last month?").data["total_paise"] == 45000
    assert filled("How much did I spend on groceries this month?").data["total_paise"] == 35000
    r = filled("How much did I spend?")
    assert r.data["total_paise"] == ledger.total(type="expense")[0] == 208000


def test_income_total(filled):
    assert filled("How much did I earn this month?").data["total_paise"] == 500000


def test_list_from_the_brief(filled):
    r = filled("Show my expenses from last week.")
    assert r.data["query"] == "list" and len(r.data["ids"]) == 1 and "₹1,200" in r.text


def test_history_lists_all_types(filled):
    assert len(filled("Show my transaction history").data["ids"]) == 6


def test_top_category(filled):
    r = filled("What did I spend the most on this month?")
    assert r.data["rows"][0][:2] == ("utilities", 120000)


def test_net(filled):
    r = filled("What is my balance this month?")
    assert (r.data["income_paise"], r.data["expense_paise"], r.data["net_paise"]) == (500000, 163000, 337000)


def test_empty_period_says_so_instead_of_inventing(say):
    r = say("How much did I spend last month?")
    assert r.data["total_paise"] == 0 and "no expenses" in r.text


def test_questions_never_write(filled, ledger):
    before = ledger.last_event()["id"]
    for q in ["How much did I spend today?", "Show my expenses from last week.", "What is my balance?", "How many expenses do I have?"]:
        assert filled(q).action == "answer"
    assert ledger.last_event()["id"] == before


@pytest.mark.parametrize("paise, text", [(100, "₹1"), (20000, "₹200"), (123456, "₹1,234.56"), (10000000, "₹1,00,000"),
                                         (1234567800, "₹1,23,45,678"), (5, "₹0.05")])
def test_indian_currency_format(paise, text):
    assert inr(paise) == text


# ------------------------------------------------------------------ further corrections and known extractor gaps

def test_set_it_as_a_category(say):
    say("I spent 200 on groceries")
    r = say("Set it as transport")
    assert (r.action, r.txn.category) == ("updated", "transport")


def test_type_can_be_corrected(say, ledger):
    first = say("I spent 2000 on a gift").txn
    r = say("No, that was income")
    assert (r.action, r.txn.id, r.txn.type) == ("updated", first.id, "income")
    assert ledger.total(type="income") == (200000, 1) and ledger.total(type="expense") == (0, 0)


def test_every_saved_entry_is_read_back_in_full(say):
    r = say("I paid 380 for dinner at Swiggy yesterday")
    for part in ("expense", "₹380", "food", "Swiggy", "yesterday"):
        assert part in r.text


@pytest.mark.xfail(strict=True, reason="known gap of the frozen v1.2 rules: money 'got from' a relative is read as an expense. "
                                       "v1.2 stays frozen until the held-out run; repair belongs to the next rules version.")
def test_known_gap_gift_received_from_a_relative_is_income(say):
    assert say("I got 2000 from dad for my birthday").txn.type == "income"


# ------------------------------------------------------------------ explicit commands and descriptions (from the v1 correction data)

def test_explicit_add_command(say):
    r = say("add expense 2000 dinner")
    assert (r.action, r.txn.type, r.txn.amount_paise, r.txn.category) == ("created", "expense", 200000, "food")


def test_amount_and_category_corrected_together(say, ledger):
    say("I spent 200 on groceries")
    r = say("it should be 1500 under transport")
    assert (r.action, r.txn.amount_paise, r.txn.category) == ("updated", 150000, "transport")
    assert ledger.total() == (150000, 1)


def test_set_it_to_does_not_create_a_second_entry(say, ledger):
    say("I spent 200 on groceries")
    r = say("set it to 1500 for dinner under food")
    assert (r.action, r.txn.amount_paise, r.txn.category) == ("updated", 150000, "food")
    assert ledger.total() == (150000, 1)


def test_unknown_category_name_is_refused_whole(say, ledger):
    say("I spent 200 on groceries")
    assert say("make it 50 and Savings").action == "unknown_category"
    assert ledger.total() == (20000, 1)                      # the amount was not changed either


def test_i_said_but_it_was(say):
    say("I spent 50 on tea")
    assert say("I said 50 but it was 2000").txn.amount_paise == 200000


def test_a_described_date_that_matches_nothing_never_falls_back_to_the_latest_entry(say, ledger):
    say("I spent 200 on groceries")
    assert say("delete my expense from march 2025").action == "no_target"
    assert ledger.total() == (20000, 1)


def test_remove_this_takes_back_the_entry_just_made(say, ledger):
    say("I spent 200 on groceries")
    assert say("remove this expense").action == "undone"
    assert ledger.total() == (0, 0)


def test_clear_my_last_transaction_asks_first(say, ledger):
    say("I spent 200 on groceries")
    assert say("clear my last transaction").action == "confirm_delete"
    assert ledger.total() == (20000, 1)


@pytest.mark.parametrize("text", ["ignore that entry", "stop saving this", "forget this transaction", "skip this transaction"])
def test_more_ways_to_take_back_the_entry_just_made(say, ledger, text):
    say("I spent 200 on groceries")
    assert say(text).action == "undone"
    assert ledger.total() == (0, 0)


def test_make_it_an_unknown_category_is_refused(say, ledger):
    say("I spent 200 on groceries")
    assert say("make it Savings").action == "unknown_category"
    assert ledger.find()[0].category == "groceries"


# ------------------------------------------------------------------ narration that only sounds like a command

def test_a_self_corrected_entry_is_one_new_entry_not_a_command(say, ledger):
    r = say("Paid 80 for the auto yesterday, oh actually make that 100.")
    assert (r.action, r.txn.amount_paise, r.txn.category, r.txn.date) == ("created", 10000, "transport", D(2026, 11, 12))
    assert ledger.total() == (10000, 1)


def test_a_delete_word_inside_a_story_is_not_a_delete_command(say, ledger):
    say("I spent 200 on groceries")
    r = say("I bought a phone cover for 450. Old one was fully cracked, my son dropped it and I had to remove it.")
    # The frozen v1.2 extractor rejects this sentence because of "remove" (a known miss), so nothing is saved; what matters
    # here is that the earlier entry is neither changed nor queued for deletion.
    assert r.action in ("created", "not_understood")
    assert ledger.total(category="groceries") == (20000, 1) and ledger.last_event()["op"] == "create"


def test_a_change_word_inside_a_story_does_not_edit_the_previous_entry(say, ledger):
    say("I spent 200 on groceries")
    r = say("We had to change our plan and the taxi was 900")
    assert r.action in ("created", "not_understood")
    assert ledger.total(category="groceries") == (20000, 1)


@pytest.mark.parametrize("text", ["Delete the last transaction", "please delete my last expense", "No wait, remove the last entry",
                                  "Can you delete that last one", "I want to delete the previous payment"])
def test_delete_commands_in_their_usual_forms_still_ask(say, ledger, text):
    say("I spent 200 on groceries")
    assert say(text).action == "confirm_delete"
    assert ledger.total() == (20000, 1)
