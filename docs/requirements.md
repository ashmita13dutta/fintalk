# Requirements

What FinTalk should do. Whether each part exists yet is tracked in [architecture.md](architecture.md), not here.

## Who it is for

People who would rather speak than fill in forms: elderly users, rural users, people new to finance apps, small business
owners. The aim is less effort per entry, not a general chatbot.

## Principles

1. **Finance first.** Recording, asking, correcting. Nothing outside that without a decision in `decisions.md`.
2. **No invented numbers.** Every amount, total and date in a reply comes from the stored ledger or from what the user said.
   A language model may never create, change or delete an entry by itself.
3. **Ask, do not guess.** A missing amount, an unclear date, an unclear target or an ambiguous correction leads to a question.
4. **Nothing destructive without a yes.** Deletes and changes to older entries are confirmed; everything can be undone.
5. **Local by default.** Financial data stays on the user's device unless the user decides otherwise.
6. **Claims need measurements.** No accuracy, language-support or real-time claim without a recorded experiment.

## Scope

| Area | Required |
|---|---|
| Record | Expense, income, transfer, savings; amount, category, merchant or person, date; payment method only if spoken |
| Ask | Today, this week, this month, a named period; by category; history; largest category; income against expenses |
| Correct | Amount, category, date, type; cancel the entry just made; delete an entry; undo |
| Converse | Natural phrasing, follow-up corrections that refer to the last entry, clarification, confirmation |
| Voice | Speech in, optional speech out |
| Languages | English, then Hindi, then Bengali, then Hinglish and other code-mixed speech; adding one must not need a rewrite |

## Out of scope unless decided otherwise

Recurring payments, UPI or bank imports, several currencies, shared accounts, investment advice, general knowledge chat.

## Still open

- Category taxonomy (the current list is a placeholder) and whether a well-known merchant may set the category.
- Shared bills: whose amount is recorded.
- How long a question waits, and how long the last entry can be corrected without a confirmation.
- Which speech recogniser, and whether any audio may leave the device.
- One user per device, or accounts.
