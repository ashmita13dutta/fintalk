# FinTalk architecture

What is actually in the repository, as of 2026-11-13. Every part carries one status label:
**Implemented** (in code and covered by tests), **Experimental** (being evaluated, not adopted), **Planned** (not built).

## The pipeline, stage by stage

| # | Stage | Status | Where |
|---|---|---|---|
| 1 | Speech to text | **Partially implemented** (2026-12-05): the web page can record and transcribe English with a local Whisper model; the text is shown for checking before it is sent. Accuracy through this path has not been measured | `src/fintalk/speech.py` |
| 2 | Language identification, code-mixing, transliteration | **Planned**. Hindi, Bengali and Hinglish are out of scope of every benchmark so far (flagged examples only) | - |
| 3 | Text normalisation | **Implemented** inside the extractor (spoken and Indian-style amounts, lakh, `k`, `₹`/`Rs`) | `research/nlu_baseline/rules_v12.py` |
| 4 | Deciding what an utterance is (new entry, question, change, delete, cancel, undo, answer, nothing) | **Implemented**, deterministic | `src/fintalk/understand.py` |
| 5 | Extracting a new entry (type, amount, category, date, merchant) | **Implemented**: rule extractor v1.2, adopted 2026-11-13 after the held-out comparison (`docs/experiments.md`, EXP-10). English only; it missed 8 of 30 events on the blind set | `src/fintalk/nlu.py` loads it |
| 6 | Dates and periods on the calendar | **Implemented** | `src/fintalk/dates.py` |
| 7 | Conversation: context, clarification, confirmation, expiry, undo | **Implemented** | `src/fintalk/session.py` |
| 8 | Storage and all arithmetic | **Implemented** (SQLite) | `src/fintalk/ledger.py` |
| 9 | Replies | **Implemented** as fixed templates filled from the ledger. No language model writes replies | `src/fintalk/session.py` |
| 10 | Local language model | **Not adopted**. Tried as a scorer on top of the rules (candidate C3, Qwen2.5); it changed no held-out outcome (EXP-10). It is not part of the app | `research/nlu_baseline/c3_llm.py` |
| 11 | Web page and local HTTP API | **Implemented** (2026-12-05): conversation, totals and recent entries; listens on 127.0.0.1 only, no accounts. API covered by tests; the page was checked by hand | `src/fintalk/web.py`, `web/` |
| 12 | Text to speech | **Planned** | - |

English only. Transaction types `transfer` and `savings` can be stored, but nothing recognises them in speech yet (**Planned**).

## How one utterance flows

```
text ──► understand.understand()            one intent, no state, no side effects
            │   yes / no / choice / cancel / undo
            │   query        (period, type, category, kind of answer)
            │   delete, edit (which entry, new values)
            │   correction   ("no, it was 250": refers to the entry just made)
            │   create       (the extractor's fields)        unknown (nothing recorded)
            ▼
        session.Session.handle()               knows the conversation: the entry just made, the question that is waiting
            │   asks, confirms, or acts
            ▼
        ledger.Ledger                          one SQLite file; every change + its before/after row in one DB transaction
```

`Session.handle(text)` returns a `Reply` with `text` (what to say) and `action` (a stable code such as `created`,
`ask_amount`, `confirm_delete`, `updated`, `answer`, `expired`, `not_understood`). Tests and any future API read `action`.

## Safety policy (all in `session.py`)

- A new entry needs a stated amount. A missing amount, or a date the calendar module cannot place, is **asked for**, not guessed.
- Every saved entry is read back in full (type, amount, category, merchant, date).
- The entry just made in this conversation can be corrected directly for a short window; the reply shows old and new, and
  `undo` reverses it. Changing any other entry, and **every delete**, needs an explicit yes.
- A waiting question expires. A late "yes" changes nothing. Any input that is not an answer drops the waiting request without
  changing anything, then is handled normally.
- An identical entry made moments ago, and an amount above 10 lakh rupees, are confirmed before saving.
- A correction with nothing to refer to is refused; a description that matches several entries is asked about; a description
  that matches none never falls back to "the latest entry".
- An utterance that could be either a correction or a new entry ("Actually I spent 300 on lunch") is asked about.
- A category the app does not have is refused whole, with the list of categories; no partial change is applied.
- Deletes are soft. `events` is an append-only log of every change with the row before and after.

The three time limits (waiting question 60 s, correction window 300 s, duplicate window 120 s) and the amount limit are
**placeholders**, not tuned values. Choosing them is one of the open research questions.

## Data

`transactions`: `id`, `type` (expense, income, transfer, savings), `amount_paise` (integer, > 0), `category`, `merchant`,
`date`, `date_precision` (day, week, month), `source_text`, `status` (active, deleted), `created_at`, `updated_at`.
`events`: `id`, `at`, `op` (create, update, delete, restore), `txn_id`, `before`, `after`, `source_text`, `undone`.

- Amounts are integer paise end to end. Sums are computed in SQL over active rows only.
- "Last week", "last month" and "in March" are stored on the first day of that period with the matching `date_precision`, so
  a question about that period includes them and no day is invented. Weeks start on Monday. A month or day without a year is
  its most recent occurrence that is not in the future.
- Categories are the benchmark's closed placeholder list: groceries, transport, food, shopping, utilities, entertainment,
  other, plus salary for income. It is not a final taxonomy.
- The ledger file stays on this computer and stores what the user said (`source_text`). There is no encryption and no
  account system yet.

## Questions the app answers

Totals ("How much did I spend today / this week / last month / in March / on groceries?"), lists and history, the largest
category, counts, and income minus expenses for a period. With no period named, the answer covers everything recorded and
says "so far". An empty result is reported as empty.

## Running it

```
python run_fintalk.py                                   # interactive
python run_fintalk.py --db :memory: "I spent 200 rupees on groceries" "How much did I spend today?"
python -m pytest                                        # the test suite (tests/)
```

The web page (`web/`, React and Vite) is built once and then served by Python:

```n
cd web && npm install && npm run build && cd ..
pip install "faster-whisper==1.2.1" "av<17"     # optional, for the microphone
python run_web.py                                   # http://127.0.0.1:8765  (--db :memory: for a demonstration)
```

The microphone also needs a Whisper model (`base` by default) already in the local cache; nothing is downloaded at run time.

No third-party package is needed to run the core (Python 3.10+ standard library). The tests need `pytest`.

## Known limitations

- The extractor is a hand-written English rule set. Known wrong output: "I got 2000 from dad for my birthday" is saved as an
  expense (kept as an expected-failure test; v1.2 is frozen until its held-out run).
- "Cancel that" after a change undoes that change; after a question it does nothing.
- One user, one conversation at a time, no concurrency control beyond SQLite's own.
- Nothing here has been tried with real speech or real users.
