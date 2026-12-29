"""The whole application, seen as an extractor, so the benchmark's evaluator can score it end to end on single utterances.

    python evaluate.py --split dev2 --extractor app_adapter:extract
    python compare.py  --split dev2 --baseline rules_v12:extract --candidate app_adapter:extract

Each utterance goes to a fresh conversation with an empty in-memory ledger. If the application saves an entry, or stops to ask
for the missing amount or date or for a confirmation before saving, the answer is the entry it was building; otherwise
"not a transaction". This measures what the routing layer in src/fintalk (questions, commands and corrections are recognised
before a new entry can be made) adds to or takes from the bare rules. Development sets only unless run through --final.
"""
import datetime as dt
import os
import sys

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")))
from fintalk import Ledger, Session, understand  # noqa: E402
from fintalk.nlu import load_rules  # noqa: E402

DATA_DEPENDENCIES = []
NOW = dt.datetime(2026, 11, 13, 10, 0, 0)
BUILDING = ("created", "ask_amount", "ask_date", "confirm_large_amount", "confirm_duplicate")
_rules = load_rules()


def extract(utterance):
    intent = understand.understand(utterance, NOW.date(), _rules)
    reply = Session(Ledger(), clock=lambda: NOW, rules=_rules).handle(utterance)
    creation = intent.get("creation")
    if reply.action in BUILDING and creation:
        return {"is_transaction": True, "type": creation["type"], "amount": creation["amount"], "category": creation["category"],
                "date": creation["date"], "merchant": creation["merchant"]}
    return {"is_transaction": False}


if __name__ == "__main__":
    import json
    for line in sys.argv[1:]:
        print(line, "->", json.dumps(extract(line), ensure_ascii=False))
