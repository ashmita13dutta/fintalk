"""FinTalk core: a deterministic personal-finance engine driven by natural-language text.

    from fintalk import Session, Ledger
    session = Session(Ledger("fintalk.db"))
    print(session.handle("I spent 200 rupees on groceries").text)

Every number the engine reports is computed from the ledger; nothing is generated.
"""
from .ledger import Ledger, Transaction
from .session import Reply, Session, Settings

__all__ = ["Ledger", "Transaction", "Session", "Settings", "Reply"]
