"""The creation extractor the application uses, behind one small interface.

The extractor is the frozen rule set v1.2 of the research benchmark (research/nlu_baseline/rules_v12.py). It is imported from
there, not copied, so the application always runs the exact code whose identity the benchmark recorded. It was adopted
as the app's extractor on 2026-11-13 (docs/decisions.md, EXP-10); another candidate can still be plugged in with FINTALK_RULES=<module name>,
provided it offers the same functions (analyze, extract, veto_reason, find_amount, find_category, find_date, find_merchant).
"""
import importlib
import os
import sys

_RESEARCH = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "research", "nlu_baseline"))
REQUIRED = ("analyze", "extract", "veto_reason", "find_amount", "find_category", "find_date", "find_merchant")
CATEGORIES = ("groceries", "transport", "food", "shopping", "utilities", "entertainment", "other", "salary")


def load_rules(name=None):
    name = name or os.environ.get("FINTALK_RULES", "rules_v12")
    if _RESEARCH not in sys.path:
        sys.path.insert(0, _RESEARCH)
    module = importlib.import_module(name)
    missing = [f for f in REQUIRED if not hasattr(module, f)]
    if missing:
        raise ImportError(f"extractor module {name!r} lacks {missing}")
    return module
