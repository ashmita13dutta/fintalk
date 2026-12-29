"""C3: the v1.2 rules plus a small local language model used as a scorer (research/nlu_baseline).

    extract(utterance) -> {"is_transaction": False}
                       or {"is_transaction": True, "type", "amount", "category", "date", "merchant"}

Hypothesis H3 (written before building it): a small instruct model understands a statement's kind (a question, a plan, a negation,
somebody else's money, a number that is not money) and an item's category better than word lists do, so using its answer
probabilities for the same four abstaining jobs as C2 (accept an event the cue words missed, veto an event the rules accepted,
confirm the type, name a category when the rules' vocabulary finds none) removes failures of the rules without adding unsafe
output. Everything syntactic and numeric (vetoes, amount, date, merchant) stays in the rules; the model only scores closed sets
of answers (llm_scorer.py), so it cannot invent a field. The decision logic is c2_hybrid.decide, shared with C2, so C3 and C2
differ only in where the probabilities come from.

MODEL, FORMAT and THRESHOLDS are chosen on development data only (compare_formats.py, cv_c3.py). The model is loaded offline from
the local Hugging Face cache. The model is only asked what the decision can use: no question when a rule veto already rejects the
utterance, no category question unless the rules found no category.
"""
import json
import sys

import c2_hybrid
import llm_scorer
import rules_v12 as rules

# Chosen by cv_c3.py on development data (the LLM layer on top of v1, harm checked on top of v1.2): see the README.
# 1.01 = that job is switched off.
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
FORMAT = "chat"
DTYPE = "bfloat16"
THRESHOLDS = {"event": 1.01, "type": 1.01, "cat": 1.01, "veto": 0.8}


def extract(utterance):
    a = rules.analyze(utterance)
    if a["veto"]:
        return c2_hybrid.NOT
    scorer = llm_scorer.get_scorer(MODEL, FORMAT, DTYPE)
    pe = scorer.event_probs(a["text"])
    pc = None
    if (a["cue"] is not None or a["amount"] is not None) and rules.find_category(a["low"], "expense") is None:
        pc = scorer.cat_probs(a["text"])                 # only needed when the rules found no category
    return c2_hybrid.decide(a, pe, pc, THRESHOLDS, rules.find_category)


def prepare(utterances):
    """Optional hook for a harness: answer, a few utterances per forward pass, every question extract() is going to ask. A model that does
    not fit in free memory re-reads its weights from disk on every pass, so sharing passes is much faster. extract() would ask exactly
    these questions one by one; only the batching differs."""
    scorer = llm_scorer.get_scorer(MODEL, FORMAT, DTYPE)
    ev, cat = [], []
    for u in utterances:
        a = rules.analyze(u)
        if a["veto"]:
            continue
        ev.append(a["text"])
        if (a["cue"] is not None or a["amount"] is not None) and rules.find_category(a["low"], "expense") is None:
            cat.append(a["text"])
    scorer.prefetch("ev", ev)
    scorer.prefetch("cat", cat)


if __name__ == "__main__":
    for line in sys.argv[1:]:
        print(line, "->", json.dumps(extract(line), ensure_ascii=False))
