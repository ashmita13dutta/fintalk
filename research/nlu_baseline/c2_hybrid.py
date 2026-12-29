"""C2: rules plus a small learned layer on sentence embeddings (research/nlu_baseline).

    extract(utterance) -> {"is_transaction": False}
                       or {"is_transaction": True, "type", "amount", "category", "date", "merchant"}

Hypothesis H1 (written before building it): sentence embeddings generalise across vocabulary ("rickshaw" is near
"auto", "credited" near "received"), so a learned layer on top of the rules can recover events, types and
categories the rules' word lists miss, without raising the unsafe rate. Every learned decision abstains when
unsure; abstaining only costs a clarification question, a wrong answer silently corrupts the record.

The rules layer (rules_v11.py) keeps everything syntactic and numeric: vetoes (queries, edits, plans, negations,
other people's spending, standing facts), amount, date and merchant. The learned layer has four jobs:
  accept   when the rules see no event cue but an amount is present and the event head is confident
  type     confirm or flip income versus expense; a confident disagreement with an EXPLICIT rule cue abstains
  category when the rules' vocabulary finds no category, the category head names one if it is confident
  veto     when the rules accept but the event head is confident the utterance is not an event
Thresholds were chosen by cross-validation (cv_c2.py), see the constants below.

The heads are trained when the module is first used, from the files in DATA_DEPENDENCIES, so the protocol's code
hash covers the training data too. The embedding model is loaded offline from the local Hugging Face cache.
"""
import os
import re
import sys

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import json

import numpy as np

import rules_v11 as rules

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_DEPENDENCIES = ["dataset_dev.json", "dataset_dev2.json"]

# Chosen by cv_c2.py (10-fold, grouped by scenario card, learned layer on top of v1, development data only), with the added
# constraint that the category threshold makes zero wrong guesses on oov_probe.json (the first, unconstrained round chose a
# category threshold of 0.3 that guessed wrong on unfamiliar items). Result: bge-small, head strength 10, fixed 8 of 167
# development examples over v1, broke none, added no unsafe output; MiniLM-L6 fixed 2 and the multilingual MiniLM 1. The
# selection ran over 900 threshold settings per backbone on the same folds, so 8 is optimistic. The learned type check never
# earned its place (any threshold only added mistakes), so it stays switched off (1.01).
BACKBONE = "BAAI/bge-small-en-v1.5"
HEAD_C = 10.0
THRESHOLDS = {"event": 0.8, "type": 1.01, "cat": 0.7, "veto": 0.9}        # 1.01 = that learned job is switched off
CLASSES_EVENT = ("expense", "income", "none")
CATEGORIES = ("groceries", "transport", "food", "shopping", "utilities", "entertainment", "other", "none")
NOT = {"is_transaction": False}

_MASK_WORDS = "|".join(sorted(rules.NUMBER_WORDS | {"rupees", "rupee", "rs", "only", "inr"}, key=len, reverse=True))
_MASK_RE = re.compile(r"(?:₹|rs\.?)?\s*\d[\d,]*(?:\.\d+)?\s*(?:k|lakhs?)?|\b(?:" + _MASK_WORDS + r")\b", re.IGNORECASE)


def mask_amounts(text):
    """Text without amounts and number words, so the category head looks at the item, not the price."""
    return re.sub(r"\s+", " ", _MASK_RE.sub(" ", text)).strip()


# ---------------------------------------------------------------- embeddings

_ENCODER = {}
_CACHE = {}


def embed(texts, backbone=None):
    """L2-normalised sentence embeddings, cached per text."""
    backbone = backbone or BACKBONE
    if backbone not in _ENCODER:
        from sentence_transformers import SentenceTransformer
        _ENCODER[backbone] = SentenceTransformer(backbone, device="cpu")
    todo = [t for t in dict.fromkeys(texts) if (backbone, t) not in _CACHE]
    if todo:
        vecs = _ENCODER[backbone].encode(todo, normalize_embeddings=True, batch_size=32, show_progress_bar=False)
        for t, v in zip(todo, vecs):
            _CACHE[(backbone, t)] = np.asarray(v, dtype=np.float32)
    return np.stack([_CACHE[(backbone, t)] for t in texts])


# ---------------------------------------------------------------- the learned heads

class Heads:
    def __init__(self, backbone=None, c=None):
        self.backbone, self.c = backbone or BACKBONE, c or HEAD_C
        self.event = self.cat = None

    @staticmethod
    def usable(rec):
        return not ({"ambiguous", "annotator_disagreement"} & set(rec.get("flags") or []))

    def fit(self, records):
        from sklearn.linear_model import LogisticRegression
        recs = [r for r in records if self.usable(r)]
        ev_y = [(r["expected"]["type"] if r["expected"]["is_transaction"] else "none") for r in recs]
        X = embed([r["utterance"] for r in recs], self.backbone)
        self.event = LogisticRegression(C=self.c, max_iter=5000).fit(X, ev_y)
        cat_recs = [r for r in recs if r["expected"]["is_transaction"] and r["expected"]["type"] == "expense"]
        cat_y = [(r["expected"].get("category") or "none") for r in cat_recs]
        Xc = embed([mask_amounts(r["utterance"]) for r in cat_recs], self.backbone)
        self.cat = LogisticRegression(C=self.c, max_iter=5000).fit(Xc, cat_y)
        return self

    def event_probs(self, texts):
        P = self.event.predict_proba(embed(texts, self.backbone))
        out = []
        for row in P:
            d = {k: 0.0 for k in CLASSES_EVENT}
            d.update({c: float(p) for c, p in zip(self.event.classes_, row)})
            out.append(d)
        return out

    def cat_probs(self, texts):
        P = self.cat.predict_proba(embed([mask_amounts(t) for t in texts], self.backbone))
        return [{c: float(p) for c, p in zip(self.cat.classes_, row)} for row in P]


# ---------------------------------------------------------------- the decision, shared with the cross-validation

def decide(a, pe, pc, th, category_for):
    """a: rules analysis (veto, amount, date, merchant, type, type_explicit, cue, low);
    pe: probabilities over expense / income / none; pc: category probabilities (or None);
    th: thresholds; category_for(low, type) -> the rules' category."""
    if a["veto"]:
        return NOT
    denom = pe["expense"] + pe["income"]
    ml_type = "income" if pe["income"] > pe["expense"] else "expense"
    ml_conf = max(pe["expense"], pe["income"]) / denom if denom > 0 else 0.0
    if a["cue"] is not None:                                           # the rules see an event
        if pe["none"] >= th["veto"]:
            return NOT
        typ = a["type"]
        if denom >= 0.5 and ml_conf >= th["type"]:
            if a["type_explicit"]:
                if ml_type != typ:
                    return NOT                                         # explicit rule cue vs a confident learned type: abstain
            else:
                typ = ml_type                                          # the rules only defaulted to expense
    else:                                                              # no cue word: only the learned head can accept
        if a["amount"] is None:
            return NOT
        c = max(CLASSES_EVENT, key=lambda k: pe[k])
        if c == "none" or pe[c] < th["event"]:
            return NOT
        typ = c
    category = category_for(a["low"], typ)
    if category is None and typ == "expense" and pc is not None:
        c = max(pc, key=pc.get)
        if c != "none" and pc[c] >= th["cat"]:
            category = c
    return {"is_transaction": True, "type": typ, "amount": a["amount"], "category": category,
            "date": a["date"], "merchant": a["merchant"]}


# ---------------------------------------------------------------- the extractor used by evaluate.py / compare.py

_MODEL = None


def _heads():
    global _MODEL
    if _MODEL is None:
        records = []
        for name in DATA_DEPENDENCIES:
            with open(os.path.join(HERE, name), encoding="utf-8") as f:
                records += json.load(f)["examples"]
        _MODEL = Heads().fit(records)
    return _MODEL


def extract(utterance):
    a = rules.analyze(utterance)
    heads = _heads()
    return decide(a, heads.event_probs([a["text"]])[0], heads.cat_probs([a["text"]])[0], THRESHOLDS, rules.find_category)


if __name__ == "__main__":
    for line in sys.argv[1:]:
        print(line, "->", json.dumps(extract(line), ensure_ascii=False))
