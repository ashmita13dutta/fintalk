"""Correction detection: the application's deterministic rules against learned classifiers, on the v1 correction dataset.

Question (from the project brief): does a learned correction classifier give a real benefit over deterministic rules?

Data: the only v1 dataset that survives on disk, `backend/dataset.json` of the June 2026 app (archived copy), 300 generated rows
with six labels. It is template-generated, so 108 rows repeat an earlier text exactly and many more differ only in the number.
A random row split therefore puts copies of the test rows in the training fold. This script:

    python benchmark.py split  --source <path to backend_dataset.json>     de-duplicate, split by template, write dev + test
    python benchmark.py rules  --split dev                                 score the application's rules (tune on dev only)
    python benchmark.py final                                              rules and classifiers on the held-out half, once

  * `split` removes exact repeats, masks numbers to find each row's template, and puts whole templates into either the
    development half or the held-out half (stratified by label, fixed seed), so no held-out template was seen in development;
  * the rules are the application's own `fintalk.understand` (stateless), mapped onto the six v1 labels;
  * the classifiers are TF-IDF (word 1-2 grams) with logistic regression, a linear SVM, naive Bayes and a random forest,
    fitted on the development half only; `final` also reports them under the leaky protocol (random 5-fold over all 300 rows)
    to show how much of a v1-style score is repetition.
The held-out half is scored once. Its text must not be read before that, and the rules must not be changed after it.

Two views are reported for every system (decided on the development half, before the held-out run):
  * the six v1 labels as they are;
  * the EFFECT on the ledger: new entry / edit an entry / delete / cancel, i.e. AMOUNT_CORRECTION, CATEGORY_CORRECTION and
    REPLACE_TRANSACTION merged into "edit". Reason: on the development half the v1 label REPLACE_TRANSACTION follows the
    generator's template family, not the meaning ("no change that transaction to 100" and "I said 50 but it was 2000" are
    labelled REPLACE although only the amount changes), so a system that reads the meaning cannot reproduce it, while a
    classifier fitted on the same generator can.
Known convention conflict, kept on purpose: "I spent 300 on milk no actually 50" is REPLACE_TRANSACTION in v1 and ONE NEW entry of
50 for the application (the restart's rule: inside one utterance the last-stated value wins).
"""
import argparse
import collections
import datetime as dt
import hashlib
import json
import os
import random
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "src"))
LABELS = ["NORMAL_TRANSACTION", "AMOUNT_CORRECTION", "CATEGORY_CORRECTION", "REPLACE_TRANSACTION", "DELETE_LAST", "CANCEL"]
TODAY = dt.date(2026, 11, 13)


def norm(text):
    return re.sub(r"\s+", " ", text.lower().strip())


def template(text):
    return re.sub(r"\d[\d,.]*", "<N>", norm(text))


def load(name):
    return json.load(open(os.path.join(HERE, name), encoding="utf-8"))


def cmd_split(args):
    rows = json.load(open(args.source, encoding="utf-8"))
    seen = {}
    for r in rows:
        seen.setdefault(norm(r["text"]), r)
    unique = list(seen.values())
    groups = collections.defaultdict(list)
    for r in unique:
        groups[(r["label"], template(r["text"]))].append(r)
    rng = random.Random(0)
    dev, test = [], []
    for label in LABELS:
        keys = sorted(k for k in groups if k[0] == label)
        rng.shuffle(keys)
        for i, k in enumerate(keys):
            (dev if i % 2 == 0 else test).extend(groups[k])
    meta = {"source": "v1 backend/dataset.json (archived 2026-06-25), template-generated, synthetic",
            "rows_in_source": len(rows), "unique_texts": len(unique), "templates": len(groups)}
    for name, part in (("v1_correction_dev.json", dev), ("v1_correction_test.json", test)):
        with open(os.path.join(HERE, name), "w", encoding="utf-8") as f:
            json.dump({"meta": meta, "items": part}, f, ensure_ascii=False, indent=1)
        digest = hashlib.sha256(open(os.path.join(HERE, name), "rb").read()).hexdigest()[:12]
        print(f"{name}: {len(part)} rows, {dict(collections.Counter(r['label'] for r in part))}, sha256 {digest}")
    shared = {template(r["text"]) for r in dev} & {template(r["text"]) for r in test}
    print(f"source rows {len(rows)}, unique texts {len(unique)}, templates {len(groups)}, templates shared by dev and test: {len(shared)}")


def rules_label(text, rules):
    """The application's stateless reading of one utterance, as a v1 label ('NONE' when it would do nothing)."""
    from fintalk import understand
    i = understand.understand(text, TODAY, rules)
    kind = i["kind"]
    if kind == "create":
        return "NORMAL_TRANSACTION"
    if kind == "cancel":
        return "CANCEL"
    if kind == "delete":
        return "DELETE_LAST"
    if kind in ("edit", "correction"):
        v = i["values"]
        named = "category" in v or "category_raw" in v
        if i.get("creation") or ("amount" in v and named):
            return "REPLACE_TRANSACTION"
        if "amount" in v:
            return "AMOUNT_CORRECTION"
        if named:
            return "CATEGORY_CORRECTION"
    return "NONE"


def report(name, gold, pred, show_matrix=True):
    labels = LABELS + (["NONE"] if "NONE" in pred else [])
    n = len(gold)
    acc = sum(g == p for g, p in zip(gold, pred)) / n
    f1s, lines = [], []
    for lab in LABELS:
        tp = sum(g == lab and p == lab for g, p in zip(gold, pred))
        fp = sum(g != lab and p == lab for g, p in zip(gold, pred))
        fn = sum(g == lab and p != lab for g, p in zip(gold, pred))
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        f1s.append(f1)
        lines.append(f"    {lab:20s} precision {prec:.2f}  recall {rec:.2f}  F1 {f1:.2f}  (n={tp + fn})")
    # the two confusions that change stored data wrongly: a correction or command saved as a new entry, and a wrong delete
    as_new = sum(g != "NORMAL_TRANSACTION" and p == "NORMAL_TRANSACTION" for g, p in zip(gold, pred))
    wrong_delete = sum(g != "DELETE_LAST" and p == "DELETE_LAST" for g, p in zip(gold, pred))
    edit = {"AMOUNT_CORRECTION": "EDIT", "CATEGORY_CORRECTION": "EDIT", "REPLACE_TRANSACTION": "EDIT"}
    eg, ep = [edit.get(g, g) for g in gold], [edit.get(p, p) for p in pred]
    ef1 = []
    for lab in ("NORMAL_TRANSACTION", "EDIT", "DELETE_LAST", "CANCEL"):
        tp = sum(g == lab and p == lab for g, p in zip(eg, ep))
        fp = sum(g != lab and p == lab for g, p in zip(eg, ep))
        fn = sum(g == lab and p != lab for g, p in zip(eg, ep))
        ef1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    print(f"== {name}: accuracy {acc:.3f} ({sum(g == p for g, p in zip(gold, pred))}/{n}), macro-F1 {sum(f1s) / len(f1s):.3f}; "
          f"saved as a new entry by mistake {as_new}, wrong delete {wrong_delete}")
    print(f"    effect view (new / edit / delete / cancel): accuracy {sum(g == p for g, p in zip(eg, ep)) / n:.3f} "
          f"({sum(g == p for g, p in zip(eg, ep))}/{n}), macro-F1 {sum(ef1) / len(ef1):.3f}")
    if show_matrix:
        print("\n".join(lines))
        conf = collections.Counter(zip(gold, pred))
        print("    confusion (rows gold, columns predicted): " + " ".join(l[:6] for l in labels))
        for g in LABELS:
            print(f"    {g[:18]:18s} " + " ".join(f"{conf[(g, p)]:6d}" for p in labels))
    return acc


def cmd_rules(args):
    from fintalk.nlu import load_rules
    rules = load_rules()
    items = load(f"v1_correction_{args.split}.json")["items"]
    gold = [r["label"] for r in items]
    pred = [rules_label(r["text"], rules) for r in items]
    report(f"rules on {args.split}", gold, pred)
    if args.split == "dev":
        for r, p in zip(items, pred):
            if p != r["label"]:
                print(f"    MISS {r['label']:20s} -> {p:20s} {r['text']!r}")


def cmd_final(args):
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.naive_bayes import MultinomialNB
    from sklearn.pipeline import make_pipeline
    from sklearn.svm import LinearSVC
    import pickle
    from fintalk.nlu import load_rules

    dev, test = load("v1_correction_dev.json")["items"], load("v1_correction_test.json")["items"]
    xd, yd = [r["text"] for r in dev], [r["label"] for r in dev]
    xt, yt = [r["text"] for r in test], [r["label"] for r in test]
    print(f"development half {len(dev)} rows, held-out half {len(test)} rows (no template in both)\n")
    rules = load_rules()
    t0 = time.perf_counter()
    pred = [rules_label(t, rules) for t in xt]
    ms = (time.perf_counter() - t0) / len(xt) * 1000
    report("deterministic rules (fintalk.understand)", yt, pred)
    print(f"    latency {ms:.3f} ms per utterance; no model file\n")
    models = {"TF-IDF + logistic regression": lambda: LogisticRegression(max_iter=2000),
              "TF-IDF + linear SVM": lambda: LinearSVC(),
              "TF-IDF + naive Bayes": lambda: MultinomialNB(),
              "TF-IDF + random forest": lambda: RandomForestClassifier(n_estimators=200, random_state=0)}
    for name, mk in models.items():
        m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), mk()).fit(xd, yd)
        t0 = time.perf_counter()
        pred = list(m.predict(xt))
        ms = (time.perf_counter() - t0) / len(xt) * 1000
        report(name + " (fitted on the development half)", yt, pred, show_matrix=args.verbose)
        print(f"    latency {ms:.3f} ms per utterance (batched); model {len(pickle.dumps(m)) / 1024:.0f} KB\n")
    if args.source:
        rows = json.load(open(args.source, encoding="utf-8"))
        x, y = np.array([r["text"] for r in rows], dtype=object), np.array([r["label"] for r in rows])
        print("leaky protocol for contrast: random stratified 5-fold over all 300 source rows (repeats on both sides)")
        for name, mk in models.items():
            accs = []
            for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(x, y):
                m = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), mk()).fit(x[tr], y[tr])
                accs.append(float((m.predict(x[te]) == y[te]).mean()))
            print(f"    {name:30s} accuracy {sum(accs) / len(accs):.3f}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("split")
    s.add_argument("--source", required=True)
    r = sub.add_parser("rules")
    r.add_argument("--split", choices=["dev", "test"], default="dev")
    f = sub.add_parser("final")
    f.add_argument("--source", help="the 300-row source file, to also report the leaky protocol")
    f.add_argument("--verbose", action="store_true")
    args = ap.parse_args()
    {"split": cmd_split, "rules": cmd_rules, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    main()
