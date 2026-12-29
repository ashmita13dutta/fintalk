"""Cross-validation that chooses the learned layer's settings for C2 (run with the research/.venv interpreter).

    ..\\.venv\\Scripts\\python.exe cv_c2.py              # all backbones, prints the chosen settings
    ..\\.venv\\Scripts\\python.exe cv_c2.py --quick      # one backbone

Why it uses v1 and not v1.1 as the rules layer: v1.1 was written from the same development data, so on that data
it is already right and a learned layer could only look useless. v1 has never seen dataset_dev2.json, so it is
wrong exactly where a learned layer is meant to help. The settings chosen here are then used on top of v1.1.

Protocol: examples are grouped by scenario card (the twin answer to the same card is never in the training fold)
and 10-fold cross-validated; every prediction is out-of-fold. A setting is judged with the pre-registered
paired measures against rules alone, on the unflagged examples: it must add no new unsafe example, and among
those the one with the most (fixed - broken) wins; ties go to the more conservative thresholds.

Added after a smoke test on fresh sentences (2026-10-13): the cross-validation alone chose a category threshold of 0.3, which
guessed wrong categories for unfamiliar items (a pressure cooker became groceries). Cross-validation cannot see that, because its
held-out scenarios share vocabulary with the training folds. So a category threshold is also only eligible if it makes ZERO wrong
guesses on oov_probe.json, a set of fresh sentences whose item the rules' vocabulary does not know.
"""
import argparse
import collections
import itertools
import json
import os
import random
import sys

import compare
import evaluate

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c2_hybrid as c2
import rule_based_extractor as v1

BACKBONES = ["sentence-transformers/all-MiniLM-L6-v2", "BAAI/bge-small-en-v1.5",
             "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"]
HEAD_CS = [1.0, 10.0, 100.0]
GRID = {"event": [0.5, 0.6, 0.7, 0.8, 0.9, 1.01],
        "type": [0.6, 0.7, 0.8, 0.9, 1.01],
        "cat": [0.3, 0.4, 0.5, 0.6, 0.7, 1.01],
        "veto": [0.6, 0.7, 0.8, 0.9, 1.01]}
OFF = {"event": 1.01, "type": 1.01, "cat": 1.01, "veto": 1.01}


def analyze_v1(utterance):
    """v1 presented through the same interface as rules_v11.analyze, so decide() can sit on top of either."""
    import re
    text = utterance.strip()
    low = text.lower()
    t = v1._find_type(low)
    accepted = v1.extract(utterance)["is_transaction"]
    explicit = t == "income" or bool(re.search(r"\b(?:spent|paid|bought|purchased|ordered|booked|recharged|donated|subscribed)\b", low))
    return {"text": text, "low": low, "veto": "v1" if v1._is_rejected(low) else None, "amount": v1._find_amount(low),
            "type": t, "type_explicit": explicit, "category": v1._find_category(low, t), "date": v1._find_date(low),
            "merchant": v1._find_merchant(text, low), "cue": "v1" if accepted else None}


def folds_by_group(records, k, seed=0):
    groups = sorted({r.get("card") or r["id"] for r in records})
    random.Random(seed).shuffle(groups)
    fold_of = {g: i % k for i, g in enumerate(groups)}
    return [fold_of[r.get("card") or r["id"]] for r in records]


def out_of_fold_probs(records, backbone, c, k=10):
    folds = folds_by_group(records, k)
    pe, pc = [None] * len(records), [None] * len(records)
    for f in range(k):
        train = [r for r, ff in zip(records, folds) if ff != f]
        test_idx = [i for i, ff in enumerate(folds) if ff == f]
        heads = c2.Heads(backbone, c).fit(train)
        texts = [records[i]["utterance"] for i in test_idx]
        for i, e, cat in zip(test_idx, heads.event_probs(texts), heads.cat_probs(texts)):
            pe[i], pc[i] = e, cat
    return pe, pc


def evaluate_setting(records, analyses, base_results, pe, pc, th):
    results = []
    for rec, a, e, cat in zip(records, analyses, pe, pc):
        pred = c2.decide(a, e, cat, th, lambda low, t: v1._find_category(low, t))
        results.append(evaluate.score_example(rec, lambda u, p=pred: p))
    pairs = compare.pair_up(base_results, results)
    return {"fixed": len(pairs["fixed"]), "broken": len(pairs["broken"]), "new_unsafe": len(pairs["new_unsafe"]),
            "removed_unsafe": len(pairs["removed_unsafe"]), "n": len(pairs["all"])}


def load_probe():
    """Probe sentences the rules cannot categorise (otherwise the learned fallback would never run on them)."""
    import rules_v11
    items = json.load(open(os.path.join(HERE, "oov_probe.json"), encoding="utf-8"))["items"]
    kept = [it for it in items if rules_v11.find_category(it["utterance"].lower(), "expense") is None]
    return kept, len(items) - len(kept)


def probe_table(heads, probe):
    """For each category threshold: (right guesses, wrong guesses) on the probe set."""
    probs = heads.cat_probs([it["utterance"] for it in probe])
    table = {}
    for t in GRID["cat"]:
        right = wrong = 0
        for it, pc in zip(probe, probs):
            c = max(pc, key=pc.get)
            if c != "none" and pc[c] >= t:
                right += c == it["category"]
                wrong += c != it["category"]
        table[t] = (right, wrong)
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="one backbone and one head setting")
    ap.add_argument("--backbone-index", type=int, help="run only BACKBONES[i] (to run the backbones in parallel)")
    args = ap.parse_args()
    records = []
    for name in ("dataset_dev.json", "dataset_dev2.json"):
        records += evaluate.load_examples(os.path.join(HERE, name))
    analyses = [analyze_v1(r["utterance"]) for r in records]
    base_results = [evaluate.score_example(r, v1.extract) for r in records]
    head = [r for r in base_results if not r["flags"]]
    print(f"{len(records)} examples ({len(head)} unflagged). Rules alone (v1): unsafe {sum(r['unsafe'] for r in head)}/{len(head)}, "
          f"fully correct {sum(r['fully_correct'] for r in head)}/{len(head)}")

    probe, dropped = load_probe()
    print(f"OOV probe: {len(probe)} sentences the rules cannot categorise ({dropped} dropped because the rules already know the item)")
    backbones = [BACKBONES[args.backbone_index]] if args.backbone_index is not None else (BACKBONES[:1] if args.quick else BACKBONES)
    head_cs = [10.0] if args.quick else HEAD_CS
    best_overall, table = None, []
    keys = list(GRID)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*GRID.values())]
    for backbone in backbones:
        for c in head_cs:
            pe, pc = out_of_fold_probs(records, backbone, c)
            ptab = probe_table(c2.Heads(backbone, c).fit(records), probe)
            print(f"   probe (right, wrong) by category threshold: {ptab}")
            best = None
            for th in combos:
                if th["cat"] <= 1.0 and ptab[th["cat"]][1] > 0:
                    continue                                    # wrong guesses on unfamiliar items: not eligible
                m = evaluate_setting(records, analyses, base_results, pe, pc, th)
                if m["new_unsafe"] > 0:
                    continue
                net = m["fixed"] - m["broken"]
                key = (net, sum(th.values()))                 # more net fixes, then more conservative thresholds
                if best is None or key > best[0]:
                    best = (key, th, m)
            (net, _), th, m = best
            table.append((net, backbone, c, th, m))
            print(f"{backbone.split('/')[-1]:34} C={c:<6} best eligible: net {net:+d} (fixed {m['fixed']}, broken {m['broken']}, "
                  f"unsafe removed {m['removed_unsafe']}, new unsafe {m['new_unsafe']}) thresholds {th}")
            if best_overall is None or (net, sum(th.values())) > (best_overall[0], sum(best_overall[3].values())):
                best_overall = (net, backbone, c, th, m, pe, pc)

    net, backbone, c, th, m, pe, pc = best_overall
    print("\n== chosen setting ==")
    print(f"backbone {backbone}, C {c}, thresholds {th}")
    print(f"vs rules alone (v1) on the unflagged examples: fixed {m['fixed']}, broken {m['broken']}, new unsafe {m['new_unsafe']}, "
          f"unsafe removed {m['removed_unsafe']} (of {m['n']})")
    print("\n== what each learned job contributes at the chosen setting (switch one off at a time) ==")
    for job in keys:
        off = dict(th, **{job: OFF[job]})
        mm = evaluate_setting(records, analyses, base_results, pe, pc, off)
        print(f"  without {job:6}: fixed {mm['fixed']:3}, broken {mm['broken']:3}, new unsafe {mm['new_unsafe']}, unsafe removed {mm['removed_unsafe']}")
    only = {j: evaluate_setting(records, analyses, base_results, pe, pc, dict(OFF, **{j: th[j]})) for j in keys}
    print("  each job alone:", {j: f"+{v['fixed']}/-{v['broken']} (new unsafe {v['new_unsafe']})" for j, v in only.items()})
    print("\nJSON:", json.dumps({"backbone": backbone, "head_c": c, "thresholds": th}))


if __name__ == "__main__":
    main()
