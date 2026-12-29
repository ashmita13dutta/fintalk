"""Compares the prompt formats of llm_scorer.py for one model on DEVELOPMENT data only (dev2 + test2, unflagged, minus the examples
inside the prompts). Never run on a frozen set.

    ..\\.venv\\Scripts\\python.exe -u compare_formats.py --model Qwen/Qwen2.5-0.5B-Instruct --n 60 --n-cat 30

For each format it reports, from the argmax of the answer probabilities: event accuracy (three classes, and event versus not an
event), how often a veto at P(none) >= t would reject a real event, and category accuracy on gold expenses, with the most confident
wrong category guesses (ids and probabilities only). Probabilities are cached in llm_cache/, so a repeat is instant.
"""
import argparse
import collections
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import evaluate
import llm_scorer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--formats", nargs="+", default=list(llm_scorer.FORMATS))
    ap.add_argument("--n", type=int, default=60, help="examples for the event question")
    ap.add_argument("--n-cat", type=int, default=30, help="gold expenses for the category question")
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    recs = []
    for name in ("dataset_dev2.json", "dataset_test2.json"):
        recs += evaluate.load_examples(os.path.join(HERE, name))
    recs = [r for r in recs if not r.get("flags") and r["id"] not in set(llm_scorer.DEV_EXAMPLE_IDS)]
    random.Random(0).shuffle(recs)
    ev_recs = recs[:args.n]
    cat_recs = [r for r in recs if r["expected"]["is_transaction"] and r["expected"]["type"] == "expense"][:args.n_cat]
    print(f"{len(ev_recs)} event examples ({sum(r['expected']['is_transaction'] for r in ev_recs)} real events), {len(cat_recs)} category examples", flush=True)

    for fmt in args.formats:
        sc = llm_scorer.get_scorer(args.model, fmt, args.dtype)
        t0 = time.time()
        sc.prefetch("ev", [r["utterance"] for r in ev_recs])
        sc.prefetch("cat", [r["utterance"] for r in cat_recs])
        ok = bin_ok = 0
        conf = collections.Counter()
        rows = []
        for r in ev_recs:
            e = r["expected"]
            gold = e["type"] if e["is_transaction"] else "none"
            p = sc.event_probs(r["utterance"])
            pred = max(p, key=p.get)
            ok += pred == gold
            bin_ok += (pred == "none") == (gold == "none")
            conf[(gold, pred)] += 1
            rows.append((gold, p))
        sc.save()
        print(f"[{fmt}] {args.model.split('/')[-1]} event: 3-class {ok}/{len(ev_recs)} = {ok / len(ev_recs):.0%}; event-vs-not {bin_ok}/{len(ev_recs)} = {bin_ok / len(ev_recs):.0%} "
              f"({time.time() - t0:.0f} s)", flush=True)
        print("   confusion (gold -> pred):", dict(sorted(conf.items())))
        for th in (0.5, 0.7, 0.9):
            vetoed = [g for g, p in rows if p["none"] >= th]
            print(f"   veto at P(none) >= {th}: {len(vetoed)} vetoed, {sum(g != 'none' for g in vetoed)} of them real events", flush=True)
        t1 = time.time()
        right = 0
        wrong = []
        for r in cat_recs:
            gold = r["expected"].get("category") or "none"
            p = sc.cat_probs(r["utterance"])
            pred = max(p, key=p.get)
            right += pred == gold
            if pred != gold:
                wrong.append((round(p[pred], 2), r["id"], gold, pred))
        sc.save()
        print(f"   category: {right}/{len(cat_recs)} = {right / max(len(cat_recs), 1):.0%} ({time.time() - t1:.0f} s); most confident wrong: {sorted(wrong, reverse=True)[:5]}", flush=True)


if __name__ == "__main__":
    main()
