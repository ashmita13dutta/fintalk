"""Chooses the settings of C3 (the LLM scoring layer) on development data only (run with the research/.venv interpreter).

    ..\\.venv\\Scripts\\python.exe -u cv_c3.py --model Qwen/Qwen2.5-0.5B-Instruct --format words
    ..\\.venv\\Scripts\\python.exe -u cv_c3.py --model Qwen/Qwen2.5-1.5B-Instruct --format words

Nothing is trained: the model sees a fixed few-shot prompt (llm_scorer.py), so there are no folds. What is chosen is the four
thresholds of c2_hybrid.decide. Same protocol as cv_c2.py, so that C2 and C3 are selected alike, plus a harm check on the rules C3
will actually sit on:
  * HELP is measured with the scoring layer on top of v1, not v1.2: v1.2 was written from this same data and is already right on
    it, so a layer could only look useless there, whereas v1 is wrong exactly where such a layer is meant to help;
  * HARM is measured on top of v1.2 itself: the chosen setting must break no example that v1.2 gets right, and add no unsafe one,
    on the development sets and on rules_probe.json;
  * the examples are dev, dev2 and test2 (test2 was retired on 2026-10-14 and is development data now), unflagged only, minus the
    dev examples used inside the prompts (llm_scorer.DEV_EXAMPLE_IDS);
  * a category threshold is only eligible if it makes ZERO wrong guesses on oov_probe.json (probe sentences the rules cannot
    categorise); among eligible settings the most net help wins, ties going to the more conservative thresholds.
The selection runs over several thousand threshold settings on the same examples, so any gain it reports is optimistic.
The model is only asked what the decision can use: no event question when a rule veto already rejects the utterance, no category
question unless the rules found no category.
"""
import argparse
import itertools
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import c2_hybrid as c2
import compare
import cv_c2
import evaluate
import llm_scorer
import rule_based_extractor as v1
import rules_v12

GRID = {"event": [0.6, 0.7, 0.8, 0.9, 1.01],
        "type": [0.8, 0.9, 1.01],
        "cat": [0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.01],
        "veto": [0.6, 0.7, 0.8, 0.9, 1.01]}
OFF = {"event": 1.01, "type": 1.01, "cat": 1.01, "veto": 1.01}
V1_CATEGORY = lambda low, t: v1._find_category(low, t)


def probe_ok(res, exp):
    """rules_probe.json check: expected None means not a transaction, otherwise only the listed fields are compared."""
    if exp is None:
        return not res["is_transaction"]
    if not res["is_transaction"]:
        return False
    return all(res.get(k) == v for k, v in exp.items())


def needs(a, category_for):
    """(event question needed, category question possibly needed) for one analysis, mirroring c2_hybrid.decide."""
    ev = not a["veto"]
    cat = ev and (a["cue"] is not None or a["amount"] is not None) and category_for(a["low"], "expense") is None
    return ev, cat


def layered(analyses, pe, pc, th, category_for):
    return [c2.decide(a, e, cat, th, category_for) for a, e, cat in zip(analyses, pe, pc)]


def paired(records, base_results, preds):
    results = [evaluate.score_example(rec, lambda u, p=pred: p) for rec, pred in zip(records, preds)]
    pairs = compare.pair_up(base_results, results)
    return {"fixed": len(pairs["fixed"]), "broken": len(pairs["broken"]), "new_unsafe": len(pairs["new_unsafe"]),
            "removed_unsafe": len(pairs["removed_unsafe"]), "n": len(pairs["all"])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--format", default="words", choices=llm_scorer.FORMATS)
    ap.add_argument("--dtype", default="bfloat16")
    args = ap.parse_args()

    records = []
    for name in ("dataset_dev.json", "dataset_dev2.json", "dataset_test2.json"):
        records += evaluate.load_examples(os.path.join(HERE, name))
    records = [r for r in records if r["id"] not in set(llm_scorer.DEV_EXAMPLE_IDS)]
    texts = [r["utterance"] for r in records]
    a1 = [cv_c2.analyze_v1(t) for t in texts]
    a12 = [rules_v12.analyze(t) for t in texts]
    base1 = [evaluate.score_example(r, v1.extract) for r in records]
    base12 = [evaluate.score_example(r, rules_v12.extract) for r in records]
    head1, head12 = [r for r in base1 if not r["flags"]], [r for r in base12 if not r["flags"]]
    print(f"{len(records)} development examples ({len(head1)} unflagged; {len(llm_scorer.DEV_EXAMPLE_IDS)} dev examples left out because they are in the prompts).\n"
          f"  rules alone: v1 unsafe {sum(r['unsafe'] for r in head1)}/{len(head1)}, fully correct {sum(r['fully_correct'] for r in head1)}/{len(head1)}; "
          f"v1.2 unsafe {sum(r['unsafe'] for r in head12)}/{len(head12)}, fully correct {sum(r['fully_correct'] for r in head12)}/{len(head12)}", flush=True)

    probe_items = json.load(open(os.path.join(HERE, "rules_probe.json"), encoding="utf-8"))["items"]
    pt = [it["utterance"] for it in probe_items]
    probe_a12 = [rules_v12.analyze(t) for t in pt]
    probe_base_ok = [probe_ok(rules_v12.extract(t), it["expected"]) for t, it in zip(pt, probe_items)]
    oov = [it for it in json.load(open(os.path.join(HERE, "oov_probe.json"), encoding="utf-8"))["items"]
           if rules_v12.find_category(it["utterance"].lower(), "expense") is None]
    print(f"  rules_probe.json: {len(probe_items)} sentences, v1.2 right on {sum(probe_base_ok)}; oov_probe.json: {len(oov)} sentences the rules cannot categorise", flush=True)

    scorer = llm_scorer.get_scorer(args.model, args.format, args.dtype)
    work = []                                              # (kind, text) pairs the decisions can use
    ev_need, cat_need = [], []
    for t, x1, x12 in zip(texts, a1, a12):
        e1, c1 = needs(x1, V1_CATEGORY)
        e2, c2n = needs(x12, rules_v12.find_category)
        ev_need.append(e1 or e2)
        cat_need.append(c1 or c2n)
    p_ev_need, p_cat_need = [], []
    for x in probe_a12:
        e, c = needs(x, rules_v12.find_category)
        p_ev_need.append(e)
        p_cat_need.append(c)
    jobs = ([("ev", t) for t, f in zip(texts, ev_need) if f] + [("cat", t) for t, f in zip(texts, cat_need) if f]
            + [("ev", t) for t, f in zip(pt, p_ev_need) if f] + [("cat", t) for t, f in zip(pt, p_cat_need) if f]
            + [("cat", it["utterance"]) for it in oov])
    jobs = list(dict.fromkeys(jobs))
    print(f"model questions needed: {len(jobs)} ({sum(k == 'ev' for k, _ in jobs)} event, {sum(k == 'cat' for k, _ in jobs)} category)", flush=True)
    t0 = time.time()
    scorer.prefetch("ev", [t for k, t in jobs if k == "ev"])
    scorer.prefetch("cat", [t for k, t in jobs if k == "cat"])
    scorer.save()
    print(f"scoring took {time.time() - t0:.0f} s", flush=True)

    def probs(texts_, ev_flags, cat_flags):
        return ([scorer.event_probs(t) if f else None for t, f in zip(texts_, ev_flags)],
                [scorer.cat_probs(t) if f else None for t, f in zip(texts_, cat_flags)])
    pe, pc = probs(texts, ev_need, cat_need)
    pe_probe, pc_probe = probs(pt, p_ev_need, p_cat_need)

    ctab = {}
    oov_probs = [scorer.cat_probs(it["utterance"]) for it in oov]
    for th in GRID["cat"]:
        right = wrong = 0
        for it, p in zip(oov, oov_probs):
            c = max(p, key=p.get)
            if c != "none" and p[c] >= th:
                right += c == it["category"]
                wrong += c != it["category"]
        ctab[th] = (right, wrong)
    print(f"OOV category probe: (right, wrong) by category threshold: {ctab}", flush=True)

    keys = list(GRID)
    combos = [dict(zip(keys, vals)) for vals in itertools.product(*GRID.values())]

    def measure(th):
        help1 = paired(records, base1, layered(a1, pe, pc, th, V1_CATEGORY))
        harm12 = paired(records, base12, layered(a12, pe, pc, th, rules_v12.find_category))
        pr = layered(probe_a12, pe_probe, pc_probe, th, rules_v12.find_category)
        pr_ok = [probe_ok(p, it["expected"]) for p, it in zip(pr, probe_items)]
        return (help1, harm12, sum(b and not o for b, o in zip(probe_base_ok, pr_ok)), sum(o and not b for b, o in zip(probe_base_ok, pr_ok)))

    best, n_eligible = None, 0
    for th in combos:
        if th["cat"] <= 1.0 and ctab[th["cat"]][1] > 0:
            continue
        help1, harm12, probe_harm, probe_help = measure(th)
        if help1["new_unsafe"] or harm12["new_unsafe"] or harm12["broken"] or probe_harm:
            continue
        n_eligible += 1
        net = help1["fixed"] - help1["broken"] + harm12["fixed"] + probe_help
        key = (net, sum(th.values()))
        if best is None or key > best[0]:
            best = (key, th, (help1, harm12, probe_harm, probe_help))
    print(f"\n{n_eligible} of {len(combos)} settings eligible (no new unsafe example, nothing broken on v1.2, zero wrong category guesses on the probe)")
    if best is None:
        print("NO ELIGIBLE SETTING")
        return
    (net, _), th, (help1, harm12, probe_harm, probe_help) = best
    print(f"== best eligible setting for {args.model} / {args.format} ==\n  thresholds {th}   (net help score {net})")
    print(f"  on top of v1 (help): fixed {help1['fixed']}, broken {help1['broken']}, new unsafe {help1['new_unsafe']}, unsafe removed {help1['removed_unsafe']} (of {help1['n']})")
    print(f"  on top of v1.2 (harm): development fixed {harm12['fixed']}, broken {harm12['broken']}, new unsafe {harm12['new_unsafe']}; "
          f"rules_probe fixed {probe_help}, broken {probe_harm}")
    print("\n== what each job contributes at that setting (on top of v1: fixed/broken/new unsafe) ==")
    for job in keys:
        mm = paired(records, base1, layered(a1, pe, pc, dict(th, **{job: OFF[job]}), V1_CATEGORY))
        print(f"  without {job:6}: fixed {mm['fixed']:3}, broken {mm['broken']:3}, new unsafe {mm['new_unsafe']}, unsafe removed {mm['removed_unsafe']}")
    only = {j: paired(records, base1, layered(a1, pe, pc, dict(OFF, **{j: th[j]}), V1_CATEGORY)) for j in keys}
    print("  each job alone:", {j: f"+{v['fixed']}/-{v['broken']} (new unsafe {v['new_unsafe']})" for j, v in only.items()})
    print("\nJSON:", json.dumps({"model": args.model, "format": args.format, "dtype": args.dtype, "thresholds": th}))


if __name__ == "__main__":
    main()
