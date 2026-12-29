"""Paired comparison of two extractors on the same labeled set.

    python compare.py --selftest
    python compare.py --split dev --baseline rule_based_extractor:extract --candidate other_module:extract
    python compare.py --split test2 --baseline rule_based_extractor:extract --candidate other_module:extract --final

PRE-REGISTERED DECISION RULE (written 2026-10-10, before any extractor other than v1 existed)
  A candidate is preferred over the baseline only if, on EVERY frozen set it is run on:
    1. its unsafe-example count is no higher than the baseline's, AND
    2. it fixes more examples than it breaks, where fixes/breaks are flips of "fully correct" between the
       two extractors on the same example.
  The exact McNemar p-value is reported but is NOT part of the rule: with sets this small it rarely
  reaches 0.05 (at least 6 discordant pairs, all in one direction, are needed). When the rule is not met
  the outcome is "not preferred", and a set that cannot separate the arms is reported as inconclusive,
  never as a tie. Flagged examples are outside the rule and reported apart. The final call is the owner's.
  dev and dev2 are development sets: the same tables are printed for diagnosis, but they are not evidence.

Frozen sets (test, test2) are gated exactly as in evaluate.py: frozen first, --final, every run logged.
"""
import argparse
import collections
import contextlib
import io
import math
import os
import sys

import evaluate
import protocol

MIN_DISCORDANT_FOR_P05 = 6   # 2 * 0.5**6 = 0.031 < 0.05, while 5 pairs give 0.0625


def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the discordant counts b and c."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def pair_up(ref_results, cand_results):
    """Pair results for the same records. Flagged examples are set aside."""
    if len(ref_results) != len(cand_results) or any(a["id"] != b["id"] for a, b in zip(ref_results, cand_results)):
        raise ValueError("the two result lists do not cover the same examples in the same order")
    pairs = collections.defaultdict(list)
    flagged = []
    for a, b in zip(ref_results, cand_results):
        if a["flags"]:
            flagged.append((a, b))
            continue
        pairs["all"].append((a, b))
        if a["fully_correct"] and b["fully_correct"]:
            pairs["both_ok"].append((a, b))
        elif b["fully_correct"]:
            pairs["fixed"].append((a, b))
        elif a["fully_correct"]:
            pairs["broken"].append((a, b))
        else:
            pairs["neither"].append((a, b))
        if b["unsafe"] and not a["unsafe"]:
            pairs["new_unsafe"].append((a, b))
        if a["unsafe"] and not b["unsafe"]:
            pairs["removed_unsafe"].append((a, b))
    pairs["flagged"] = flagged
    return pairs


def verdict(pairs):
    fixed, broken = len(pairs["fixed"]), len(pairs["broken"])
    unsafe_ref = sum(a["unsafe"] for a, _ in pairs["all"])
    unsafe_cand = sum(b["unsafe"] for _, b in pairs["all"])
    unsafe_ok = unsafe_cand <= unsafe_ref
    more_fixed = fixed > broken
    return {"n": len(pairs["all"]), "fixed": fixed, "broken": broken, "unsafe_ref": unsafe_ref,
            "unsafe_cand": unsafe_cand, "unsafe_ok": unsafe_ok, "more_fixed": more_fixed,
            "meets": unsafe_ok and more_fixed, "discordant": fixed + broken, "p": mcnemar_exact(broken, fixed)}


def _describe(a, b):
    line = f'[{a["id"]}] ({a["tag"]}, {a["source"]}) "{a["utterance"]}"'
    return (f"  {line}\n      gold={evaluate.show_pred(a['gold'])}\n"
            f"      baseline={evaluate.show_pred(a['pred'])}\n      candidate={evaluate.show_pred(b['pred'])}")


def print_comparison(base_label, cand_label, data_label, development, pairs, max_list):
    v = verdict(pairs)
    n = v["n"]
    fully_ref = sum(a["fully_correct"] for a, _ in pairs["all"])
    fully_cand = sum(b["fully_correct"] for _, b in pairs["all"])
    print(f"Baseline:  {base_label}\nCandidate: {cand_label}\nData:      {data_label}")
    print(f"Examples:  {n} headline + {len(pairs['flagged'])} flagged (flagged are outside the rule)")
    if development:
        print("NOTE: development set. These tables are for diagnosis only, not evidence for the decision rule.")

    print("\n== Each extractor (headline examples) ==")
    print(f"  baseline : unsafe {evaluate.ratio(v['unsafe_ref'], n)}   fully correct {evaluate.ratio(fully_ref, n)}")
    print(f"  candidate: unsafe {evaluate.ratio(v['unsafe_cand'], n)}   fully correct {evaluate.ratio(fully_cand, n)}")

    print("\n== Paired outcomes (fully correct) ==")
    print(f"  both correct {len(pairs['both_ok'])} | fixed by candidate {v['fixed']} | "
          f"broken by candidate {v['broken']} | neither {len(pairs['neither'])}")
    note = ("" if v["discordant"] >= MIN_DISCORDANT_FOR_P05 else
            f"; fewer than {MIN_DISCORDANT_FOR_P05} discordant pairs, so p < 0.05 is unreachable on this set")
    print(f"  McNemar exact p = {v['p']:.4f} ({v['discordant']} discordant pairs{note})")
    print(f"  unsafe only in candidate: {len(pairs['new_unsafe'])} | unsafe only in baseline: {len(pairs['removed_unsafe'])}")

    print("\n== Pre-registered rule on this set ==")
    print(f"  1. unsafe(candidate) <= unsafe(baseline): {'PASS' if v['unsafe_ok'] else 'FAIL'} "
          f"({v['unsafe_cand']} vs {v['unsafe_ref']})")
    print(f"  2. fixed > broken:                        {'PASS' if v['more_fixed'] else 'FAIL'} "
          f"({v['fixed']} vs {v['broken']})")
    print(f"  => rule {'MET' if v['meets'] else 'NOT MET'} on this set"
          + ("" if v["discordant"] >= MIN_DISCORDANT_FOR_P05 else " (inconclusive: too few differences to separate the arms)"))

    for title, keyfn in (("origin", lambda a: evaluate.origin_of(a["source"])), ("tag", lambda a: a["tag"])):
        groups = collections.defaultdict(lambda: [0, 0, 0])
        for a, b in pairs["all"]:
            g = groups[keyfn(a)]
            g[0] += 1
            g[1] += (not a["fully_correct"]) and b["fully_correct"]
            g[2] += a["fully_correct"] and (not b["fully_correct"])
        shown = {k: g for k, g in groups.items() if title == "origin" or g[1] or g[2]}
        if shown:
            print(f"\n== By {title} (n, fixed, broken) ==")
            for k in sorted(shown):
                print(f"  {k:28}{shown[k][0]:>4}{shown[k][1]:>6}{shown[k][2]:>6}")

    for title, key in (("Fixed by the candidate", "fixed"), ("Broken by the candidate", "broken"),
                       ("Unsafe only in the candidate", "new_unsafe")):
        rows = pairs[key]
        if rows:
            print(f"\n== {title}: {len(rows)} ==")
            for a, b in rows[:max_list]:
                print(_describe(a, b))
            if len(rows) > max_list:
                print(f"  ... {len(rows) - max_list} more (use --max-list)")

    if pairs["flagged"]:
        ua = sum(a["unsafe"] for a, _ in pairs["flagged"])
        ub = sum(b["unsafe"] for _, b in pairs["flagged"])
        print(f"\n== Flagged examples: {len(pairs['flagged'])} (unsafe: baseline {ua}, candidate {ub}) ==")


# ---------------------------------------------------------------- self-test

def selftest():
    checks = []

    def check(name, ok):
        checks.append((name, bool(ok)))

    # exact McNemar against hand-computed values
    cases = [((0, 0), 1.0), ((0, 5), 0.0625), ((5, 0), 0.0625), ((1, 4), 0.375), ((3, 3), 1.0),
             ((0, 6), 0.03125), ((2, 10), 0.0385742), ((50, 50), 1.0)]
    bad = [(args, want, mcnemar_exact(*args)) for args, want in cases if abs(mcnemar_exact(*args) - want) > 1e-6]
    check(f"exact McNemar matches hand-computed values ({len(cases)} cases)", not bad)
    check("six one-sided discordant pairs is the smallest count that can reach p < 0.05",
          mcnemar_exact(0, MIN_DISCORDANT_FOR_P05) < 0.05 <= mcnemar_exact(0, MIN_DISCORDANT_FOR_P05 - 1))

    # fake extractors against the real dev set
    records = evaluate.load_examples(evaluate.DATA_FILES["dev"])
    n = len(records)
    run = lambda ext: [evaluate.score_example(r, ext) for r in records]
    res_expense = run(evaluate._always_expense(records))
    res_oracle = run(evaluate._oracle(records))
    res_false = run(evaluate._always_false(records))

    v = verdict(pair_up(res_expense, res_oracle))
    check("always_expense -> oracle: every example fixed, none broken, unsafe 30 -> 0, rule MET",
          v["fixed"] == n and v["broken"] == 0 and v["unsafe_ref"] == 30 and v["unsafe_cand"] == 0 and v["meets"])
    v = verdict(pair_up(res_oracle, res_expense))
    check("oracle -> always_expense (reversed): all broken, unsafe 0 -> 30, rule NOT met",
          v["broken"] == n and v["fixed"] == 0 and v["unsafe_cand"] == 30 and not v["meets"])
    v = verdict(pair_up(res_oracle, res_oracle))
    check("identical extractors: nothing fixed or broken, p = 1, rule NOT met (not preferred, not a win)",
          v["fixed"] == 0 and v["broken"] == 0 and v["p"] == 1.0 and not v["meets"])

    # a candidate that fixes more than it breaks but adds an unsafe output must fail the rule
    def rec(i, txn, flags=None, source="claude_draft"):
        exp = {"is_transaction": txn}
        if txn:
            exp.update(type="expense", amount=10, category=None, description=None, date="today", merchant=None)
        r = {"id": f"s-{i}", "tag": "clean", "source": source, "utterance": f"u{i}", "expected": exp}
        if flags:
            r["flags"] = flags
        return r

    synth = [rec(1, True), rec(2, True), rec(3, False), rec(4, False), rec(5, True, flags=["out_of_scope_currency"])]
    right = {"is_transaction": True, "type": "expense", "amount": 10, "category": None, "date": "today", "merchant": None}
    base = lambda u: {"is_transaction": False}
    cand = lambda u: right if u in ("u1", "u2", "u3", "u5") else {"is_transaction": False}   # fixes u1,u2; fabricates u3
    pr = pair_up([evaluate.score_example(r, base) for r in synth], [evaluate.score_example(r, cand) for r in synth])
    v = verdict(pr)
    check("fixes 2, breaks 1, but adds an unsafe output -> rule NOT met although fixed > broken",
          v["fixed"] == 2 and v["broken"] == 1 and v["more_fixed"] and not v["unsafe_ok"] and not v["meets"])
    check("flagged example is set aside: not in the headline counts, kept in the flagged list",
          v["n"] == 4 and len(pr["flagged"]) == 1)

    # misaligned inputs are rejected
    try:
        pair_up(res_expense, res_oracle[::-1])
        misaligned_rejected = False
    except ValueError:
        misaligned_rejected = True
    check("results for different examples or a different order are rejected", misaligned_rejected)

    # the printed report must not crash and must state the rule outcome
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            print_comparison("a", "b", "dev", True, pair_up(res_expense, res_oracle), 5)
            print_comparison("a", "b", "synthetic", False, pr, 5)
        out = buf.getvalue()
        printed = "rule MET" in out and "rule NOT MET" in out and "development set" in out
    except Exception:
        printed = False
    check("print_comparison runs and reports MET / NOT MET and the development-set note", printed)

    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    failed = [name for name, ok in checks if not ok]
    if bad:
        print("  mcnemar mismatches:", bad)
    print(f"\n{len(checks) - len(failed)}/{len(checks)} compare self-test checks passed"
          + ("" if not failed else "; FAILED: " + "; ".join(failed)))
    return 0 if not failed else 1


# ---------------------------------------------------------------- command line

def main():
    parser = argparse.ArgumentParser(description="Paired comparison of two extractors on one labeled set.")
    parser.add_argument("--split", choices=sorted(evaluate.DATA_FILES), default="dev")
    parser.add_argument("--data", help="path to a dataset json (overrides --split; frozen sets are still "
                                       "recognised by their content)")
    parser.add_argument("--baseline", help="always_false | always_expense | oracle | module:function")
    parser.add_argument("--candidate", help="same forms as --baseline")
    parser.add_argument("--max-list", type=int, default=25, help="how many examples to list per section")
    parser.add_argument("--final", action="store_true", help="required to run a frozen set (test, test2)")
    parser.add_argument("--selftest", action="store_true", help="check this tool itself (uses dev)")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass
    if args.selftest:
        sys.exit(selftest())
    if not (args.baseline and args.candidate):
        parser.error("--baseline and --candidate are required (or use --selftest)")

    path = args.data or evaluate.DATA_FILES[args.split]
    if not os.path.exists(path):
        sys.exit(f"{path} does not exist.")
    specs = [(args.baseline, protocol.code_hash(args.baseline)), (args.candidate, protocol.code_hash(args.candidate))]
    try:
        gate = protocol.check_gate(path, args.final, specs)
    except protocol.ProtocolError as exc:
        sys.exit(f"Refusing to run: {exc}")
    for warning in gate.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    records = evaluate.load_examples(path)
    extractors = [evaluate.build_extractor(spec, records) for spec, _ in specs]
    results = [[evaluate.score_example(r, extract) for r in records] for extract in extractors]
    development = not gate.gated
    print_comparison(args.baseline, args.candidate, os.path.basename(path), development,
                     pair_up(results[0], results[1]), args.max_list)
    if gate.gated:
        for spec, code_h in specs:
            protocol.record_run(gate.key, gate.data_hash, spec, code_h)


if __name__ == "__main__":
    main()
