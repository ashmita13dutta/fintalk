"""Run several extractors ONCE on one labeled set and compare every ordered pair against the pre-registered rule.

    python compare_all.py --split dev --extractors always_expense always_false oracle
    python compare_all.py --split test2 --extractors rule_based_extractor:extract rules_v11:extract c2_hybrid:extract --final

Each extractor is run and logged exactly once (compare.py logs both extractors every time it is called, which
would clutter the audit trail when three extractors are compared pairwise). The first extractor listed is the
reference for the first block; every later extractor is then compared with each extractor listed before it, so
three extractors give three comparisons: 1 vs 2, 1 vs 3 and 2 vs 3. The decision rule is in compare.py.
Frozen sets (test, test2) are gated exactly as in evaluate.py.
"""
import argparse
import os
import sys

import compare
import evaluate
import protocol


def release_memory():
    """Give back the memory of a learned extractor before the next one is loaded (the extractors' own code is untouched)."""
    import gc
    c2 = sys.modules.get("c2_hybrid")
    if c2 is not None:
        c2._ENCODER.clear()
        c2._CACHE.clear()
        c2._MODEL = None
    llm = sys.modules.get("llm_scorer")
    if llm is not None:
        llm.release()
    gc.collect()


def main():
    ap = argparse.ArgumentParser(description="Run extractors once and compare every pair.")
    ap.add_argument("--split", choices=sorted(evaluate.DATA_FILES), default="dev")
    ap.add_argument("--data", help="path to a dataset json (overrides --split; frozen sets are still recognised by content)")
    ap.add_argument("--extractors", nargs="+", required=True, help="two or more extractor specs")
    ap.add_argument("--max-list", type=int, default=12, help="examples to list per section")
    ap.add_argument("--final", action="store_true", help="required to run a frozen set (test, test2)")
    args = ap.parse_args()
    if len(args.extractors) < 2:
        ap.error("give at least two extractors")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    path = args.data or evaluate.DATA_FILES[args.split]
    if not os.path.exists(path):
        sys.exit(f"{path} does not exist.")
    specs = [(spec, protocol.code_hash(spec)) for spec in args.extractors]
    try:
        gate = protocol.check_gate(path, args.final, specs)
    except protocol.ProtocolError as exc:
        sys.exit(f"Refusing to run: {exc}")
    for warning in gate.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    records = evaluate.load_examples(path)
    results = {}
    for spec, _ in specs:
        extract = evaluate.build_extractor(spec, records)
        prepare = getattr(sys.modules.get(spec.split(":")[0]), "prepare", None)
        if callable(prepare):
            prepare([r["utterance"] for r in records])          # optional batching hook; does not change what extract() returns
        results[spec] = [evaluate.score_example(r, extract) for r in records]
        release_memory()
    development = not gate.gated

    print(f"Data: {os.path.basename(path)} | {len(records)} examples | extractors run once each: {', '.join(args.extractors)}")
    print("\n== Summary (headline examples; flagged are outside the rule) ==")
    print(f"  {'extractor':34}{'n':>4}{'unsafe':>8}{'fully correct':>15}{'FP':>5}{'FN':>5}")
    for spec, _ in specs:
        head, _, flagged = evaluate.aggregate(results[spec])
        print(f"  {spec:34}{head.n:>4}{head.unsafe:>8}{head.fully_correct:>15}{head.op['FP']:>5}{head.op['FN']:>5}")
    for title, keyfn in (("origin", lambda r: evaluate.origin_of(r["source"])), ("amount_form", lambda r: r["amount_form"])):
        print(f"\n== Fully correct by {title} (n: " + ", ".join(f"{k}={v.n}" for k, v in sorted(evaluate.aggregate_by(results[specs[0][0]], keyfn).items())) + ") ==")
        for spec, _ in specs:
            g = evaluate.aggregate_by(results[spec], keyfn)
            print(f"  {spec:34}" + "  ".join(f"{k}: {v.fully_correct}/{v.n} (unsafe {v.unsafe})" for k, v in sorted(g.items())))

    for j in range(1, len(specs)):
        for i in range(j):
            print("\n" + "=" * 100)
            compare.print_comparison(specs[i][0], specs[j][0], os.path.basename(path), development,
                                     compare.pair_up(results[specs[i][0]], results[specs[j][0]]), args.max_list)

    if gate.gated:
        for spec, code_h in specs:
            protocol.record_run(gate.key, gate.data_hash, spec, code_h)


if __name__ == "__main__":
    main()
