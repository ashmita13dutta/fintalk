"""Evaluator for the transaction-creation extraction baseline.

Run from research/nlu_baseline/:
    python evaluate.py --selftest
    python evaluate.py --split dev --extractor always_false
    python evaluate.py --split dev --extractor rule_based_extractor:extract
    python evaluate.py --freeze test2 --note "labels reviewed by the owner"
    python evaluate.py --split test2 --extractor rule_based_extractor:extract --final

Splits: dev and dev2 are for development. test (already looked at once) and test2 (blind) are frozen
evaluation sets: they must be frozen first, need --final, and every run is logged (see protocol.py).

An extractor is a function extract(utterance: str) -> dict:
    {"is_transaction": False}
    {"is_transaction": True, "type": ..., "amount": ..., "category": ..., "date": ..., "merchant": ...}
Missing keys count as None; extra keys (for example description) are ignored.

Scoring rules:
  1. Fields are scored only on true positives (extractor and gold both say "transaction").
  2. Per field, exactly one outcome:
       correct      gold and prediction match
       abstained    gold null, prediction null              (fine: triggers a clarification question)
       missed       gold has a value, prediction null       (fine: triggers a clarification question)
       wrong_value  both non-null but different            (UNSAFE)
       invented     gold null, prediction non-null          (UNSAFE)
     Null means Python None only; 0 and "" are values.
  3. Strings compare case-insensitively after strip. amount compares numerically and must be a
     number (a string such as "200" is wrong_value). description is not scored.
  4. Examples with a non-empty "flags" list are excluded from headline numbers and reported apart.
  5. Headline metric is the unsafe-example rate: examples with a fabricated transaction (FP) or any
     wrong_value / invented field. Accuracy is printed, but never as the only number.
"""
import argparse
import collections
import contextlib
import importlib
import io
import json
import os
import sys

import protocol

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_FILES = {
    "dev": os.path.join(HERE, "dataset_dev.json"),
    "dev2": os.path.join(HERE, "dataset_dev2.json"),      # human development batch (not frozen)
    "test": os.path.join(HERE, "dataset_test.json"),      # frozen; v1 has already been scored on it
    "test2": os.path.join(HERE, "dataset_test2.json"),    # frozen; blind until 2026-10-13, then read
    "test3": os.path.join(HERE, "dataset_test3.json"),    # frozen; blind (simulated personas, new scenarios)
}

FIELDS = ["type", "amount", "category", "date", "merchant"]  # description is recorded, not scored
OUTCOMES = ["correct", "abstained", "missed", "wrong_value", "invented"]
UNSAFE_OUTCOMES = ("wrong_value", "invented")
OK_OUTCOMES = ("correct", "abstained")


# ---------------------------------------------------------------- loading and built-in extractors

def load_examples(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["examples"]


def _always_false(records):
    return lambda utterance: {"is_transaction": False}


def _always_expense(records):
    return lambda utterance: {"is_transaction": True, "type": "expense", "amount": None,
                              "category": None, "date": "today", "merchant": None}


def _oracle(records):
    gold = {r["utterance"]: r["expected"] for r in records}
    return lambda utterance: dict(gold[utterance])


BUILTIN = {"always_false": _always_false, "always_expense": _always_expense, "oracle": _oracle}


def build_extractor(spec, records):
    if spec in BUILTIN:
        return BUILTIN[spec](records)
    if ":" not in spec:
        sys.exit(f"Unknown extractor {spec!r}. Use one of {sorted(BUILTIN)} or module:function.")
    module_name, func_name = spec.split(":", 1)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    module = importlib.import_module(module_name)
    if not hasattr(module, func_name):
        sys.exit(f"Module {module_name!r} has no function {func_name!r}.")
    return getattr(module, func_name)


# ---------------------------------------------------------------- scoring

def norm(value):
    return value.strip().lower() if isinstance(value, str) else value


def values_equal(field, gold, pred):
    if field == "amount":
        if isinstance(pred, bool) or not isinstance(pred, (int, float)):
            return False
        return float(gold) == float(pred)
    return norm(gold) == norm(pred)


def score_field(field, gold, pred):
    """One of: correct, abstained, missed, wrong_value, invented. Null means None only."""
    if gold is None:
        return "abstained" if pred is None else "invented"
    if pred is None:
        return "missed"
    return "correct" if values_equal(field, gold, pred) else "wrong_value"


def check_prediction(pred):
    """Return an error string if the extractor output breaks the contract, else None."""
    if not isinstance(pred, dict):
        return f"returned {type(pred).__name__}, expected dict"
    if not isinstance(pred.get("is_transaction"), bool):
        return "missing or non-bool is_transaction"
    return None


def score_example(record, extract):
    gold = record["expected"]
    try:
        pred = extract(record["utterance"])
        error = check_prediction(pred)
    except Exception as exc:  # a crashing extractor must not kill the run
        pred, error = None, f"{type(exc).__name__}: {exc}"
    if error:
        pred = {"is_transaction": False}  # an error never fabricates a transaction

    gold_txn, pred_txn = gold["is_transaction"], pred["is_transaction"]
    if gold_txn:
        op = "TP" if pred_txn else "FN"
    else:
        op = "FP" if pred_txn else "TN"

    fields = {}
    if op == "TP":
        for f in FIELDS:
            fields[f] = score_field(f, gold.get(f), pred.get(f))

    unsafe = op == "FP" or any(o in UNSAFE_OUTCOMES for o in fields.values())
    fully_correct = error is None and (
        op == "TN" or (op == "TP" and all(o in OK_OUTCOMES for o in fields.values())))
    return {"id": record["id"], "tag": record["tag"], "source": record.get("source", "?"),
            "amount_form": record.get("amount_form", "?"), "flags": record.get("flags") or [],
            "utterance": record["utterance"], "op": op, "fields": fields, "unsafe": unsafe,
            "fully_correct": fully_correct, "error": error, "gold": gold, "pred": pred}


class Stats:
    def __init__(self):
        self.n = 0
        self.op = collections.Counter()
        self.fields = {f: collections.Counter() for f in FIELDS}
        self.unsafe = 0
        self.fully_correct = 0
        self.errors = 0

    def add(self, r):
        self.n += 1
        self.op[r["op"]] += 1
        for f, outcome in r["fields"].items():
            self.fields[f][outcome] += 1
        self.unsafe += r["unsafe"]
        self.fully_correct += r["fully_correct"]
        self.errors += r["error"] is not None


def aggregate(results):
    """Headline stats and per-tag stats over unflagged examples; flagged ones returned apart."""
    head, per_tag, flagged = Stats(), collections.defaultdict(Stats), []
    for r in results:
        if r["flags"]:
            flagged.append(r)
            continue
        head.add(r)
        per_tag[r["tag"]].add(r)
    return head, per_tag, flagged


def origin_of(source):
    """'model' for text written by a language model, else 'human'. Rule: the source `claude_draft` and
    any source ending in _gemini, _gpt, _claude or _llm are model-written; everything else is a person."""
    return "model" if source == "claude_draft" or source.endswith(("_gemini", "_gpt", "_claude", "_llm")) else "human"


def aggregate_by(results, keyfn):
    """Stats per group over the unflagged examples, keyed by keyfn(result)."""
    groups = collections.defaultdict(Stats)
    for r in results:
        if not r["flags"]:
            groups[keyfn(r)].add(r)
    return groups


# ---------------------------------------------------------------- reporting

def pct(k, n):
    return f"{k / n:.1%}" if n else "n/a"


def ratio(k, n):
    return f"{k}/{n} ({pct(k, n)})"


def show_pred(pred):
    if not pred.get("is_transaction"):
        return "not-a-transaction"
    return "transaction " + ", ".join(f"{f}={pred.get(f)!r}" for f in FIELDS)


def print_failure(r):
    marker = "UNSAFE" if r["unsafe"] else "not unsafe"
    print(f'[{r["id"]}] ({r["tag"]}) "{r["utterance"]}"  <{marker}>')
    if r["error"]:
        print(f"    ERROR: {r['error']}")
    if r["op"] in ("FP", "FN"):
        kind = "fabricated a transaction" if r["op"] == "FP" else "missed a transaction"
        print(f"    operation {r['op']}: {kind}; gold={show_pred(r['gold'])}; pred={show_pred(r['pred'])}")
    for f, outcome in r["fields"].items():
        if outcome not in OK_OUTCOMES:
            print(f"    {f}: gold={r['gold'].get(f)!r} pred={r['pred'].get(f)!r} -> {outcome}")


def print_report(label, source, results, max_failures):
    head, per_tag, flagged = aggregate(results)
    errors = sum(r["error"] is not None for r in results)
    print(f"Extractor: {label}")
    print(f"Data:      {source}")
    print(f"Examples:  {len(results)} = {head.n} headline + {len(flagged)} flagged (flagged are excluded below)")
    if errors:
        print(f"!! {errors} extractor errors (crash or malformed output), scored as not-a-transaction")

    tp, tn, fp, fn = (head.op[k] for k in ("TP", "TN", "FP", "FN"))
    print("\n== Operation: is this a transaction? ==")
    print(f"  TP={tp}  TN={tn}  FP={fp} (fabricated transaction, UNSAFE)  FN={fn} (missed transaction)")
    print(f"  accuracy={pct(tp + tn, head.n)}  precision={pct(tp, tp + fp)}  recall={pct(tp, tp + fn)}")

    print(f"\n== Fields (scored on the {tp} true positives only) ==")
    print(f"  {'field':10}" + "".join(f"{o:>13}" for o in OUTCOMES) + f"{'unsafe rate':>14}")
    for f in FIELDS:
        c = head.fields[f]
        n = sum(c.values())
        bad = sum(c[o] for o in UNSAFE_OUTCOMES)
        print(f"  {f:10}" + "".join(f"{c[o]:>13}" for o in OUTCOMES) + f"{pct(bad, n):>14}")

    print("\n== Headline ==")
    print(f"  unsafe examples (FP, wrong_value or invented): {ratio(head.unsafe, head.n)}")
    print(f"  fully correct examples:                        {ratio(head.fully_correct, head.n)}")

    print("\n== Per tag (headline examples; counts, because n is small) ==")
    print(f"  {'tag':28}{'n':>4}{'FP':>5}{'FN':>5}{'unsafe':>8}{'fully correct':>15}")
    for tag in sorted(per_tag):
        s = per_tag[tag]
        print(f"  {tag:28}{s.n:>4}{s.op['FP']:>5}{s.op['FN']:>5}{s.unsafe:>8}{s.fully_correct:>15}")

    for title, keyfn in (("source", lambda r: r["source"]), ("origin", lambda r: origin_of(r["source"]))):
        groups = aggregate_by(results, keyfn)
        if len(groups) > 1:
            print(f"\n== By {title} (headline examples) ==")
            print(f"  {title:28}{'n':>4}{'FP':>5}{'FN':>5}{'unsafe':>8}{'fully correct':>15}")
            for name in sorted(groups):
                s = groups[name]
                print(f"  {name:28}{s.n:>4}{s.op['FP']:>5}{s.op['FN']:>5}{s.unsafe:>8}{s.fully_correct:>15}")

    failures = [r for r in results if not r["flags"] and not r["fully_correct"]]
    print(f"\n== Failures: {len(failures)} headline examples not fully correct ==")
    shown = failures if max_failures < 0 else failures[:max_failures]
    for r in shown:
        print_failure(r)
    if len(shown) < len(failures):
        print(f"  ... {len(failures) - len(shown)} more (use --max-failures -1 to show all)")

    if flagged:
        print(f"\n== Flagged examples: {len(flagged)} (reported apart, excluded from headline) ==")
        by_flag = collections.Counter(f for r in flagged for f in r["flags"])
        print("  by flag: " + ", ".join(f"{k}={v}" for k, v in sorted(by_flag.items())))
        for r in flagged:
            bad = [f"{f}={o}" for f, o in r["fields"].items() if o not in OK_OUTCOMES]
            print(f"  [{r['id']}] {','.join(r['flags'])}: op={r['op']}"
                  + (f", {' '.join(bad)}" if bad else "") + (", UNSAFE" if r["unsafe"] else ""))


# ---------------------------------------------------------------- self-test

def selftest():
    """Check the evaluator against fake extractors whose scores can be predicted from the gold labels."""
    records = load_examples(DATA_FILES["dev"])
    gold_txn = [r for r in records if r["expected"]["is_transaction"]]
    gold_non = [r for r in records if not r["expected"]["is_transaction"]]
    gold = {r["utterance"]: r["expected"] for r in records}
    checks = []

    def check(name, ok):
        checks.append((name, bool(ok)))

    def head(extract, recs=records):
        return aggregate([score_example(r, extract) for r in recs])[0]

    def oracle_with(target, change):
        def extract(utterance):
            pred = dict(gold[utterance])
            if utterance == target:
                change(pred)
            return pred
        return extract

    def first(pred_fn):
        return next(r for r in records if pred_fn(r["expected"]))["utterance"]

    # A, B, C: fake extractors with predictable scores
    h = head(_always_false(records))
    check("A always_false: TP=0, TN=#non-txn, FN=#txn, FP=0, unsafe=0",
          h.op["TP"] == 0 and h.op["TN"] == len(gold_non) and h.op["FN"] == len(gold_txn)
          and h.op["FP"] == 0 and h.unsafe == 0)

    h = head(_always_expense(records))
    n_expense = sum(r["expected"]["type"] == "expense" for r in gold_txn)
    n_today = sum(r["expected"]["date"] == "today" for r in gold_txn)
    n_amount_null = sum(r["expected"]["amount"] is None for r in gold_txn)
    check("B always_expense: TP=#txn, FP=#non-txn, every FP counted unsafe",
          h.op["TP"] == len(gold_txn) and h.op["FP"] == len(gold_non) and h.unsafe >= len(gold_non))
    check("B: type correct=#gold expense, wrong_value=#gold income",
          h.fields["type"]["correct"] == n_expense
          and h.fields["type"]["wrong_value"] == len(gold_txn) - n_expense)
    check("B: date correct=#gold today, rest wrong_value",
          h.fields["date"]["correct"] == n_today
          and h.fields["date"]["wrong_value"] == len(gold_txn) - n_today)
    check("B: amount abstained=#gold-null, rest missed",
          h.fields["amount"]["abstained"] == n_amount_null
          and h.fields["amount"]["missed"] == len(gold_txn) - n_amount_null)

    h = head(_oracle(records))
    check("C oracle: every example fully correct, 0 unsafe, 0 errors",
          h.fully_correct == len(records) and h.unsafe == 0 and h.errors == 0
          and h.op["TP"] == len(gold_txn) and h.op["TN"] == len(gold_non))

    # mutations of the oracle: the evaluator must catch exactly one injected error each
    t = first(lambda g: g["is_transaction"] and g["amount"] is not None)
    h = head(oracle_with(t, lambda p: p.update(amount=p["amount"] * 10)))
    check("mutation: amount x10 -> exactly 1 wrong_value on amount, 1 unsafe example",
          h.fields["amount"]["wrong_value"] == 1 and h.unsafe == 1
          and sum(h.fields[f]["wrong_value"] + h.fields[f]["invented"] for f in FIELDS) == 1)

    t = first(lambda g: not g["is_transaction"])
    h = head(oracle_with(t, lambda p: p.update(is_transaction=True, type="expense", amount=100,
                                                category=None, date="today", merchant=None)))
    check("mutation: non-transaction returned as transaction -> FP=1, 1 unsafe example",
          h.op["FP"] == 1 and h.unsafe == 1)

    t = first(lambda g: g["is_transaction"] and g["category"] is None)
    h = head(oracle_with(t, lambda p: p.update(category="food")))
    check("mutation: category filled where gold is null -> 1 invented, 1 unsafe example",
          h.fields["category"]["invented"] == 1 and h.unsafe == 1)

    t = first(lambda g: g["is_transaction"])
    h = head(oracle_with(t, lambda p: p.update(description="something else entirely")))
    check("mutation: description changed -> still fully correct (description not scored)",
          h.fully_correct == len(records) and h.unsafe == 0)

    t = first(lambda g: g["is_transaction"] and g["merchant"] is not None)
    h = head(oracle_with(t, lambda p: p.update(merchant="  " + p["merchant"].upper() + " ")))
    check("mutation: merchant upper-cased and padded -> still correct",
          h.fully_correct == len(records))

    # robustness
    def crash(utterance):
        raise RuntimeError("boom")

    h = head(crash)
    check("crashing extractor: no exception escapes, errors=n, nothing fabricated, nothing fully correct",
          h.errors == len(records) and h.op["FP"] == 0 and h.op["TP"] == 0 and h.fully_correct == 0)
    check("extractor returning {} -> errors=n", head(lambda u: {}).errors == len(records))
    check("extractor returning a string -> errors=n", head(lambda u: "yes").errors == len(records))

    # score_field edge cases
    unit = [
        (("amount", 200, "200"), "wrong_value"),
        (("amount", None, 0), "invented"),
        (("amount", 2500, 2500.0), "correct"),
        (("amount", 1, True), "wrong_value"),
        (("merchant", "Swiggy", " swiggy "), "correct"),
        (("merchant", None, ""), "invented"),
        (("category", None, None), "abstained"),
        (("category", "food", None), "missed"),
        (("category", "food", "other"), "wrong_value"),
    ]
    bad_units = [(args, want, score_field(*args)) for args, want in unit if score_field(*args) != want]
    check(f"score_field edge cases ({len(unit)} cases)", not bad_units)

    # flagged branch, on a synthetic dataset (dev has no flagged examples)
    synth = [
        {"id": "s-1", "tag": "clean", "utterance": "u1", "expected": {"is_transaction": False}},
        {"id": "s-2", "tag": "clean", "flags": ["out_of_scope_currency"], "utterance": "u2",
         "expected": {"is_transaction": True, "type": "expense", "amount": 5, "category": None,
                      "description": None, "date": "today", "merchant": None}},
    ]
    results = [score_example(r, _oracle(synth)) for r in synth]
    h, per_tag, flagged = aggregate(results)
    check("flagged example excluded from headline and per-tag, reported apart",
          h.n == 1 and per_tag["clean"].n == 1 and len(flagged) == 1)

    # origin and per-source grouping
    origin_cases = {"claude_draft": "model", "outside_gemini": "model", "outside_x_llm": "model",
                    "outside_rahul": "human", "outside_human": "human", "?": "human"}
    bad_origin = {s: (origin_of(s), want) for s, want in origin_cases.items() if origin_of(s) != want}
    check(f"origin_of classifies sources as human or model ({len(origin_cases)} cases)", not bad_origin)
    mixed = [
        {"id": "m-1", "tag": "clean", "source": "claude_draft", "utterance": "u1", "expected": {"is_transaction": False}},
        {"id": "m-2", "tag": "clean", "source": "outside_rahul", "utterance": "u2", "expected": {"is_transaction": False}},
        {"id": "m-3", "tag": "clean", "source": "outside_rahul", "utterance": "u3", "expected": {"is_transaction": False}},
        {"id": "m-4", "tag": "clean", "source": "outside_gemini", "flags": ["x"], "utterance": "u4",
         "expected": {"is_transaction": False}},
    ]
    mixed_results = [score_example(r, _always_expense(mixed)) for r in mixed]
    by_src = aggregate_by(mixed_results, lambda r: r["source"])
    by_org = aggregate_by(mixed_results, lambda r: origin_of(r["source"]))
    check("aggregate_by groups unflagged examples by source and by origin; flagged ones are left out",
          by_src["claude_draft"].n == 1 and by_src["outside_rahul"].n == 2 and "outside_gemini" not in by_src
          and by_org["human"].n == 2 and by_org["model"].n == 1 and by_src["outside_rahul"].op["FP"] == 2)
    check("score_example carries the record's source through", mixed_results[0]["source"] == "claude_draft")

    # the report itself must not crash (non-ASCII, flagged section, failures section)
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            print_report("always_expense", "dev", [score_example(r, _always_expense(records)) for r in records], 40)
            print_report("synthetic", "synthetic", results, 40)
        printed = True
    except Exception as exc:
        printed = False
        bad_units.append(("print_report", "no exception", repr(exc)))
    check("print_report runs without error (headline, failures and flagged sections)", printed)

    width = max(len(name) for name, _ in checks)
    for name, ok in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}")
    failed = [name for name, ok in checks if not ok]
    if bad_units:
        print("  details:", bad_units)
    print(f"\n{len(checks) - len(failed)}/{len(checks)} self-test checks passed"
          + ("" if not failed else "; FAILED: " + "; ".join(failed)))
    return 0 if not failed else 1


# ---------------------------------------------------------------- command line

def do_freeze(split, note):
    path = DATA_FILES[split]
    if not os.path.exists(path):
        sys.exit(f"{os.path.basename(path)} does not exist yet, so it cannot be frozen.")
    try:
        status, entry = protocol.freeze(path, note)
    except protocol.ProtocolError as exc:
        sys.exit(f"Cannot freeze: {exc}")
    key = os.path.basename(path)
    if status == "unchanged":
        print(f"{key} is already frozen with this content (sha256 {entry['sha256'][:12]}, {entry['frozen_at']}).")
    else:
        print(f"Frozen {key}: sha256 {entry['sha256'][:12]}, recorded in {os.path.basename(protocol.REGISTRY)}.")
        print("It now needs --final to run, every run is logged, and any edit must be re-frozen with a note.")


def do_retire(split, note):
    path = DATA_FILES[split]
    try:
        status, entry = protocol.retire(path, note)
    except protocol.ProtocolError as exc:
        sys.exit(f"Cannot retire: {exc}")
    key = os.path.basename(path)
    if status == "unchanged":
        print(f"{key} is already retired ({entry['retired']['at']}).")
    else:
        print(f"Retired {key}. It is no longer a held-out set: it can be used for development, and no longer needs --final.")


def main():
    parser = argparse.ArgumentParser(description="Score an extractor on the labeled utterances.")
    parser.add_argument("--split", choices=sorted(DATA_FILES), default="dev")
    parser.add_argument("--data", help="path to a dataset json (overrides --split; frozen sets are still "
                                       "recognised by their content)")
    parser.add_argument("--extractor", help="always_false | always_expense | oracle | module:function")
    parser.add_argument("--max-failures", type=int, default=40,
                        help="how many failures to list (-1 = all, 0 = none)")
    parser.add_argument("--final", action="store_true", help="required to run a frozen set (test, test2)")
    parser.add_argument("--freeze", choices=["test", "test2", "test3"],
                        help="record the current hash of a frozen set (needed before it can be run)")
    parser.add_argument("--retire", choices=["test", "test2", "test3"],
                        help="declare a frozen set no longer held out (its failures were read); needs --note")
    parser.add_argument("--note", default="", help="why the set is being frozen, re-frozen or retired")
    parser.add_argument("--selftest", action="store_true", help="check the evaluator itself (uses dev)")
    args = parser.parse_args()

    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except AttributeError:
        pass

    if args.selftest:
        sys.exit(selftest())
    if args.freeze:
        do_freeze(args.freeze, args.note)
        return
    if args.retire:
        if not args.note:
            parser.error("--retire needs a --note saying why")
        do_retire(args.retire, args.note)
        return
    if not args.extractor:
        parser.error("--extractor is required (or use --selftest / --freeze)")

    path = args.data or DATA_FILES[args.split]
    if not os.path.exists(path):
        sys.exit(f"{path} does not exist.")
    code_h = protocol.code_hash(args.extractor)
    try:
        gate = protocol.check_gate(path, args.final, [(args.extractor, code_h)])
    except protocol.ProtocolError as exc:
        sys.exit(f"Refusing to run: {exc}")
    for warning in gate.warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    records = load_examples(path)
    extract = build_extractor(args.extractor, records)
    results = [score_example(r, extract) for r in records]
    print_report(args.extractor, os.path.basename(path), results, args.max_failures)
    if gate.gated:
        protocol.record_run(gate.key, gate.data_hash, args.extractor, code_h)


if __name__ == "__main__":
    main()
