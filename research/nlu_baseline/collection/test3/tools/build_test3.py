"""Merge the three blind annotators of test3 by majority, compare with the scenario cards, and write dataset_test3.json
(plus an owner review report). Prints COUNTS ONLY: the developer must not read the utterances before the candidates are frozen.

Provenance copy (restored 2026-10-22 from the session where it was run on 2026-10-14; the original lived in a scratchpad that was
cleaned). Logic unchanged; paths made relative to this file; `--check` added. The annotators' files were recovered from the
session's subagent transcripts (collection/test3/annotations/), and the shuffle in make_annotation_inputs3.py is seeded, so this
reproduces the frozen file byte for byte (`--check` verifies the SHA-256 against frozen_hashes.json).

    python build_test3.py            # dry run: counts only, writes nothing
    python build_test3.py --check    # also compares the built file with the frozen hash (writes nothing)
    python build_test3.py --write    # writes dataset_test3.json and collection/test3_review_report.md (refused once frozen)
"""
import hashlib, json, os, re, sys, collections

WRITE = "--write" in sys.argv
CHECK = "--check" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))                    # nlu_baseline/collection
BASE = os.path.abspath(os.path.join(ROOT, ".."))                          # nlu_baseline
ANN = os.path.abspath(os.path.join(HERE, "..", "annotations"))
INP = os.path.abspath(os.path.join(HERE, "..", "annotation_inputs"))
ANNOTATORS = {"A": "opus", "B": "sonnet", "C": "haiku"}

mapping = {m["n"]: m for m in json.load(open(os.path.join(INP, "mapping.json"), encoding="utf-8"))}
cards = {c["id"]: c for c in json.load(open(os.path.join(ROOT, "test3", "cards_test3.json"), encoding="utf-8"))["cards"]}

CATS = {"groceries", "transport", "food", "shopping", "utilities", "entertainment", "other", "salary", None}
FIXED = {"today", "yesterday", "day before yesterday", "last week", "last month"}
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]
WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
EXTENSION_CARDS = {"J6", "J10", "K4"}      # see the category guide extension of 2026-10-14 below
KNOWN_TAGS = {"clean", "paraphrase", "spelled_amount", "amount_format", "incomplete_amount", "incomplete_category",
              "ambiguous_quantity", "date_variant", "merchant", "income", "narrative_with_transaction", "asr_style",
              "self_correction", "split_bill", "query", "edit_delete", "narrative_filler", "non_event", "number_not_amount"}


def canon_date(d):
    if d is None:
        return None
    low = d.strip().lower()
    if low in FIXED:
        return low
    m = re.fullmatch(r"last (" + "|".join(WEEKDAYS) + ")", low)
    if m:
        return "last " + m.group(1).capitalize()
    m = re.fullmatch(r"(" + "|".join(MONTHS) + r")(?:\s+(\d{1,2})(?:st|nd|rd|th)?)?", low)
    if m:
        return m.group(1).capitalize() + (f" {int(m.group(2))}" if m.group(2) else "")
    return d.strip()


def canon_amount(a):
    if a is None:
        return None
    if isinstance(a, str):
        try:
            a = float(a.replace(",", ""))
        except ValueError:
            return "INVALID"
    if isinstance(a, bool):
        return "INVALID"
    return int(a) if float(a).is_integer() else float(a)


def low(v):
    return v.strip().lower() if isinstance(v, str) else v


# ---------------------------------------------------------------- load annotations
ann = {a: {r["n"]: r for r in json.load(open(os.path.join(ANN, f"annot_{a}_{ANNOTATORS[a]}.json"), encoding="utf-8"))} for a in "ABC"}
problems = []
for a in "ABC":
    if set(ann[a]) != set(mapping):
        problems.append(f"annotator {a} covers {len(ann[a])} of {len(mapping)} items")
if problems:
    print("PROBLEMS:", problems)
    sys.exit(1)


def norm(r):
    out = {"is_transaction": bool(r["is_transaction"])}
    if out["is_transaction"]:
        out.update(type=low(r.get("type")), amount=canon_amount(r.get("amount")), category=low(r.get("category")),
                   description=low(r.get("description")), date=canon_date(r.get("date")), merchant=r.get("merchant"),
                   flags=list(r.get("flags") or []))
    else:
        out["flags"] = list(r.get("flags") or [])
    return out


N = {a: {n: norm(r) for n, r in ann[a].items()} for a in "ABC"}
SCORED = ["type", "amount", "category", "date", "merchant"]


def vote(values):
    c = collections.Counter(values)
    top, k = c.most_common(1)[0]
    return top, k, len(values)


records = []
agree = {f: [0, 0] for f in ["is_transaction"] + SCORED}
for n in sorted(mapping):
    it = mapping[n]
    labs = [N[a][n] for a in "ABC"]
    tv, tk, _ = vote([l["is_transaction"] for l in labs])
    agree["is_transaction"][1] += 1
    agree["is_transaction"][0] += (tk == 3)
    contested = []
    if tk < 3:
        contested.append("is_transaction")
    final = {"is_transaction": tv}
    flags_votes = collections.Counter(f for l in labs for f in set(l["flags"]))
    if tv:
        txn = [l for l in labs if l["is_transaction"]]
        for f in SCORED:
            vals = [(low(l[f]) if f == "merchant" else l[f]) for l in txn]
            top, k, m = vote(vals)
            agree[f][1] += 1
            agree[f][0] += (k == 3)
            if k < m:
                contested.append(f)
            if f == "merchant" and top is not None:
                originals = collections.Counter(l["merchant"].strip() for l in txn if l["merchant"] and low(l["merchant"]) == top)
                top = originals.most_common(1)[0][0]
            resolved = (k >= 2) or m == 1          # no value with >= 2 votes among 3 annotators: recorded as None and flagged
            final[f] = top if resolved else None
            if not resolved and "unresolved:" + f not in contested:
                contested.append("unresolved:" + f)
        descs = [l["description"] for l in txn if l["description"]]
        final["description"] = collections.Counter(descs).most_common(1)[0][0] if descs else None
    flags = sorted(f for f, v in flags_votes.items() if v >= 2)
    intended = cards[it["card"]]["intended"]
    mism = []
    if final["is_transaction"] != intended["is_transaction"]:
        mism.append("is_transaction")
    elif final["is_transaction"]:
        for f in ("type", "amount", "date", "merchant", "category"):
            iv, fv = intended.get(f), final.get(f)
            if (low(iv) if isinstance(iv, str) else iv) != (low(fv) if isinstance(fv, str) else fv):
                mism.append(f)
    conv = []
    if final["is_transaction"]:
        if final.get("category") not in CATS:
            conv.append("category")
        if final.get("type") not in ("expense", "income"):
            conv.append("type")
        if final.get("type") == "income" and final.get("category") not in (None, "salary"):
            conv.append("income_category")
        d = final.get("date")
        okd = d in FIXED or (isinstance(d, str) and (re.fullmatch(r"last (" + "|".join(w.capitalize() for w in WEEKDAYS) + ")", d)
                                                 or re.fullmatch("(" + "|".join(m.capitalize() for m in MONTHS) + r")( \d{1,2})?", d)))
        if not okd:
            conv.append("date")
        if final.get("amount") == "INVALID":
            conv.append("amount")
    records.append({"n": n, "alias": it["alias"], "card": it["card"], "utterance": it["utterance"], "wave": it["wave"],
                    "final": final, "flags_major": flags, "contested": contested, "intended_mismatch": mism,
                    "convention": conv})

# ---------------------------------------------------------------- dataset records


def sort_key(r):
    c = r["card"]
    return (c[0], int(c[1:]), r["alias"])


def amount_form(utterance, expected):
    if not expected["is_transaction"] or expected.get("amount") is None:
        return "none"
    return "digits" if re.search(r"\d", utterance) else "words"


out = []
for i, r in enumerate(sorted(records, key=sort_key), 1):
    f = r["final"]
    if f["is_transaction"]:
        expected = {"is_transaction": True, "type": f["type"], "amount": f["amount"], "category": f["category"],
                    "description": f["description"], "date": f["date"], "merchant": f["merchant"]}
    else:
        expected = {"is_transaction": False}
    tag = cards[r["card"]]["planned_tag"]
    if tag == "spelled_amount" and re.search(r"\d", r["utterance"]):
        tag = "paraphrase"                     # the card asked for words, this contributor wrote digits
    assert tag in KNOWN_TAGS, tag
    flags = set(r["flags_major"])
    # Category guide extension of 2026-10-14 (README): courier and postage charges, household supplies not named elsewhere (candles,
    # matches) and gifts are `other`. The annotators flagged these three scenario cards as guide gaps although all three gave `other`;
    # the flag is cleared where the label is unanimous and equals the extended guide's category. Decided from card ids and category
    # labels only, before any extractor was run on test3. The spectacles card (K3) is NOT covered: the label differs from the card's
    # intent and the guide does not decide it, so it stays flagged.
    if ("guide_gap_category" in flags and r["card"] in EXTENSION_CARDS and f.get("category") == "other"
            and "category" not in r["contested"] and not r["intended_mismatch"]):
        flags.discard("guide_gap_category")
    if r["contested"]:
        flags.add("annotator_disagreement")    # not adjudicated: the developer has not read this set
    if r["convention"]:
        flags.add("convention_violation")
    if r["intended_mismatch"]:
        flags.add("annotator_card_mismatch")   # the majority label differs from the scenario card's intended facts; not adjudicated
    rec = {"id": f"test3-{i:03d}", "tag": tag, "source": r["alias"], "card": r["card"],
           "amount_form": amount_form(r["utterance"], expected)}
    if flags:
        rec["flags"] = sorted(flags)
    rec["utterance"] = r["utterance"]
    rec["expected"] = expected
    out.append((rec, r))

# ---------------------------------------------------------------- counts only
print("== annotator agreement (all 3 identical), per field ==")
for f, (k, m) in agree.items():
    print(f"  {f:15} {k}/{m} ({k / max(m, 1):.1%})")
recs = [rec for rec, _ in out]
n = len(recs)
txn = sum(r["expected"]["is_transaction"] for r in recs)
fl = sum(bool(r.get("flags")) for r in recs)
print(f"\ntest3: {n} examples | transactions {txn} | not {n - txn} | flagged {fl} | headline {n - fl}")
print("  tags:", dict(sorted(collections.Counter(r["tag"] for r in recs).items())))
print("  amount_form:", dict(collections.Counter(r["amount_form"] for r in recs)))
print("  flags:", dict(collections.Counter(f for r in recs for f in r.get("flags", []))))
print("  headline by amount_form:", dict(collections.Counter(r["amount_form"] for r in recs if not r.get("flags"))))
print("  headline transactions / non-transactions:",
      sum(r["expected"]["is_transaction"] for r in recs if not r.get("flags")), "/",
      sum(not r["expected"]["is_transaction"] for r in recs if not r.get("flags")))
print("  contested by field:", dict(collections.Counter(c for r in records for c in r["contested"])))
print("  differs from the card's intended meaning, by field:", dict(collections.Counter(c for r in records for c in r["intended_mismatch"])))
print("  convention violations in the majority label:", dict(collections.Counter(c for r in records for c in r["convention"])))

STATUS = ("DRAFT v1 (2026-10-14), NOT FROZEN: 60 utterances written by 12 SIMULATED (language-model) contributors (see "
          "collection/simulated/personas.json), labeled by the majority of three blind language-model annotators, then checked by script "
          "against the scenario cards' intended facts. The developer has not read this file's text; items where the annotators disagreed, "
          "or where the majority differs from the card, are flagged and excluded from headline scores (not adjudicated). Six "
          "guide_gap_category flags (courier, household supplies, gifts: all labelled other by every annotator) were cleared by the "
          "category guide extension of 2026-10-14 (research/README.md). The text is "
          "MODEL-WRITTEN (origin 'model'). It replaces test2 (retired 2026-10-14). Its scenario cards were written after test2's failures "
          "were read and deliberately over-sample the negative types that made earlier extractors unsafe (polite-request queries, negations, "
          "non-money quantities, standing facts, plans, other people's spending, polite edits), so it is NOT representative of real "
          "traffic and its rates must never be quoted as real-world performance.")
meta = {"name": "nlu_baseline test3 set", "split": "test3",
        "scope": "transaction-CREATION extraction only; conventions are in research/README.md", "status": STATUS}
lines = [json.dumps(rec, ensure_ascii=False) for rec in recs]
text = ('{\n  "_meta": ' + json.dumps(meta, ensure_ascii=False, indent=2).replace("\n", "\n  ") + ',\n  "examples": [\n'
        + ",\n".join("    " + l for l in lines) + "\n  ]\n}\n")
json.loads(text)
target = os.path.join(BASE, "dataset_test3.json")

if CHECK:
    built = hashlib.sha256(text.encode("utf-8")).hexdigest()
    frozen = json.load(open(os.path.join(BASE, "frozen_hashes.json"), encoding="utf-8"))["files"]["dataset_test3.json"][0]["sha256"]
    on_disk = hashlib.sha256(open(target, "rb").read()).hexdigest()
    print(f"\nrebuilt sha256 {built[:12]} | frozen sha256 {frozen[:12]} | file on disk {on_disk[:12]} | "
          f"{'IDENTICAL: the frozen file is reproduced from the recovered annotations' if built == frozen == on_disk else 'DIFFERENT'}")
    sys.exit(0 if built == frozen == on_disk else 1)

if WRITE:
    if os.path.exists(target) and "dataset_test3.json" in json.load(open(os.path.join(BASE, "frozen_hashes.json"), encoding="utf-8"))["files"]:
        sys.exit("dataset_test3.json is frozen; refusing to overwrite it")
    rows = ["# test3 label review (for the dataset owner)", "",
            "These labels come from the majority of three blind annotators. Check them against the guide in research/README.md and fix "
            "anything wrong in dataset_test3.json BEFORE it is frozen; once frozen, a change needs a new freeze note. Items with flags are "
            "excluded from headline scores. `annotator_disagreement`: the three annotators did not all agree. `annotator_card_mismatch`: "
            "the majority label differs from the facts the scenario card intended (the contributor may simply not have said them).", "",
            "| id | card | source | flags | utterance | label |", "|---|---|---|---|---|---|"]
    for rec, r in out:
        e = rec["expected"]
        lab = "not a transaction" if not e["is_transaction"] else (
            f"{e['type']} amount={e['amount']} category={e['category']} date={e['date']} merchant={e['merchant']}")
        rows.append(f"| {rec['id']} | {rec['card']} | {rec['source']} | {', '.join(rec.get('flags', [])) or '-'} | "
                    f"{rec['utterance'].replace('|', '/')} | {lab} |")
    open(target, "w", encoding="utf-8", newline="\n").write(text)
    open(os.path.join(ROOT, "test3_review_report.md"), "w", encoding="utf-8", newline="\n").write("\n".join(rows) + "\n")
    print("\nWROTE dataset_test3.json and collection/test3_review_report.md (contain text; not printed)")
else:
    print("\n(dry run: nothing written)")
