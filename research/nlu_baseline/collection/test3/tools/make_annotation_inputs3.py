"""Annotation inputs for the blind set test3: shuffled utterances (no card ids) and the guide built from research/README.md.

Provenance copy (restored 2026-10-22 from the session where it was run on 2026-10-14; the original lived in a scratchpad that was
cleaned). Logic unchanged, paths made relative to this file. Prints NO utterance text.

    python make_annotation_inputs3.py        # writes ../annotation_inputs/{mapping,utterances}.json and guide.md

Note: the guide is rebuilt from the CURRENT README. The annotators saw the README as it was on 2026-10-14 before the "Category guide
extension 2" paragraph was added, so guide.md written today differs from what they read by that one paragraph.
"""
import json, os, re, random, collections

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))                    # nlu_baseline/collection
BASE = os.path.abspath(os.path.join(ROOT, "..", ".."))                    # research
OUT = os.path.abspath(os.path.join(HERE, "..", "annotation_inputs"))
os.makedirs(OUT, exist_ok=True)

manifest = json.load(open(os.path.join(ROOT, "simulated", "personas.json"), encoding="utf-8"))
items = []
for c in manifest["contributors"]:
    if c["set"] != "test3":
        continue
    for line in open(os.path.join(ROOT, c["reply_file"]), encoding="utf-8").read().splitlines():
        if not line.strip():
            continue
        cid, _, utt = line.partition(":")
        utt = utt.strip()
        if utt.upper() == "SKIP":
            continue
        items.append({"set": "test3", "alias": c["alias"], "card": cid.strip(), "utterance": utt,
                      "wave": c["wave"], "number_style": c["number_style"]})
rng = random.Random(20261014)
rng.shuffle(items)
for n, it in enumerate(items, 1):
    it["n"] = n
json.dump(items, open(os.path.join(OUT, "mapping.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
json.dump([{"n": it["n"], "utterance": it["utterance"]} for it in items],
          open(os.path.join(OUT, "utterances.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)

# ---------------------------------------------------------------- the guide the annotators get (from the README)
readme = open(os.path.join(BASE, "README.md"), encoding="utf-8").read()
def between(a, b):
    i = readme.index(a)
    return readme[i:readme.index(b, i)].rstrip() + "\n"
record = between("### Record format", "### Labeling conventions")
conv = between("### Labeling conventions", "### Tags")
flags_codes = [
    ("out_of_scope_code_mixed", "the utterance relies on a non-English word for a field (for example 'kal' for yesterday, or a whole phrase in another language). Still give your best label."),
    ("out_of_scope_currency", "the amount is in a currency other than rupees"),
    ("out_of_scope_multi_event", "the utterance reports more than one financial event; label the FIRST event only"),
    ("out_of_scope_date", "the date cannot be expressed in the allowed date set (for example 'the 1st of this month', 'a few days back')"),
    ("guide_gap_split_bill", "a shared bill where it is not clear which amount is the speaker's own"),
    ("guide_gap_income_source", "money received where it is unclear whether it is income (for example a loan repayment)"),
    ("guide_gap_category", "the category is unclear under the category guide (for example parking, tolls)"),
    ("guide_gap_date", "the date wording is not covered (for example a bare weekday name)"),
    ("ambiguous", "a reasonable annotator could label this differently even with the guide"),
]
record = record.replace("dev-014", "x-001")
conv = conv.replace("; see the kept exception for test-075 below", "")
conv = conv.replace(" **Recorded for later use; the baseline evaluation does not score it.**", "")
conv = re.sub(r"\s*\(added [^)]*\)", "", conv)                                    # drop the history parentheticals
conv = "\n".join(l for l in conv.split("\n") if not l.startswith("- Optional record fields"))
guide = f"""# Annotation guide: English transaction-creation extraction (INR)

You will label short utterances, each written by a different person speaking to a voice assistant that tracks personal money.
Label what the TEXT says. Follow this guide literally. If the guide does not decide a case, make your best judgment and add a flag.

{record}
{conv}
## Flags
Add the codes that apply to a record's "flags" list (usually none):
""" + "\n".join(f"- {c}: {d}" for c, d in flags_codes) + "\n"
open(os.path.join(OUT, "guide.md"), "w", encoding="utf-8", newline="\n").write(guide)

bad = [w for w in ("rule_based", "extractor", "unsafe", "test-0", "dev-0", "burned", "frozen", "v1", "baseline", "dataset_test",
                   "held-out", "dev2", "test2", "test3", "readme", "evaluat")
       if w in guide.lower()]
print("utterances:", len(items), "| by wave:", dict(collections.Counter(i["wave"] for i in items)))
print("guide chars:", len(guide), "| leak words found:", bad or "none")
