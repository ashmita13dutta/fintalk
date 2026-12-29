"""Builds `synthetic_v1`: finance utterances spoken by the Windows text-to-speech voices installed on this PC. Offline.

    ..\\.venv\\Scripts\\python.exe build_synthetic_set.py            # writes synthetic_v1/manifest.json and synthetic_v1/audio/*.wav

THIS IS SYNTHETIC SPEECH. It is clean, read by five machine voices, and says nothing about how real Indian speakers sound.
Its uses are narrow: to check that the evaluation harness works, to compare recognisers on identical clean audio, and to see
whether amounts survive recognition at all. It must never be reported as accent, dialect or real-speech performance.

Conditions:
  en_us_voice   the English development utterances, read by a US English voice (David, Zira, Mark in rotation)
  en_hi_voice   the same utterances read by a Hindi voice (Hemant, Kalpana): machine speech with Hindi phonetics, NOT a human
                Indian English accent
  hi_hi_voice   20 Hindi finance sentences (written by the developer, not reviewed by a Hindi speaker) read by a Hindi voice

English text and labels come from nlu_baseline/dataset_dev.json (development data). Utterances containing a currency symbol,
"Rs", a "k" suffix or a decimal are left out because a text-to-speech voice reads them unpredictably.
Numbers written in digits are spelled out in English words before synthesis (the `speak` field); the reference text for scoring
stays as written, and the scorer turns number words back into digits on both sides.
"""
import json
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "synthetic_v1")
DEV = os.path.join(HERE, "..", "nlu_baseline", "dataset_dev.json")
EN_VOICES = ["David", "Zira", "Mark"]
HI_VOICES = ["Hemant", "Kalpana"]

# (sentence, amount in rupees or None, kind). Written for this set by the developer (source: claude_draft).
HINDI = [
    ("मैंने आज सब्ज़ी पर दो सौ रुपये खर्च किए।", 200, "expense"),
    ("कल मैंने ऑटो के लिए अस्सी रुपये दिए।", 80, "expense"),
    ("बिजली का बिल एक हज़ार तीन सौ पचास रुपये आया।", 1350, "expense"),
    ("मुझे आज पाँच हज़ार रुपये वेतन मिला।", 5000, "income"),
    ("दूध के लिए साठ रुपये दिए।", 60, "expense"),
    ("मैंने दवाइयों पर चार सौ पचास रुपये खर्च किए।", 450, "expense"),
    ("पिछले हफ़्ते मैंने किराए के आठ हज़ार रुपये दिए।", 8000, "expense"),
    ("आज दोपहर के खाने पर एक सौ बीस रुपये लगे।", 120, "expense"),
    ("मोबाइल रिचार्ज के लिए दो सौ निन्यानवे रुपये दिए।", 299, "expense"),
    ("मैंने कपड़ों पर पंद्रह सौ रुपये खर्च किए।", 1500, "expense"),
    ("आज मैंने कितना खर्च किया?", None, "query"),
    ("पिछले महीने राशन पर कितना खर्च हुआ?", None, "query"),
    ("पिछला खर्च हटा दो।", None, "delete"),
    ("नहीं, वह ढाई सौ रुपये था।", 250, "correction"),
    ("चाय और समोसे के पच्चीस रुपये दिए।", 25, "expense"),
    ("पेट्रोल भरवाया, पाँच सौ रुपये का।", 500, "expense"),
    ("मुझे दोस्त से दो हज़ार रुपये वापस मिले।", 2000, "income"),
    ("मैंने कल फ़िल्म के टिकट पर तीन सौ रुपये खर्च किए।", 300, "expense"),
    ("सब्ज़ी वाले को पैंतालीस रुपये दिए।", 45, "expense"),
    ("इस महीने मेरा कुल खर्च कितना है?", None, "query"),
]


_ONES = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
         "eighteen nineteen").split()
_TENS = "x x twenty thirty forty fifty sixty seventy eighty ninety".split()


def number_words(n):
    """English words for a whole number, Indian style above 99,999 ("one lakh fifty thousand")."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + ("" if n % 10 == 0 else " " + _ONES[n % 10])
    for size, name in ((100000, "lakh"), (1000, "thousand"), (100, "hundred")):
        if n >= size:
            head, rest = divmod(n, size)
            return number_words(head) + " " + name + ("" if rest == 0 else " " + number_words(rest))


def spoken(text):
    """The text handed to the voice: every number written in digits is spelled out in English words. Without this a Hindi
    voice reads "200" inside an English sentence as a Hindi number, which would test something else."""
    return re.sub(r"\d[\d,]*", lambda m: number_words(int(m.group().replace(",", ""))) if m.group().replace(",", "").isdigit()
                  else m.group(), text)


def main():
    assert spoken("I paid 1,350 and 200.") == "I paid one thousand three hundred fifty and two hundred."
    assert number_words(150000) == "one lakh fifty thousand" and number_words(85) == "eighty five" and number_words(40000) == "forty thousand"
    dev = json.load(open(DEV, encoding="utf-8"))
    dev = dev if isinstance(dev, list) else dev.get("examples") or dev.get("items")
    usable = [r for r in dev if not re.search(r"₹|\brs\b|\d\s*k\b|\d\.\d", r["utterance"].lower())]
    items = []
    for i, r in enumerate(usable):
        for cond, voices in (("en_us_voice", EN_VOICES), ("en_hi_voice", HI_VOICES)):
            items.append({"id": f"{cond}-{r['id']}", "condition": cond, "lang": "en", "voice": voices[i % len(voices)],
                          "text": r["utterance"], "speak": spoken(r["utterance"]), "source_id": r["id"], "tag": r["tag"], "expected": r["expected"]})
    for i, (text, amount, kind) in enumerate(HINDI, 1):
        items.append({"id": f"hi_hi_voice-{i:02d}", "condition": "hi_hi_voice", "lang": "hi", "voice": HI_VOICES[i % 2],
                      "text": text, "source_id": f"hi-{i:02d}", "tag": kind, "amount": amount})
    os.makedirs(OUT, exist_ok=True)
    manifest = os.path.join(OUT, "manifest.json")
    with open(manifest, "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    counts = {}
    for it in items:
        counts[it["condition"]] = counts.get(it["condition"], 0) + 1
    print(f"{len(items)} items: {counts}")
    if "--no-audio" in sys.argv:
        return
    cmd = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", os.path.join(HERE, "synthesize.ps1"),
           "-Manifest", manifest, "-OutDir", os.path.join(OUT, "audio")]
    print(subprocess.run(cmd, capture_output=True, text=True).stdout.strip())
    missing = [it["id"] for it in items if not os.path.exists(os.path.join(OUT, "audio", it["id"] + ".wav"))]
    print(f"audio files missing: {len(missing)} {missing[:5]}")


if __name__ == "__main__":
    main()
