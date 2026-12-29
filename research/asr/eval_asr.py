"""Speech recognition evaluation for FinTalk: accuracy on what matters (amounts), plus speed and memory. CPU only.

    <python with faster-whisper> eval_asr.py --set synthetic_v1 --models base small [--modes auto forced] [--limit N]

Run it with an interpreter that has `faster-whisper` (the models are loaded from the local Hugging Face cache, offline).
One process per model, so memory figures are not mixed. For every model, mode and condition of the set it reports:

  WER, CER        corpus-level, after normalisation (lower case, punctuation removed, digit grouping removed) and with number
                  words turned into digits on BOTH sides, so "two hundred" against "200" is not an error
  output script   the writing system of each transcript (a Hindi sentence written in Arabic script scores as all errors against
                  a Devanagari reference although the words may be right, so the script is reported next to the WER)
  language        how often the recogniser's own language guess was right (mode `auto` only)
  amount          English only: the FinTalk extractor is run on the reference text and on the transcript.
                      kept     same amount as the reference text gives
                      lost     the transcript gives no amount (or no transaction) where the text gives one   -> the app asks
                      CHANGED  the transcript gives a DIFFERENT amount                                       -> a wrong entry
                      invented the transcript gives an amount or transaction where the text gives none       -> a wrong entry
                  Hindi: only whether the gold amount appears as digits in the transcript (the extractor is English-only).
  same result     English only: extractor output on the transcript equals its output on the reference text, field for field
  speed           model load time, processing time per clip (median, 95th percentile), real-time factor (processing time /
                  audio duration; below 1 is faster than real time), peak resident memory of the process

mode `auto` lets the recogniser guess the language (what a multilingual assistant has to do); `forced` tells it.
Timings are only meaningful on an otherwise idle machine; the result file records the free memory at start.
"""
import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import unicodedata
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "nlu_baseline"))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
DEVANAGARI_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def normalise(text, number_words=None, parse_spoken=None):
    text = unicodedata.normalize("NFKC", text).lower().translate(DEVANAGARI_DIGITS)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)
    text = text.replace("₹", " rupees ").replace("%", " percent ")
    text = "".join(c if unicodedata.category(c)[0] in "LMN" else " " for c in text)
    words = text.split()
    if number_words:                                    # runs of English number words -> digits
        out, i = [], 0
        while i < len(words):
            if words[i] in number_words:
                j = i
                while j + 1 < len(words) and (words[j + 1] in number_words or (words[j + 1] == "and" and j + 2 < len(words)
                                                                               and words[j + 2] in number_words)):
                    j += 1
                value = parse_spoken(words[i:j + 1])
                if value is not None:
                    out.append(str(value))
                    i = j + 1
                    continue
            out.append(words[i])
            i += 1
        words = out
    return words


def script_of(text):
    """The writing system most of a transcript's letters belong to: latin, devanagari, bengali, arabic or other."""
    counts = {}
    for c in text:
        if c.isalpha():
            o = ord(c)
            name = ("latin" if o < 0x250 else "devanagari" if 0x900 <= o <= 0x97F else "bengali" if 0x980 <= o <= 0x9FF
                    else "arabic" if 0x600 <= o <= 0x6FF or 0x750 <= o <= 0x77F or 0xFB50 <= o <= 0xFEFF else "other")
            counts[name] = counts.get(name, 0) + 1
    return max(counts, key=counts.get) if counts else "none"


def edits(ref, hyp):
    """Levenshtein distance between two sequences."""
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i]
        for j, h in enumerate(hyp, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h)))
        prev = cur
    return prev[-1]


def duration(path):
    """Seconds of audio in a WAV file. Reads the RIFF header itself because the `wave` module rejects 32-bit float files
    (format tag 3), which is how FLEURS stores its audio."""
    import struct
    with open(path, "rb") as f:
        head = f.read(12)
        if head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise ValueError(f"not a WAV file: {path}")
        rate = channels = bits = None
        while True:
            chunk = f.read(8)
            if len(chunk) < 8:
                raise ValueError(f"no data chunk in {path}")
            name, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
            if name == b"fmt ":
                fmt = f.read(size)
                channels, rate, _, _, bits = struct.unpack("<HIIHH", fmt[2:16])
            elif name == b"data":
                return size / (rate * channels * bits // 8)
            else:
                f.seek(size + (size & 1), 1)


def free_gb():
    try:
        import psutil
        return round(psutil.virtual_memory().available / 2**30, 2)
    except ImportError:
        pass
    try:                                                    # Windows without psutil
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("ullTotalPhys", "ullAvailPhys", "ullTotalPageFile", "ullAvailPageFile",
                                                  "ullTotalVirtual", "ullAvailVirtual", "ullAvailExtendedVirtual")]
        st = MemoryStatus()
        st.dwLength = ctypes.sizeof(st)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return round(st.ullAvailPhys / 2**30, 2)
    except Exception:
        return None


def peak_rss_mb():
    try:
        import psutil
        info = psutil.Process().memory_info()
        return round(getattr(info, "peak_wset", info.rss) / 2**20)
    except ImportError:
        pass
    try:                                                    # Windows without psutil
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (n, ctypes.c_size_t) for n in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage",
                                               "QuotaPagedPoolUsage", "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage",
                                               "PagefileUsage", "PeakPagefileUsage")]
        c = Counters()
        c.cb = ctypes.sizeof(c)
        get_process = ctypes.windll.kernel32.GetCurrentProcess
        get_process.restype = wintypes.HANDLE
        info = ctypes.windll.psapi.GetProcessMemoryInfo
        info.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        info(get_process(), ctypes.byref(c), c.cb)
        return round(c.PeakWorkingSetSize / 2**20)
    except Exception:
        return None


def run_model(args, model_name):
    import rules_v12 as rules
    from faster_whisper import WhisperModel

    set_dir = os.path.join(HERE, args.set)
    items = json.load(open(os.path.join(set_dir, "manifest.json"), encoding="utf-8"))
    if args.limit:
        keep, seen = [], {}
        for it in items:
            seen[it["condition"]] = seen.get(it["condition"], 0) + 1
            if seen[it["condition"]] <= args.limit:
                keep.append(it)
        items = keep
    free_at_start = free_gb()
    t0 = time.perf_counter()
    model = WhisperModel(model_name, device="cpu", compute_type=args.compute, cpu_threads=args.threads, local_files_only=True)
    load_s = time.perf_counter() - t0
    model.transcribe(os.path.join(set_dir, "audio", items[0]["id"] + ".wav"), beam_size=args.beam)     # warm-up, not timed
    rows = []
    for mode in args.modes:
        for it in items:
            path = os.path.join(set_dir, "audio", it["id"] + ".wav")
            t = time.perf_counter()
            segments, info = model.transcribe(path, beam_size=args.beam, language=None if mode == "auto" else it["lang"])
            hyp = " ".join(s.text.strip() for s in segments)
            took = time.perf_counter() - t
            rows.append({"id": it["id"], "condition": it["condition"], "mode": mode, "lang": it["lang"], "detected": info.language,
                         "ref": it["text"], "hyp": hyp, "seconds": took, "audio_seconds": duration(path)})
    by_id = {it["id"]: it for it in items}
    summary = []
    for mode in args.modes:
        for cond in sorted({it["condition"] for it in items}):
            rs = [r for r in rows if r["mode"] == mode and r["condition"] == cond]
            english = rs[0]["lang"] == "en"
            nw = rules.NUMBER_WORDS if english else None
            w_err = w_tot = c_err = c_tot = 0
            amount = {"kept": 0, "lost": 0, "CHANGED": 0, "invented": 0, "none_both": 0}
            same = digits_ok = digits_n = 0
            for r in rs:
                ref, hyp = normalise(r["ref"], nw, rules.parse_spoken), normalise(r["hyp"], nw, rules.parse_spoken)
                w_err += edits(ref, hyp)
                w_tot += len(ref)
                c_err += edits(" ".join(ref), " ".join(hyp))
                c_tot += len(" ".join(ref))
                if english:
                    a, b = rules.extract(r["ref"]), rules.extract(r["hyp"])
                    ra, ha = a.get("amount") if a["is_transaction"] else None, b.get("amount") if b["is_transaction"] else None
                    key = ("none_both" if ra is None and ha is None and a["is_transaction"] == b["is_transaction"] else
                           "invented" if ra is None and (ha is not None or (b["is_transaction"] and not a["is_transaction"])) else
                           "lost" if ha is None else "kept" if ha == ra else "CHANGED")
                    amount[key] += 1
                    same += a == b
                    r["amount_outcome"], r["ref_amount"], r["hyp_amount"] = key, ra, ha
                elif by_id[r["id"]].get("amount") is not None:
                    digits_n += 1
                    ok = str(by_id[r["id"]]["amount"]) in normalise(r["hyp"])
                    digits_ok += ok
                    r["amount_as_digits"] = ok
            secs = sorted(r["seconds"] for r in rs)
            s = {"model": model_name, "mode": mode, "condition": cond, "n": len(rs), "wer": round(w_err / w_tot, 4),
                 "cer": round(c_err / c_tot, 4),
                 "language_correct": sum(r["detected"] == r["lang"] for r in rs) if mode == "auto" else None,
                 "median_s": round(statistics.median(secs), 3), "p95_s": round(secs[int(0.95 * (len(secs) - 1))], 3),
                 "rtf": round(sum(r["seconds"] for r in rs) / sum(r["audio_seconds"] for r in rs), 3),
                 "audio_s": round(sum(r["audio_seconds"] for r in rs), 1), "scripts": {}}
            for r in rs:
                r["script"] = script_of(r["hyp"])
                s["scripts"][r["script"]] = s["scripts"].get(r["script"], 0) + 1
            if english:
                s.update(amount=amount, same_result=same)
            else:
                s.update(amount_as_digits=f"{digits_ok}/{digits_n}")
            summary.append(s)
    result = {"set": args.set, "model": model_name, "compute": args.compute, "beam": args.beam, "threads": args.threads,
              "load_s": round(load_s, 2), "peak_rss_mb": peak_rss_mb(), "free_ram_gb_at_start": free_at_start,
              "started": time.strftime("%Y-%m-%d %H:%M"), "summary": summary, "rows": rows}
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", f"{args.set}__{model_name}__{args.compute}{args.tag}.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=1)
    print(f"\n== {model_name} ({args.compute}, beam {args.beam}): load {load_s:.1f} s, peak memory {result['peak_rss_mb']} MB, "
          f"free RAM at start {free_at_start} GB ==")
    for s in summary:
        line = (f"  {s['mode']:6s} {s['condition']:12s} n={s['n']:3d}  WER {s['wer']:.3f}  CER {s['cer']:.3f}  "
                f"RTF {s['rtf']:.2f}  median {s['median_s']:.2f} s  p95 {s['p95_s']:.2f} s")
        if s["language_correct"] is not None:
            line += f"  language {s['language_correct']}/{s['n']}"
        if "amount" in s:
            a = s["amount"]
            line += (f"  amount kept {a['kept']} lost {a['lost']} CHANGED {a['CHANGED']} invented {a['invented']} "
                     f"(no amount either side {a['none_both']})  same result {s['same_result']}/{s['n']}")
        else:
            line += f"  gold amount as digits {s['amount_as_digits']}  output script {s['scripts']}"
        print(line, flush=True)


def selftest_wav(tag):
    """A 0.5 s silent mono 16 kHz WAV with the given format tag (1 = 16-bit PCM, 3 = 32-bit float), in the temp folder."""
    import struct
    import tempfile
    bits = 16 if tag == 1 else 32
    data = bytes(8000 * bits // 8)
    path = os.path.join(tempfile.gettempdir(), f"fintalk_selftest_{tag}.wav")
    with open(path, "wb") as f:
        f.write(b"RIFF" + struct.pack("<I", 36 + len(data)) + b"WAVEfmt " + struct.pack("<IHHIIHH", 16, tag, 1, 16000, 16000 * bits // 8, bits // 8, bits))
        f.write(b"data" + struct.pack("<I", len(data)) + data)
    return path


def selftest():
    import rules_v12 as rules
    n = lambda t: normalise(t, rules.NUMBER_WORDS, rules.parse_spoken)
    checks = [
        (n("I spent two hundred and fifty rupees.") == n("i spent 250 rupees"), "number words equal digits"),
        (n("Paid 1,350 for the bill!") == ["paid", "1350", "for", "the", "bill"], "digit grouping and punctuation removed"),
        (n("₹200") == ["rupees", "200"], "rupee sign spoken as a word"),
        (normalise("दो सौ रुपये।") == ["दो", "सौ", "रुपये"], "Devanagari vowel signs are kept"),
        (normalise("२०० रुपये") == ["200", "रुपये"], "Devanagari digits become ASCII digits"),
        (edits("kitten", "sitting") == 3, "edit distance"),
        (edits(["a", "b", "c"], ["a", "c"]) == 1, "word-level deletion"),
        (abs(duration(selftest_wav(3)) - 0.5) < 1e-6 and abs(duration(selftest_wav(1)) - 0.5) < 1e-6, "duration of PCM and float WAV"),
        (edits([], ["a"]) == 1 and edits(["a"], []) == 1, "empty sides"),
        (script_of("मैंने आज") == "devanagari" and script_of("میں نے آج") == "arabic" and script_of("I spent 200") == "latin"
         and script_of("আমি আজ") == "bengali", "script detection"),
    ]
    for ok, name in checks:
        print("  PASS " if ok else "  FAIL ", name)
    print(f"{sum(ok for ok, _ in checks)}/{len(checks)} self-test checks passed")
    return 0 if all(ok for ok, _ in checks) else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", default="synthetic_v1")
    ap.add_argument("--models", nargs="+", default=["base", "small"])
    ap.add_argument("--modes", nargs="+", default=["auto", "forced"], choices=["auto", "forced"])
    ap.add_argument("--compute", default="int8")
    ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--threads", type=int, default=0, help="CPU threads (0 = the library's default)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items of each condition (smoke test)")
    ap.add_argument("--tag", default="", help="suffix for the result file name")
    ap.add_argument("--one", help=argparse.SUPPRESS)
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest()
    if args.one:
        return run_model(args, args.one)
    for m in args.models:                                   # one process per model: clean memory figures
        subprocess.call([sys.executable, os.path.abspath(__file__), "--one", m] + [a for a in sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
