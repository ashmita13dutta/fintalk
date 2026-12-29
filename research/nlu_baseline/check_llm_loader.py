"""Checks that llm_scorer's memory-mapped loader gives the same probabilities as the standard loader (development tool).

    ..\\.venv\\Scripts\\python.exe -u check_llm_loader.py

The reference values are the probabilities computed on 2026-10-14 with the standard loader for 8 sentences (the 'letters' prompt of
that day, stored in llm_cache/Qwen2.5-0.5B-Instruct__p1.json). The same prompt and sentences are scored again through the
memory-mapped model; the largest difference must be tiny. Also prints the resident memory of the process.
"""
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import llm_scorer

SENTENCES = ["I paid 450 for a haircut today", "How much did I spend on food last month?", "My sister bought a car for 500000",
             "I haven't paid the rent yet", "Got my salary of 25000 today", "bought a pressure cooker for 1800",
             "I walked eight thousand steps", "Can you tell me what I spent on petrol?"]


def rss_mb():
    try:
        import psutil
        return psutil.Process().memory_info().rss / 2 ** 20
    except ImportError:
        return float("nan")


def main():
    ref_path = os.path.join(llm_scorer.CACHE_DIR, "Qwen2.5-0.5B-Instruct__p1.json")
    ref = json.load(open(ref_path, encoding="utf-8"))
    t0 = time.time()
    sc = llm_scorer.get_scorer("Qwen/Qwen2.5-0.5B-Instruct", "letters")
    print(f"loaded in {time.time() - t0:.0f} s; memory-mapped: {getattr(sc.model, '_mmap_loaded', False)}; resident {rss_mb():.0f} MB", flush=True)
    # three computations of the same 16 answers: the reference (standard loader, 2026-10-14), one utterance per pass, all eight in one pass
    t1 = time.time()
    single = {k: [sc._score_batch(k, [s])[0] for s in SENTENCES] for k in ("ev", "cat")}
    print(f"one utterance per pass: {time.time() - t1:.0f} s; resident {rss_mb():.0f} MB", flush=True)
    t2 = time.time()
    batched = {k: sc._score_batch(k, SENTENCES) for k in ("ev", "cat")}
    print(f"eight utterances per pass: {time.time() - t2:.0f} s", flush=True)

    def worst(a, b):
        return max(abs(x - y) for k in ("ev", "cat") for pa, pb in zip(a[k], b[k]) for x, y in zip(pa, pb))
    reference = {k: [ref[sc._key(k, s)] for s in SENTENCES] for k in ("ev", "cat")}
    d_single, d_batch, d_between = worst(single, reference), worst(batched, reference), worst(single, batched)
    print(f"largest probability difference: single pass vs reference {d_single:.4f}; batched vs reference {d_batch:.4f}; single vs batched {d_between:.4f}")
    flips = sum(max(range(len(a)), key=a.__getitem__) != max(range(len(b)), key=b.__getitem__)
                for k in ("ev", "cat") for a, b in zip(batched[k], reference[k]))
    print(f"answers whose top choice differs between the batched run and the reference: {flips} of {2 * len(SENTENCES)}")
    ok = d_single < 0.02 and d_batch < 0.03 and flips == 0
    print("OK: same answers up to bfloat16 noise" if ok else "DIFFERENT: do not use this path")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
