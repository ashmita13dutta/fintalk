"""Stage 2 (C3) selection driver: runs the development-data steps of the pre-registered plan in the README, one after another,
so that only one model is in memory at a time. Development data only; it never touches a frozen set.

    ..\\.venv\\Scripts\\python.exe -u run_stage2_selection.py

Steps (each writes its full output to results/):
  1. cv_c3.py for Qwen2.5-0.5B-Instruct with the format already chosen for it by the rule (chat: balanced accuracy 73%,
     against 60% for words and 53% for letters; results/compare_formats_0p5b.txt).
  2. compare_formats.py for Qwen2.5-1.5B-Instruct, all three formats (letters is answered from the cache).
  3. The 1.5B format is chosen mechanically by the pre-registered rule: highest event-versus-not balanced accuracy (mean of the
     recall on real events and on non-events), ties going to `words`.
  4. cv_c3.py for Qwen2.5-1.5B-Instruct with that format.
The choice between the two models (greater net help, ties to the smaller) is read off the two cv_c3 outputs afterwards.
"""
import ast
import os
import re
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, "results")
SMALL, LARGE = "Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"
TIE_ORDER = ("words", "chat", "letters")          # ties go to `words`


def run(args, out_name):
    path = os.path.join(RESULTS, out_name)
    t0 = time.time()
    print(f"[{time.strftime('%H:%M:%S')}] running {' '.join(args)} -> results/{out_name}", flush=True)
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    with open(path, "w", encoding="utf-8") as f:
        code = subprocess.call([sys.executable, "-u"] + args, cwd=HERE, stdout=f, stderr=subprocess.STDOUT, env=env)
    print(f"[{time.strftime('%H:%M:%S')}] exit code {code} after {time.time() - t0:.0f} s", flush=True)
    return path, code


def balanced_accuracy(confusion):
    """Event-versus-not balanced accuracy from a {(gold, pred): n} table over expense / income / none."""
    ev_total = sum(n for (g, _), n in confusion.items() if g != "none")
    ev_right = sum(n for (g, p), n in confusion.items() if g != "none" and p != "none")
    no_total = sum(n for (g, _), n in confusion.items() if g == "none")
    no_right = confusion.get(("none", "none"), 0)
    return (ev_right / ev_total + no_right / no_total) / 2


def parse_formats(path):
    """{format: balanced accuracy} from a compare_formats.py output file."""
    out, fmt = {}, None
    for line in open(path, encoding="utf-8"):
        m = re.match(r"\[(\w+)\] ", line)
        if m:
            fmt = m.group(1)
        m = re.match(r"\s+confusion \(gold -> pred\): (\{.*\})", line)
        if m and fmt:
            out[fmt] = balanced_accuracy(ast.literal_eval(m.group(1)))
    return out


def choose_format(scores):
    best = max(scores.values())
    return next(f for f in TIE_ORDER if f in scores and abs(scores[f] - best) < 1e-9)


def selftest():
    chat = {("expense", "expense"): 16, ("expense", "income"): 18, ("expense", "none"): 2, ("income", "income"): 6,
            ("none", "expense"): 4, ("none", "income"): 5, ("none", "none"): 9}
    assert round(balanced_accuracy(chat), 2) == 0.73, balanced_accuracy(chat)       # the README's figure for 0.5B chat
    assert choose_format({"letters": 0.8, "words": 0.8, "chat": 0.7}) == "words"
    assert choose_format({"letters": 0.8, "words": 0.7, "chat": 0.8}) == "chat"
    assert choose_format({"letters": 0.9, "words": 0.7, "chat": 0.8}) == "letters"
    print("3/3 driver self-test checks passed")


def main():
    if "--selftest" in sys.argv:
        return selftest()
    os.makedirs(RESULTS, exist_ok=True)
    run(["cv_c3.py", "--model", SMALL, "--format", "chat"], "cv_c3_0p5b_chat.txt")
    path, code = run(["compare_formats.py", "--model", LARGE, "--n", "60", "--n-cat", "30"], "compare_formats_1p5b_all.txt")
    scores = parse_formats(path)
    print("1.5B balanced accuracy by format:", {k: round(v, 3) for k, v in scores.items()}, flush=True)
    if code != 0 or len(scores) < 3:
        print("format comparison incomplete: stopping before the 1.5B threshold selection", flush=True)
        return 1
    fmt = choose_format(scores)
    print(f"1.5B format chosen by the pre-registered rule: {fmt}", flush=True)
    run(["cv_c3.py", "--model", LARGE, "--format", fmt], f"cv_c3_1p5b_{fmt}.txt")
    print("stage 2 selection finished", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
