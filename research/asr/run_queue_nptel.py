"""Runs the NPTEL (Indian-accented English) set through each recogniser once run_queue.py has finished, so timings stay clean.

    ..\.venv\Scripts\python.exe -u run_queue_nptel.py --asr-python "<python that has faster-whisper>"

Forced-language mode only (the language is known to be English; WER and CER are the point of this set).
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--asr-python", required=True)
ap.add_argument("--models", nargs="+", default=["tiny", "base", "small"])
args = ap.parse_args()
queue_log = os.path.join(HERE, "results", "queue.log")
while "queue finished" not in (open(queue_log, encoding="utf-8").read() if os.path.exists(queue_log) else ""):
    time.sleep(60)
time.sleep(30)
for model in args.models:
    out = os.path.join(HERE, "results", f"nptel_en_in__{model}.log")
    t0 = time.time()
    with open(out, "w", encoding="utf-8") as f:
        code = subprocess.call([args.asr_python, "eval_asr.py", "--set", "nptel_en_in", "--one", model, "--modes", "forced"],
                               cwd=HERE, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
    with open(queue_log, "a", encoding="utf-8") as f:
        f.write(f"[{time.strftime('%H:%M:%S')}] nptel {model} exit {code} after {time.time() - t0:.0f} s\n")
with open(queue_log, "a", encoding="utf-8") as f:
    f.write(f"[{time.strftime('%H:%M:%S')}] nptel queue finished\n")
