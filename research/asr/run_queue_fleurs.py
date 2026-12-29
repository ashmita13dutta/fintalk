"""Runs the two FLEURS sets through each recogniser after the NPTEL queue has finished (clean timings).

    python -u run_queue_fleurs.py --asr-python "<python that has faster-whisper>"
"""
import argparse
import os
import subprocess
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--asr-python", required=True)
ap.add_argument("--models", nargs="+", default=["tiny", "base", "small"])
args = ap.parse_args()
queue_log = os.path.join(HERE, "results", "queue.log")
while "nptel queue finished" not in open(queue_log, encoding="utf-8").read():
    time.sleep(60)
time.sleep(30)
for set_name in ("fleurs_hi_in_dev", "fleurs_bn_in_dev"):
    for model in args.models:
        t0 = time.time()
        with open(os.path.join(HERE, "results", f"{set_name}__{model}.log"), "w", encoding="utf-8") as f:
            code = subprocess.call([args.asr_python, "eval_asr.py", "--set", set_name, "--one", model, "--modes", "auto", "forced"],
                                   cwd=HERE, stdout=f, stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONIOENCODING="utf-8"))
        with open(queue_log, "a", encoding="utf-8") as f:
            f.write(f"[{time.strftime('%H:%M:%S')}] fleurs {set_name} {model} exit {code} after {time.time() - t0:.0f} s\n")
with open(queue_log, "a", encoding="utf-8") as f:
    f.write(f"[{time.strftime('%H:%M:%S')}] fleurs queue finished\n")
