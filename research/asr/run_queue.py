"""Runs the measurements that need a quiet machine, one after another, once the language-model run has finished.

    ..\\.venv\\Scripts\\python.exe -u run_queue.py --asr-python "<python that has faster-whisper>"

  1. wait for nlu_baseline/results/stage2_selection_driver.log to say the stage 2 selection has ended
  2. check that the approved downloads are complete (download_approved.py lists them)
  3. text-pipeline latency (performance/bench_core.py)                         -> performance/results/bench_core_idle.txt
  4. build the two FLEURS dev sets                                            -> fleurs_hi_in_dev/, fleurs_bn_in_dev/
  5. every recogniser on every set, one process per model and set             -> results/*.json and results/*.log
Each step is appended to results/queue.log. Downloaded audio is read with Python's isolated mode (-I) when the recogniser's
environment still imports under it.
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH = os.path.dirname(HERE)
DRIVER_LOG = os.path.join(RESEARCH, "nlu_baseline", "results", "stage2_selection_driver.log")
RESULTS = os.path.join(HERE, "results")
EXPECTED = {"data/hi_in/audio/dev.tar.gz": 131741732, "data/hi_in/dev.tsv": 249853,
            "data/bn_in/audio/dev.tar.gz": 278667778, "data/bn_in/dev.tsv": 465963}


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)
    with open(os.path.join(RESULTS, "queue.log"), "a", encoding="utf-8") as f:
        f.write(line + "\n")


def run(cmd, out_path, cwd=HERE):
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    t0 = time.time()
    with open(out_path, "w", encoding="utf-8") as f:
        code = subprocess.call(cmd, cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=env)
    log(f"exit {code} after {time.time() - t0:.0f} s: {' '.join(os.path.basename(c) if os.sep in c else c for c in cmd)}")
    return code


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asr-python", required=True)
    ap.add_argument("--models", nargs="+", default=["tiny", "base", "small"])
    ap.add_argument("--fleurs-n", type=int, default=100)
    ap.add_argument("--max-wait-h", type=float, default=5)
    args = ap.parse_args()
    os.makedirs(RESULTS, exist_ok=True)
    os.makedirs(os.path.join(RESEARCH, "performance", "results"), exist_ok=True)

    deadline = time.time() + args.max_wait_h * 3600
    while time.time() < deadline:
        text = open(DRIVER_LOG, encoding="utf-8").read() if os.path.exists(DRIVER_LOG) else ""
        if "stage 2 selection finished" in text or "stopping before" in text:
            break
        time.sleep(30)
    else:
        log("the language-model run did not finish in time: nothing was measured")
        return 1
    log("language-model run has ended; waiting 60 s for memory to settle")
    time.sleep(60)

    fleurs = os.path.join(HERE, "downloads", "fleurs")
    missing = [n for n, size in EXPECTED.items() if not os.path.exists(os.path.join(fleurs, n)) or os.path.getsize(os.path.join(fleurs, n)) != size]
    if missing:
        log(f"approved downloads incomplete, FLEURS sets skipped: {missing}")

    run([sys.executable, "bench_core.py", "--turns", "2000"], os.path.join(RESEARCH, "performance", "results", "bench_core_idle.txt"),
        cwd=os.path.join(RESEARCH, "performance"))

    sets = ["synthetic_v1"]
    if not missing:
        for config in ("hi_in", "bn_in"):
            if run([sys.executable, "-I", "build_fleurs_set.py", config, "--n", str(args.fleurs_n)],
                   os.path.join(RESULTS, f"build_fleurs_{config}.log")) == 0:
                sets.append(f"fleurs_{config}_dev")
    isolated = subprocess.call([args.asr_python, "-I", "-c", "import faster_whisper, numpy"], stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL) == 0
    log(f"recogniser environment imports in isolated mode: {isolated}")
    for set_name in sets:
        flags = ["-I"] if isolated and set_name != "synthetic_v1" else []
        for model in args.models:
            run([args.asr_python] + flags + ["eval_asr.py", "--set", set_name, "--one", model],
                os.path.join(RESULTS, f"{set_name}__{model}.log"))
    log("queue finished")
    return 0


if __name__ == "__main__":
    sys.exit(main())
