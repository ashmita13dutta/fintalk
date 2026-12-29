"""Builds a real-speech set from the FLEURS dev split (Google, CC-BY-4.0): people reading Wikipedia-style sentences.

    ..\\.venv\\Scripts\\python.exe -I build_fleurs_set.py hi_in [--n 100]      -> fleurs_hi_in_dev/manifest.json + audio/*.wav
    ..\\.venv\\Scripts\\python.exe -I build_fleurs_set.py bn_in [--n 100]

What it is evidence for: how a recogniser copes with real Hindi or Bengali speakers reading general sentences.
What it is not: finance sentences, spontaneous speech, code-mixed speech, or Indian-accented English. It has no amounts to check.
This is the DEV split, used for choosing a recogniser. The FLEURS test split is not downloaded and stays unused, for a final
figure once a choice is made.

A fixed random sample of `--n` clips (seed 0) is taken from dev.tsv. The archive is treated as untrusted: only members named
dev/<name>.wav are read, and each is written under its base name into this set's own audio folder.
"""
import argparse
import json
import os
import random
import re
import tarfile

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, "downloads", "fleurs", "data")
MEMBER = re.compile(r"^dev/([A-Za-z0-9_.-]+\.wav)$")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("config", choices=["hi_in", "bn_in"])
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    lang = args.config.split("_")[0]
    rows = []
    with open(os.path.join(SRC, args.config, "dev.tsv"), encoding="utf-8") as f:
        for line in f:
            cols = line.rstrip("\n").split("\t")
            if len(cols) >= 3 and cols[1].endswith(".wav"):
                rows.append({"file": cols[1], "text": cols[2], "gender": cols[-1] if len(cols) >= 7 else None})
    rows.sort(key=lambda r: r["file"])
    random.Random(0).shuffle(rows)
    chosen = {r["file"]: r for r in rows[:args.n]}
    out = os.path.join(HERE, f"fleurs_{args.config}_dev")
    audio = os.path.join(out, "audio")
    os.makedirs(audio, exist_ok=True)
    cond = f"fleurs_{args.config}_dev"
    items = []
    with tarfile.open(os.path.join(SRC, args.config, "audio", "dev.tar.gz"), "r:gz") as tar:
        for member in tar:
            m = MEMBER.match(member.name)
            if not (m and member.isfile() and m.group(1) in chosen):
                continue
            name = m.group(1)
            item_id = f"{cond}-{os.path.splitext(name)[0]}"
            with tar.extractfile(member) as src, open(os.path.join(audio, item_id + ".wav"), "wb") as dst:
                dst.write(src.read())
            items.append({"id": item_id, "condition": cond, "lang": lang, "text": chosen[name]["text"], "tag": "read_speech",
                          "source_id": name, "gender": chosen[name]["gender"]})
    items.sort(key=lambda it: it["id"])
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    print(f"{cond}: {len(rows)} clips in dev.tsv, {len(chosen)} sampled, {len(items)} extracted; "
          f"{len(chosen) - len(items)} sampled clips were not in the archive")


if __name__ == "__main__":
    main()
