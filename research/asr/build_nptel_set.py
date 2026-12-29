"""Builds a real Indian-accented English speech set from ONE shard of the NPTEL lecture corpus on Hugging Face.

    ..\\.venv\\Scripts\\python.exe -I build_nptel_set.py [--n 100]     -> nptel_en_in/manifest.json + audio/*.wav (not stored in git)

Source: skbose/indian-english-nptel-test, file data/test-00000-of-00054.parquet (472,678,056 bytes), anonymous download.
The dataset card declares no licence (the lectures are NPTEL course videos), so the shard is used for LOCAL EVALUATION ONLY:
it is kept out of git and must not be redistributed.

What it is evidence for: how a recogniser copes with real Indian-accented English lecturers (spontaneous speech, technical
vocabulary, many speakers). What it is not: finance sentences, short commands, Hindi, Bengali or code-mixed speech, or a
quiet-room microphone. It has no amounts, so the `amount` columns of eval_asr.py are meaningless for this set; read WER and CER.

A fixed random sample (seed 0) of clips of 3 to 20 seconds is taken from the shard, converted to 16 kHz mono WAV with ffmpeg.
"""
import argparse
import json
import os
import random
import subprocess
import sys
import wave

os.environ["HF_HUB_OFFLINE"] = "0"
from huggingface_hub import hf_hub_download  # noqa: E402
import polars as pl  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO, FILE, SIZE = "skbose/indian-english-nptel-test", "data/test-00000-of-00054.parquet", 472678056
COND = "nptel_en_in"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    args = ap.parse_args()
    path = hf_hub_download(REPO, FILE, repo_type="dataset", token=False, local_dir=os.path.join(HERE, "downloads", "nptel"))
    assert os.path.getsize(path) == SIZE, f"size mismatch: {os.path.getsize(path):,}"
    print(f"downloaded {os.path.getsize(path):,} bytes, size OK", flush=True)
    meta = pl.read_parquet(path, columns=["file_name", "speaker_name", "transcription_normalised"]).to_dicts()
    print(f"{len(meta)} clips in the shard, {len({m['speaker_name'] for m in meta})} speaker names", flush=True)
    order = list(range(len(meta)))
    random.Random(0).shuffle(order)
    out = os.path.join(HERE, COND)
    os.makedirs(os.path.join(out, "audio"), exist_ok=True)
    wanted = sorted(order[:args.n * 3])
    audio = (pl.scan_parquet(path).select("audio").with_row_index("i").filter(pl.col("i").is_in(wanted)).collect())
    blobs = {r["i"]: r["audio"]["bytes"] for r in audio.to_dicts()}
    print(f"read audio of {len(blobs)} candidate clips", flush=True)
    items = []
    for i in wanted:
        if len(items) >= args.n:
            break
        item_id = f"{COND}-{i:05d}"
        wav = os.path.join(out, "audio", item_id + ".wav")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", "pipe:0", "-ar", "16000", "-ac", "1", wav],
                       input=blobs[i], check=False)
        if not os.path.exists(wav):
            continue
        with wave.open(wav, "rb") as w:
            dur = w.getnframes() / w.getframerate()
        text = (meta[i]["transcription_normalised"] or "").strip()
        if not (3 <= dur <= 20) or not text:
            os.remove(wav)
            continue
        items.append({"id": item_id, "condition": COND, "lang": "en", "text": text, "tag": "lecture_speech",
                      "source_id": meta[i]["file_name"], "speaker": meta[i]["speaker_name"], "seconds": round(dur, 2)})
    items.sort(key=lambda it: it["id"])
    with open(os.path.join(out, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
    print(f"{COND}: {len(items)} clips, {sum(it['seconds'] for it in items):.0f} s of audio, {len({it['speaker'] for it in items})} speakers")


if __name__ == "__main__":
    sys.exit(main())
