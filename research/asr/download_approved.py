"""Downloads exactly the files the owner approved on 2026-11-13, anonymously (no token is sent), and checks each size.

    ..\\.venv\\Scripts\\python.exe download_approved.py

  Systran/faster-whisper-tiny (MIT)            -> the local Hugging Face cache
  google/fleurs hi_in and bn_in dev (CC-BY-4.0) -> research/asr/downloads/fleurs/   (kept out of git)
Sizes were read from the Hugging Face API before asking. A file whose size differs from the approved one is reported and the
script stops. Nothing else is fetched.
"""
import os
import sys

os.environ["HF_HUB_OFFLINE"] = "0"
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
from huggingface_hub import hf_hub_download  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
FLEURS_DIR = os.path.join(HERE, "downloads", "fleurs")
MODEL_FILES = {"model.bin": 75538270, "tokenizer.json": 2203239, "vocabulary.txt": None, "config.json": None}
MODEL_TOTAL = 78207087          # the whole repository, including its README and .gitattributes, which are not fetched
FLEURS = {"data/hi_in/audio/dev.tar.gz": 131741732, "data/hi_in/dev.tsv": 249853,
          "data/bn_in/audio/dev.tar.gz": 278667778, "data/bn_in/dev.tsv": 465963}


def main():
    total = 0
    for name, expected in MODEL_FILES.items():
        path = hf_hub_download("Systran/faster-whisper-tiny", name, token=False)
        size = os.path.getsize(path)
        total += size
        ok = expected is None or size == expected
        print(f"{'OK ' if ok else 'SIZE MISMATCH'} Systran/faster-whisper-tiny/{name}: {size:,} bytes", flush=True)
        if not ok:
            return 1
    if total > MODEL_TOTAL:
        print(f"model files total {total:,} bytes, more than the approved {MODEL_TOTAL:,}")
        return 1
    for name, expected in FLEURS.items():
        path = hf_hub_download("google/fleurs", name, repo_type="dataset", local_dir=FLEURS_DIR, token=False)
        size = os.path.getsize(path)
        ok = size == expected
        print(f"{'OK ' if ok else 'SIZE MISMATCH'} google/fleurs/{name}: {size:,} bytes -> {os.path.relpath(path, HERE)}", flush=True)
        if not ok:
            return 1
    print("all approved files are present")
    return 0


if __name__ == "__main__":
    sys.exit(main())
