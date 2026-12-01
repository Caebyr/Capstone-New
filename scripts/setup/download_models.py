"""
Download the detector, SAM and CLIP-L weights at the pinned revisions (results/detection/model_revisions.json), and unpack DOTA parts 2-3.

  set HF_HOME to the cache folder first (README, "Environment setup"), then:
  python -m scripts.setup.download_models           # weights, about 4 GB
  python -m scripts.setup.download_models --xview   # also the xView mirror (large)
  python -m scripts.setup.download_models --dota    # unpack data/raw/DOTA/part2.zip and part3.zip into images_part2_part3/

One worker and retries: parallel downloads failed on this laptop in November 2026. CLIP B/32 and RemoteCLIP: see the README.
"""
import argparse
import json
import os
import zipfile

SKIP = ["*.msgpack", "*.h5", "*.onnx", "tf_model*", "flax*", "*.ot", "model.safetensors"]
MODELS = {"google/owlv2-base-patch16-ensemble": (None, SKIP[:-1]), "IDEA-Research/grounding-dino-tiny": (None, SKIP), "facebook/sam-vit-base": (None, SKIP),
          "openai/clip-vit-large-patch14": (["*.json", "*.txt", "pytorch_model.bin"], None)}


def fetch(repo, rev, kind="model", allow=None, ignore=None):
    from huggingface_hub import snapshot_download
    for attempt in range(3):
        try:
            print(repo, rev, snapshot_download(repo, revision=rev, repo_type=kind, allow_patterns=allow, ignore_patterns=ignore, max_workers=1), flush=True)
            return
        except OSError as e:
            print(repo, "attempt", attempt, "failed:", str(e)[:150], flush=True)
    raise SystemExit(f"could not download {repo}")


def unpack_dota():
    dst = "data/raw/DOTA/images_part2_part3"
    os.makedirs(dst, exist_ok=True)
    for z in ("part2.zip", "part3.zip"):
        with zipfile.ZipFile(f"data/raw/DOTA/{z}") as f:
            for n in f.namelist():
                if n.lower().endswith(".png") and not os.path.exists(os.path.join(dst, os.path.basename(n))):
                    with f.open(n) as src, open(os.path.join(dst, os.path.basename(n)), "wb") as out:
                        out.write(src.read())
    print(len(os.listdir(dst)), "images in", dst)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--xview", action="store_true")
    ap.add_argument("--dota", action="store_true")
    a = ap.parse_args()
    if a.dota:
        unpack_dota()
    else:
        rev = json.load(open("results/detection/model_revisions.json"))
        for repo, (allow, ignore) in MODELS.items():
            fetch(repo, rev[repo], allow=allow, ignore=ignore)
        if a.xview:
            fetch("HichTala/xview", rev["HichTala/xview (dataset)"], kind="dataset")
