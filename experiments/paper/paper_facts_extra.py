"""
Fact checks behind docs/paper/CLARIFICATIONS_FOR_PAPER.md (13 October 2026).

These ran as one-off commands in October and were saved here on 2 December 2026, with the computation unchanged
(only file paths and the --out option are new). `results/paper_facts/` holds the October outputs.

  python -m experiments.paper.paper_facts_extra duplicates        # exact duplicate crops among the paper's samples -> exact_duplicate_crops.json
  python -m experiments.paper.paper_facts_extra visdrone_groups   # what VisDrone file-name prefixes group            -> visdrone_prefix_groups.json
  python -m experiments.paper.paper_facts_extra clip_weights      # CLIP .bin vs .safetensors, and which one is loaded -> clip_weight_files.json
  python -m experiments.paper.paper_facts_extra decode OUT.npz [--pillow-dir DIR]   # decode ten VisDrone JPEGs with one Pillow build
  python -m experiments.paper.paper_facts_extra decode_compare A.npz B.npz          # compare two such files pixel by pixel
  python -m experiments.paper.paper_facts_extra records TRANSCRIPT_A TRANSCRIPT_B OUT.txt   # excerpts of the August run logs (needs the local session logs)

Add `--out DIR` to write the first three somewhere other than results/paper_facts (for a re-check).
The crop-identity files in the same folder come from verify_crop_identity.py (--tag names the file).
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import os
import re
import sys

import numpy as np

VISDRONE_IMAGES = "data/raw/VisDrone/VisDrone2019-DET-train/images"
HF_CACHE = r"D:\C drive data\Kabir Oberoi\.cache\huggingface\hub"
CLIP_REPO = "models--openai--clip-vit-base-patch32"
BIN_SNAPSHOT, SAFETENSORS_SNAPSHOT = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268", "c237dc49a33fc61debc9276459120b7eac67e7ef"


def save(out_dir, name, obj):
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, name), "w") as f:
        json.dump(obj, f, indent=2)
    print("wrote", os.path.join(out_dir, name))


def duplicates(args):
    """Pairs of evaluated crops whose embeddings are identical (cosine > 0.999999) in every encoder."""
    from src.crop_sets import LISTS, TASKS, read_manifest
    used = {}
    for spec in TASKS.values():
        for d in ("overhead", "uav"):
            for name, cats in spec[d]:
                used.setdefault(name, set()).update(cats)
    out = {}
    for name, (prefixes, _) in LISTS.items():
        rows = read_manifest(name)
        keep = np.array([r["label"] in used[name] for r in rows])
        res = {}
        for m, prefix in prefixes.items():
            f = np.load(prefix + "_feats.npy").astype(np.float64)
            S = f @ f.T
            iu = np.triu_indices(len(f), 1)
            res[m] = [(int(i), int(j)) for i, j in zip(*iu) if S[i, j] > 0.999999 and keep[i] and keep[j]]
        pairs = sorted(set.intersection(*[set(v) for v in res.values()]))
        detail = [{"rows": [i, j], "labels": [rows[i]["label"], rows[j]["label"]], "sources": [rows[i]["source_image"], rows[j]["source_image"]],
                   "boxes": [[int(rows[k][c]) for c in ("x1", "y1", "x2", "y2")] for k in (i, j)],
                   "sizes": [[int(rows[k]["width"]), int(rows[k]["height"])] for k in (i, j)]} for i, j in pairs]
        out[name] = {"evaluated_crops": int(keep.sum()), "exact_duplicate_pairs_in_every_encoder": len(pairs),
                     "per_encoder_counts": {m: len(v) for m, v in res.items()}, "pairs": detail}
        print(name, "evaluated", int(keep.sum()), "| duplicate pairs:", len(pairs))
    save(args.out, "exact_duplicate_crops.json", out)


def visdrone_groups(args):
    """Are images that share a VisDrone file-name prefix video frames of one scene? Compares small grey thumbnails within and across groups."""
    from PIL import Image
    files = sorted(os.listdir(VISDRONE_IMAGES))
    groups = collections.defaultdict(list)
    for f in files:
        p = f[:-4].split("_")
        groups[p[0]].append((f, int(p[1]), int(p[3])))
    kinds = {g: "all frame field = 00000" if sorted({fr for _, fr, _ in items}) == [0] else "frame field varies" for g, items in groups.items()}
    thumbs = {}
    for f in files:
        with Image.open(os.path.join(VISDRONE_IMAGES, f)) as im:
            im.draft("L", (64, 64))
            t = np.asarray(im.convert("L").resize((16, 16), Image.BILINEAR), dtype=np.float64).ravel()
        thumbs[f] = (t - t.mean()) / (t.std() + 1e-9)
    rng = np.random.default_rng(0)
    mean_corr = lambda pairs: float(np.mean([thumbs[a] @ thumbs[b] / 256 for a, b in pairs]))
    within = {k: [] for k in set(kinds.values())}
    for g, items in groups.items():
        fs = [f for f, _, _ in items]
        if len(fs) < 2:
            continue
        for _ in range(min(40, len(fs) * 2)):
            a, b = rng.choice(len(fs), 2, replace=False)
            within[kinds[g]].append((fs[a], fs[b]))
    across, gl = [], list(groups)
    while len(across) < 6000:
        g1, g2 = rng.choice(len(gl), 2, replace=False)
        across.append((groups[gl[g1]][rng.integers(len(groups[gl[g1]]))][0], groups[gl[g2]][rng.integers(len(groups[gl[g2]]))][0]))
    out = {"n_images": len(files), "n_prefix_groups": len(groups), "group_kinds": dict(collections.Counter(kinds.values())),
           "thumbnail_correlation_16x16_grey": {"across_groups": mean_corr(across), **{f"within_group ({k})": mean_corr(v) for k, v in within.items()}},
           "pairs": {"across": len(across), **{k: len(v) for k, v in within.items()}}}
    near, far = [], []
    for g, items in groups.items():
        if kinds[g] != "frame field varies":
            continue
        it = sorted(items, key=lambda x: x[1])
        near += [(a[0], b[0]) for a, b in zip(it, it[1:])]
        if len(it) >= 4:
            far.append((it[0][0], it[-1][0]))
    out["thumbnail_correlation_16x16_grey"]["adjacent frames in a varying group"] = mean_corr(near)
    out["thumbnail_correlation_16x16_grey"]["first vs last frame in a varying group"] = mean_corr(far)
    for name, cats in (("p1_visdrone_heldout", {"small-vehicle", "large-vehicle"}), ("p2_visdrone", {"car", "bus", "truck"})):
        rows = [r for r in csv.DictReader(open(f"results/crop_manifests/{name}.csv")) if r["label"] in cats]
        per_group = collections.Counter(r["sequence"] for r in rows)
        out[name] = {"evaluated_crops": len(rows), "crops_by_group_kind": dict(collections.Counter(kinds[r["sequence"]] for r in rows)),
                     "groups_by_kind": dict(collections.Counter(kinds[g] for g in {r["sequence"] for r in rows})),
                     "largest_share_of_crops_in_one_group": max(per_group.values()) / len(rows), "top_groups": per_group.most_common(5)}
    save(args.out, "visdrone_prefix_groups.json", out)


def clip_weights(args):
    """The two published CLIP B/32 weight files hold the same tensors; which one transformers loads."""
    import logging

    import torch
    import transformers
    from safetensors.torch import load_file
    from transformers import CLIPModel
    snap = os.path.join(HF_CACHE, CLIP_REPO, "snapshots")
    bin_path = os.path.join(snap, BIN_SNAPSHOT, "pytorch_model.bin")
    st_path = os.path.join(snap, SAFETENSORS_SNAPSHOT, "model.safetensors")
    a, b = torch.load(bin_path, map_location="cpu", weights_only=True), load_file(st_path)
    ka, kb = set(a), set(b)
    common = sorted(ka & kb)
    res = {"bin_file": bin_path, "safetensors_file": st_path, "bin_tensors": len(a), "safetensors_tensors": len(b),
           "keys_only_in_bin": sorted(ka - kb), "keys_only_in_safetensors": sorted(kb - ka), "common_tensors": len(common),
           "common_tensors_not_bit_identical": [k for k in common if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype or not torch.equal(a[k], b[k])],
           "parameters_compared": int(sum(a[k].numel() for k in common)),
           "max_abs_difference_over_common": float(max((a[k].double() - b[k].double()).abs().max() for k in common if a[k].is_floating_point()))}
    buf = io.StringIO()
    transformers.logging.set_verbosity_info()
    transformers.logging.get_logger("transformers").addHandler(logging.StreamHandler(buf))
    m = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", revision=BIN_SNAPSHOT)
    res["transformers_version"] = transformers.__version__
    res["from_pretrained_log"] = [l for l in buf.getvalue().splitlines() if "loading weights file" in l or "safetensors" in l.lower()]
    sd = m.state_dict()
    res["loaded_model_params_equal_bin"] = all(torch.equal(sd[k], a[k]) for k in sd if k in a)
    res["loaded_model_keys_missing_from_bin"] = sorted(set(sd) - ka)
    save(args.out, "clip_weight_files.json", res)


def decode(args):
    """Decode ten VisDrone JPEGs with the installed Pillow, or with another build given by --pillow-dir."""
    if args.pillow_dir:
        sys.path.insert(0, os.path.abspath(args.pillow_dir))  # must precede the PIL import
    import PIL
    from PIL import Image, features
    files = sorted(os.listdir(VISDRONE_IMAGES))[::647][:10]
    out = {f: np.asarray(Image.open(os.path.join(VISDRONE_IMAGES, f)).convert("RGB")) for f in files}
    np.savez_compressed(args.paths[0], **out)
    print(PIL.__version__, "libjpeg-turbo:", features.check_feature("libjpeg_turbo"), "jpeg lib:", features.version("jpg"),
          {f: hashlib.md5(a.tobytes()).hexdigest()[:10] for f, a in list(out.items())[:3]})


def decode_compare(args):
    a, b = np.load(args.paths[0]), np.load(args.paths[1])
    for f in a.files:
        d = np.abs(a[f].astype(int) - b[f].astype(int))
        print(f"{f} {a[f].shape}: {100 * (d.max(-1) > 0).mean():.2f}% pixels differ, max diff {d.max()}, mean abs {d.mean():.3f}")


def records(args):
    """Verbatim excerpts of the August environment prints and run logs, from the local session logs (JSONL). The line numbers are fixed."""
    A, B, out_path = args.paths
    out = ["ORIGINAL-ENVIRONMENT AND RUN RECORDS (verbatim excerpts from pre-reset Claude Code session transcripts)",
           "Source A: " + A + "  (13 Aug - 19 Sep 2026)", "Source B: " + B + "  (19 - 21 Sep 2026)",
           "Line numbers are JSONL line numbers. Timestamps are UTC (IST = UTC + 5:30). Tool results are quoted as stored.", ""]

    def tool_pairs(path, want_lines):
        uses = {}
        for ln, line in enumerate(open(path, encoding="utf-8", errors="replace"), 1):
            try:
                o = json.loads(line)
            except ValueError:
                continue
            c = (o.get("message") or {}).get("content")
            for x in c if isinstance(c, list) else []:
                if not isinstance(x, dict):
                    continue
                if x.get("type") == "tool_use" and ln in want_lines:
                    uses[x["id"]] = [ln, o.get("timestamp", "")[:19], (x.get("input") or {}).get("command") or "", None]
                elif x.get("type") == "tool_result" and x.get("tool_use_id") in uses:
                    r = x.get("content")
                    uses[x["tool_use_id"]][3] = "\n".join(y.get("text", "") for y in r if isinstance(y, dict)) if isinstance(r, list) else r
        return sorted(uses.values())

    def add(src, items, cap=6000):
        for ln, ts, cmd, res in items:
            res = res or "(result not captured in this record)"
            if len(res) > cap:
                res = res[:cap // 2] + "\n   [... middle omitted ...]\n" + res[-cap // 2:]
            out.extend([f"----- Source {src}, line {ln}, {ts}Z", "$ " + cmd.strip(), "--> " + res.strip(), ""])

    out.append("=== 1. Environment prints from the original interpreter C:\\anaconda\\envs\\hf\\python.exe ===")
    add("A", tool_pairs(A, {170, 195, 235, 238, 241, 328, 1196, 2240, 2188}))
    for ln, line in enumerate(open(A, encoding="utf-8", errors="replace"), 1):
        if ln == 366:
            o = json.loads(line)
            m = re.search(r"torch 2\.5\.1 cuda True.{0,120}", json.dumps(o, ensure_ascii=False))
            out.extend([f"----- Source A, line 366, {o.get('timestamp', '')[:19]}Z (output of the transformers==4.49.0 load test started at line 359)",
                        "--> " + (m.group(0).replace("\\n", "\n") if m else "(pattern not found)"), ""])
            break
    add("B", tool_pairs(B, {164}))
    out.append("=== 2. Embedding runs (commands and logs) ===")
    add("A", tool_pairs(A, {1393, 1578, 1699, 1737, 2296}), cap=9000)
    seen = set()
    for ln, line in enumerate(open(A, encoding="utf-8", errors="replace"), 1):
        if 1393 <= ln <= 2400 and "<event>" in line:
            o = json.loads(line)
            for m in re.finditer(r"<event>(.*?)</event>", json.dumps(o, ensure_ascii=False), re.S):
                keep = [l for l in m.group(1).replace("\\n", "\n").splitlines()
                        if re.search(r"raw|subsampled|done:|DONE|device|l2_drift|loading|INSUFFICIENT|seed|Traceback|Error", l)]
                if keep and "\n".join(keep) not in seen:
                    seen.add("\n".join(keep))
                    out.extend([f"----- Source A, line {ln}, {o.get('timestamp', '')[:19]}Z (monitor event)"] + keep + [""])
    out.append("=== 3. Final figure generation ===")
    add("B", tool_pairs(B, {965, 993}))
    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(out))
    print("wrote", out_path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["duplicates", "visdrone_groups", "clip_weights", "decode", "decode_compare", "records"])
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--out", default="results/paper_facts")
    ap.add_argument("--pillow-dir", default=None)
    a = ap.parse_args()
    globals()[a.cmd](a)
