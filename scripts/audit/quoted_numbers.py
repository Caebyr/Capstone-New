"""
Numbers quoted in PROJECT_EXPLAINED.md that no experiment script prints. Each was first computed with a one-off command;
this script recomputes all of them from the data, ground truth, caches and result files.

  python -m scripts.audit.quoted_numbers      # CPU, a few minutes -> results/quoted_numbers.json, results/quoted_numbers.md

  size_filter       share of boxes whose short side is >= 16 px, per dataset and class                      (3, 6.11, 9)
  input_size        median short side of the scored boxes, original pixels and after OWLv2's 960 px resize   (6.11)
  visdrone_overlap  held-out VisDrone images whose file-name group also appears among the training images    (5, 9)
  splits            benchmark and training scenes / images                                                   (6.16-6.18)
  old_vs_new        cosine between the August embeddings and the November re-encoding of the same crops      (9)
  balanced_accuracy four-way accuracy averaged over categories, full-scale sample                            (6.8)
  detector_ratio    drone AP50 / overhead AP50 per class                                                     (6.11, 8)
  unique_objects    rows and different boxes in the object-level table                                       (8)
  quality_gap       share of the accuracy gap closed by each C3 variant                                      (6.15)
"""
import collections
import csv
import gzip
import json
import os

import numpy as np

from src.crop_sets import LISTS, read_manifest
from src.dataset import VISDRONE_CLASSES, parse_dota_label, split_visdrone_images
from src.detection_data import XVIEW_D2
from src.full_scale import DOTA_IMG_DIRS, DOTA_LABEL_DIR, VISDRONE_BASE, iter_xview, xview_category_names

GT, OUT = "data/processed/detection/gt", "results"
PAIRS = {"small-vehicle": ("dota_tiles", "visdrone_ho_D1"), "large-vehicle": ("dota_tiles", "visdrone_ho_D1"), "car": ("xview_val", "visdrone_ho_D2"),
         "bus": ("xview_val", "visdrone_ho_D2"), "truck": ("xview_val", "visdrone_ho_D2"), "building": ("xview_val", "uavid_tv")}


def load(p):
    return json.load(open(p))


def size_filter():
    total, kept = collections.Counter(), collections.Counter()
    for d in DOTA_IMG_DIRS:
        for f in os.listdir(d):
            p = os.path.join(DOTA_LABEL_DIR, f.replace(".png", ".txt"))
            for b in parse_dota_label(p) if os.path.exists(p) else []:
                if b[4] in ("small-vehicle", "large-vehicle"):
                    total["DOTA " + b[4]] += 1
                    kept["DOTA " + b[4]] += min(b[2] - b[0], b[3] - b[1]) >= 16
    for f in os.listdir(f"{VISDRONE_BASE}/annotations"):
        for line in open(f"{VISDRONE_BASE}/annotations/{f}"):
            q = line.strip().split(",")
            c = VISDRONE_CLASSES.get(int(q[5])) if len(q) > 5 else None
            if c in ("car", "van", "truck", "bus"):
                total["VisDrone " + c] += 1
                kept["VisDrone " + c] += min(int(q[2]), int(q[3])) >= 16
    names, short = xview_category_names(), collections.defaultdict(list)
    for split in ("train", "validation"):
        for _, r in iter_xview(split, columns=["objects"]):
            for c, (x, y, w, h) in zip(r["objects"]["category"], r["objects"]["bbox"]):
                c = XVIEW_D2.get(names[c])
                if c:
                    key = f"xView {split} {c}"
                    total[key] += 1
                    kept[key] += min(w, h) >= 16
                    short[key].append(min(w, h))
    return {k: {"boxes": total[k], "kept": int(kept[k]), "percent": round(100 * kept[k] / total[k], 1),
                **({"median_short_side_px": float(np.median(short[k]))} if k in short else {})} for k in sorted(total)}


def input_size():
    out = {}
    for s in ("dota_tiles", "xview_val", "visdrone_ho_D1", "visdrone_ho_D2", "uavid_tv"):
        g = load(f"{GT}/{s}.json")
        name = {c["id"]: c["name"] for c in g["categories"]}
        side = {i["id"]: max(i["width"], i["height"]) for i in g["images"]}
        d = collections.defaultdict(list)
        for a in g["annotations"]:
            if not a["iscrowd"]:
                d[name[a["category_id"]]].append((min(a["bbox"][2:]), min(a["bbox"][2:]) * 960 / side[a["image_id"]]))
        out[s] = {c: {"boxes": len(v), "median_short_px": round(float(np.median([x[0] for x in v])), 1),
                      "median_short_px_in_owlv2_input": round(float(np.median([x[1] for x in v])), 1)} for c, v in d.items()}
    return out


def visdrone_overlap():
    train, held = split_visdrone_images(f"{VISDRONE_BASE}/annotations", 0.2, 1234)
    groups = {f.split("_")[0] for f in train}
    return {"train_images": len(train), "held_out_images": len(held), "held_out_sharing_a_group_with_training": sum(f.split("_")[0] in groups for f in held)}


def splits():
    test = {i["source"] for i in load(f"{GT}/dota_tiles.json")["images"]}
    scenes, boxes = 0, collections.Counter()
    for d in DOTA_IMG_DIRS:
        for f in os.listdir(d):
            p = os.path.join(DOTA_LABEL_DIR, f.replace(".png", ".txt"))
            if f in test or not os.path.exists(p):
                continue
            c = [b[4] for b in parse_dota_label(p) if b[4] in ("small-vehicle", "large-vehicle")]
            scenes += bool(c)
            boxes.update(c)
    return {"dota_benchmark_scenes": len(test), "dota_other_scenes_with_vehicles": scenes, "boxes_in_those": dict(boxes)}


def old_vs_new():
    man = list(csv.DictReader(gzip.open("results/full_scale/encode_manifest.csv.gz", "rt", encoding="utf-8")))
    key = lambda ds, src, b: (ds, src, *map(int, b))
    box_id = {key(r["dataset"], r["source_image"], (r["x1"], r["y1"], r["x2"], r["y2"])): r["box_id"] for r in man}
    new = {}
    for m in ("clip", "remoteclip", "finetuned"):
        ids = open(f"embeddings/full_scale/{m}_box_ids.txt").read().split()
        new[m] = (np.load(f"embeddings/full_scale/{m}_feats.npy", mmap_mode="r"), {b: i for i, b in enumerate(ids)})
    out = {}
    for lst, (prefixes, _) in LISTS.items():
        rows = read_manifest(lst)
        for m, prefix in prefixes.items():
            old, cos = np.load(prefix + "_feats.npy"), []
            for i, r in enumerate(rows):
                b = box_id.get(key(r["dataset"], r["source_image"], (r["x1"], r["y1"], r["x2"], r["y2"])))
                if b is not None and b in new[m][1]:
                    cos.append(float(old[i] @ new[m][0][new[m][1][b]]))
            if cos:
                out[f"{lst} {m}"] = {"shared_crops": len(cos), "min_cosine": round(min(cos), 6), "median_cosine": round(float(np.median(cos)), 6)}
    return out


def balanced_accuracy():
    R, out = load("results/full_scale/drift_full_scale.json"), {}
    for t in ("P1", "P2+P3"):
        for m, c in R["tasks"][t]["classification_full"].items():
            out[f"{t} {m}"] = {d: round(100 * float(np.mean([v["recall"] for v in c[d]["per_category"].values()])), 1) for d in ("overhead", "uav")}
    return out


def detector_ratio():
    D = load("results/detection/detection_results.json")["detectors"]
    ap = lambda m, s, c: D[m]["per_set"][s]["class_aware"][c]["AP50"]
    return {m: {c: round(ap(m, u, c) / ap(m, o, c), 1) for c, (o, u) in PAIRS.items()} for m in D}


def unique_objects():
    rows = list(csv.DictReader(gzip.open("results/detection/object_table.csv.gz", "rt", encoding="utf-8")))
    return {"rows": len(rows), "different_boxes": len({(x["image"], x["x"], x["y"], x["w"], x["h"]) for x in rows})}


def quality_gap():
    out = {}
    for m, r in load("results/full_scale/controls_quality.json")["models"].items():
        C = r["classification"]
        out[m] = {met: {v: round(100 * (C["original"][met] - C[v][met]) / (C["original"][met] - C["overhead"][met])) for v in C if v not in ("overhead", "original")}
                  for met in ("bal", "acc")}
    return out


def main():
    res = {}
    for f in (size_filter, input_size, visdrone_overlap, splits, old_vs_new, balanced_accuracy, detector_ratio, unique_objects, quality_gap):
        res[f.__name__] = f()
        print(f.__name__, "done", flush=True)
    with open(f"{OUT}/quoted_numbers.json", "w") as fh:
        json.dump(res, fh, indent=1)
    L = ["# Numbers quoted in PROJECT_EXPLAINED.md", "", "Written by `python -m scripts.audit.quoted_numbers`; the docstring there says where each block is used.", ""]
    for k, v in res.items():
        L += [f"## {k}", "", "```json", json.dumps(v, indent=1), "```", ""]
    with open(f"{OUT}/quoted_numbers.md", "w", encoding="utf-8") as fh:
        fh.write("\n".join(L))


if __name__ == "__main__":
    main()
