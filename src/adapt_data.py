"""Development and training images for Steps 2 and 3 (prompt search, OWLv2 adapter). Never the benchmark test images.

  dota      scenes with vehicles that are NOT among the 80 benchmark scenes; 100 development scenes, the rest training.
            1024 px tiles, stride 1024, cut on the fly (same rules as detection_data.build_dota_tiles).
  xview     TRAIN chips of the pinned mirror (the benchmark uses the validation split). Development: rows 0-2,499;
            training: rows 4,000-17,999; rows in between and the last 2,881 rows (next to the validation split) are unused.
            Chips carry no scene id, so overlap in location with the validation chips cannot be excluded.
  visdrone  TRAINING 80% images (the benchmark uses the held-out 20%). File-name groups overlap with the held-out images.

Labels, ignore rules and the 16 px minimum are those of src/detection_data.py (CocoBuilder).
records(split) yields (image id, PIL image) in the order of the returned COCO ground truth.
"""
import io
import os
import random

from PIL import Image

from src.dataset import MIN_CROP_SIZE, VISDRONE_CLASSES, parse_dota_label, split_visdrone_images
from src.detection_data import (KEEP_FRAC, VISDRONE_D1, VISDRONE_D2, VISDRONE_IGNORE_D2, XVIEW_D2, XVIEW_IGNORE, CocoBuilder, _clip_to_tile)
from src.full_scale import DOTA_IMG_DIRS, DOTA_LABEL_DIR, VISDRONE_BASE, iter_xview, xview_category_names

SEED = 20261204
XV_DEV, XV_TRAIN = range(0, 2500), range(4000, 18000)
N = {"dota_dev": 100, "xview_dev": 1000, "visdrone_dev": 200, "dota_train": None, "xview_train": 2500, "visdrone_train": 800}
TILE = 1024
Image.MAX_IMAGE_PIXELS = None


def coco_json(cb):
    """CocoBuilder.save without writing: ignore regions are repeated for every evaluated class."""
    from src.detection_data import CAT_ID, CATS
    anns, ids = [], [CAT_ID[c] for c in cb.eval_categories]
    for a in cb.anns:
        if a["iscrowd"]:
            anns += [dict(a, category_id=c) for c in ids]
        elif a["category_id"] in ids:
            anns.append(dict(a))
    for k, a in enumerate(anns):
        a["id"] = k + 1
    return {"info": {"set": cb.name, "eval_categories": cb.eval_categories, "note": cb.note}, "images": cb.images, "annotations": anns, "categories": CATS}


def dota_scenes(test_sources):
    """(development scenes, training scenes); none is a benchmark scene."""
    paths = [os.path.join(d, f) for d in DOTA_IMG_DIRS for f in sorted(os.listdir(d))]
    ok = []
    for p in paths:
        lp = os.path.join(DOTA_LABEL_DIR, os.path.basename(p).replace(".png", ".txt"))
        if os.path.basename(p) not in test_sources and os.path.exists(lp) and any(b[4] in ("small-vehicle", "large-vehicle") for b in parse_dota_label(lp)):
            ok.append(p)
    ok.sort(key=os.path.basename)
    random.Random(SEED).shuffle(ok)
    return ok[:N["dota_dev"]], ok[N["dota_dev"]:]


def _dota(paths, name):
    cb, items = CocoBuilder(name, ["small-vehicle", "large-vehicle"], "1024 px tiles, not benchmark scenes"), []
    for p in paths:
        boxes = []
        with open(os.path.join(DOTA_LABEL_DIR, os.path.basename(p)[:-4] + ".txt")) as f:
            for line in f:
                q = line.strip().split()
                if len(q) < 9 or q[8] not in ("small-vehicle", "large-vehicle"):
                    continue
                try:
                    c = list(map(float, q[:8]))
                except ValueError:
                    continue
                boxes.append((int(min(c[0::2])), int(min(c[1::2])), int(max(c[0::2])), int(max(c[1::2])), q[8], q[9] if len(q) > 9 else "0"))
        with Image.open(p) as im:
            W, H = im.size
        for ty in range(0, H, TILE):
            for tx in range(0, W, TILE):
                tw, th = min(TILE, W - tx), min(TILE, H - ty)
                if tw < 256 or th < 256:
                    continue
                iid = cb.add_image(f"{os.path.basename(p)}@{tx},{ty}", tw, th, source=os.path.basename(p))
                items.append((iid, ("dota", p, (tx, ty, tx + tw, ty + th))))
                for x1, y1, x2, y2, cls, diff in boxes:
                    b, frac = _clip_to_tile((max(0, x1), max(0, y1), min(W, x2), min(H, y2)), tx, ty, tw, th)
                    if b is not None:
                        cb.add_box(iid, cls, *b, ignore=(frac < KEEP_FRAC or diff == "1"))
    return cb, items


def _xview(rows, name):
    """rows: set of parquet row indices of the train split."""
    names = xview_category_names()
    cb, items = CocoBuilder(name, ["car", "bus", "truck", "building"], "xView train chips"), []
    for i, r in iter_xview("train", columns=["objects"]):
        if i not in rows:
            continue
        iid = cb.add_image(f"xview_train_{i}", 512, 512, source=f"xview_train_{i}", row=i)
        items.append((iid, ("xview", i, None)))
        for cid, (x, y, w, h) in zip(r["objects"]["category"], r["objects"]["bbox"]):
            box = (max(0, x), max(0, y), min(512, x + w), min(512, y + h))
            if names[cid] in XVIEW_D2:
                cb.add_box(iid, XVIEW_D2[names[cid]], *box)
            elif names[cid] in XVIEW_IGNORE:
                cb.add_box(iid, None, *box, ignore=True)
    return cb, items


def _visdrone(files, task, name):
    img_dir, ann_dir = os.path.join(VISDRONE_BASE, "images"), os.path.join(VISDRONE_BASE, "annotations")
    cb = CocoBuilder(name, ["small-vehicle", "large-vehicle"] if task == "D1" else ["car", "bus", "truck"], "VisDrone training 80%")
    items = []
    for f in files:
        p = os.path.join(img_dir, f.replace(".txt", ".jpg"))
        with Image.open(p) as im:
            W, H = im.size
        iid = cb.add_image(p, W, H, source=f)
        items.append((iid, ("file", p, None)))
        for line in open(os.path.join(ann_dir, f)):
            q = line.strip().split(",")
            if len(q) < 6:
                continue
            x, y, w, h, cid = int(q[0]), int(q[1]), int(q[2]), int(q[3]), int(q[5])
            box = (max(0, x), max(0, y), min(W, x + w), min(H, y + h))
            if cid == 0:
                cb.add_box(iid, None, *box, ignore=True)
                continue
            cls, small = VISDRONE_CLASSES.get(cid), w < MIN_CROP_SIZE or h < MIN_CROP_SIZE
            if task == "D1" and cls in VISDRONE_D1:
                cb.add_box(iid, VISDRONE_D1[cls], *box, ignore=small)
            elif task == "D2" and cls in VISDRONE_D2:
                cb.add_box(iid, VISDRONE_D2[cls], *box, ignore=small)
            elif task == "D2" and cls in VISDRONE_IGNORE_D2:
                cb.add_box(iid, None, *box, ignore=True)
    return cb, items


def build(split, test_sources):
    """split: dota_dev, dota_train, xview_dev, xview_train, visdrone_dev_D1/_D2, visdrone_train_D1/_D2 -> (coco json, items)."""
    base, part = split.split("_")[:2]
    if base == "dota":
        cb, items = _dota(dota_scenes(test_sources)[0 if part == "dev" else 1], split)
    elif base == "xview":
        rng = random.Random(f"{SEED}-{split}")
        cb, items = _xview(set(rng.sample(list(XV_DEV if part == "dev" else XV_TRAIN), N[split])), split)
    else:
        train, hold = split_visdrone_images(os.path.join(VISDRONE_BASE, "annotations"), 0.2, 1234)
        files = sorted(train)
        random.Random(f"{SEED}-visdrone").shuffle(files)
        n = N["visdrone_dev"]
        files = files[:n] if part == "dev" else files[n:n + N["visdrone_train"]]
        assert not set(files) & set(hold)
        cb, items = _visdrone(sorted(files), split.split("_")[2], split)
    return coco_json(cb), items


def images(items):
    """Yields (image id, RGB image), decoding each DOTA scene once."""
    need = {spec[1] for _, spec in items if spec[0] == "xview"}
    if need:
        of = {spec[1]: iid for iid, spec in items}
        for i, r in iter_xview("train", columns=["image"]):
            if i in need:
                yield of[i], Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
        return
    path, im = None, None
    for iid, (kind, p, box) in items:
        if p != path:
            path, im = p, Image.open(p).convert("RGB")
        yield iid, im.crop(box) if kind == "dota" else im
