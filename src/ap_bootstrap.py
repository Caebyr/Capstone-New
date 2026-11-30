"""AP50 with image-cluster bootstrap intervals.

COCO matching (pycocotools, IoU 0.5, area 'all', maxDets 500, iscrowd = ignore) is done once per image and class. The AP
(101-point interpolation, as pycocotools) is then recomputed under per-image weights, so a replicate costs one sort-free pass.
With all weights 1 the value equals pycocotools' AP50 (asserted for the stored detections in rescore_min_size.py).

    t = match_table(gt_json, dets)                 # {class: arrays}
    ap50(t["car"])                                 # point value
    ap50(t["car"], w)                              # w = weight per image (index order of t[class]["n_img"])
"""
import contextlib
import io

import numpy as np

from pycocotools.cocoeval import COCOeval

from src.detection_eval import _coco

REC = np.linspace(0, 1, 101)


def _match50(gt_json, dets, ids):
    """pycocotools matching at IoU 0.5 only, area 'all', maxDets 500 (what AP50 needs), without the other thresholds."""
    gt = _coco(gt_json)
    with contextlib.redirect_stdout(io.StringIO()):
        ev = COCOeval(gt, gt.loadRes([dict(d) for d in dets]), "bbox")
        ev.params.iouThrs, ev.params.maxDets, ev.params.catIds = np.array([0.5]), [500], ids
        ev.params.areaRng, ev.params.areaRngLbl = [ev.params.areaRng[0]], ["all"]
        ev.evaluate()
    return ev


def match_table(gt_json, dets):
    names = gt_json["info"]["eval_categories"]
    ids = [c["id"] for c in gt_json["categories"] if c["name"] in names]
    id2name = {c["id"]: c["name"] for c in gt_json["categories"]}
    img_ids = sorted(im["id"] for im in gt_json["images"])
    pos = {i: k for k, i in enumerate(img_ids)}
    dets = [d for d in dets if d["category_id"] in ids]
    out = {}
    for cid in ids:
        npos = np.zeros(len(img_ids))
        for a in gt_json["annotations"]:
            if a["category_id"] == cid and not a["iscrowd"]:
                npos[pos[a["image_id"]]] += 1
        out[id2name[cid]] = {"n_img": len(img_ids), "npos": npos, "score": np.zeros(0), "tp": np.zeros(0, bool), "img": np.zeros(0, int)}
    if not dets:
        return out
    ev = _match50(gt_json, dets, ids)
    nI, nA, t50 = len(ev.params.imgIds), 1, 0
    for k, cid in enumerate(ids):
        sc, tp, im = [], [], []
        for i, iid in enumerate(ev.params.imgIds):
            e = ev.evalImgs[k * nA * nI + 0 * nI + i]
            if e is None:
                continue
            keep = ~np.asarray(e["dtIgnore"])[t50].astype(bool)
            sc.append(np.asarray(e["dtScores"])[keep]); tp.append(np.asarray(e["dtMatches"])[t50][keep] > 0)
            im.append(np.full(int(keep.sum()), pos[iid]))
        if sc:
            sc, tp, im = np.concatenate(sc), np.concatenate(tp), np.concatenate(im)
            o = np.argsort(-sc, kind="mergesort")
            out[id2name[cid]].update(score=sc[o], tp=tp[o], img=im[o])
    return out


def ap50(t, w=None):
    w = np.ones(t["n_img"]) if w is None else w
    npos = float((t["npos"] * w).sum())
    if npos == 0:
        return float("nan")
    if not len(t["score"]):
        return 0.0
    ww = w[t["img"]]
    ctp = np.cumsum(ww * t["tp"]); cfp = np.cumsum(ww * ~t["tp"])
    rec, pr = ctp / npos, ctp / np.maximum(ctp + cfp, np.spacing(1))
    pr = np.maximum.accumulate(pr[::-1])[::-1]
    idx = np.searchsorted(rec, REC, side="left")
    return float(np.where(idx < len(pr), pr[np.minimum(idx, len(pr) - 1)], 0.0).mean())


def boot_ap50(tables, rng, n_boot=1000):
    """tables: {key: match_table} over the SAME images (paired). Returns {key: {class: [n_boot values]}}."""
    n = next(iter(next(iter(tables.values())).values()))["n_img"]
    assert all(t["n_img"] == n for tb in tables.values() for t in tb.values())
    out = {k: {c: np.zeros(n_boot) for c in tb} for k, tb in tables.items()}
    for b in range(n_boot):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for k, tb in tables.items():
            for c, t in tb.items():
                out[k][c][b] = ap50(t, w)
    return out


def ci95(v):
    v = np.asarray(v)
    v = v[np.isfinite(v)]
    return [float(x) for x in np.quantile(v, [0.025, 0.975])] if len(v) else [float("nan")] * 2
