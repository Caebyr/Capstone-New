"""
Step 0 (30 Nov 2026): does the 16 px minimum box size drive the detection result?

  python -m experiments.detection.rescore_min_size      # CPU; no detector is re-run

The benchmark ignores every box whose width or height is under 16 px. That leaves 3.9% of xView validation cars. Here the ground
truth is rebuilt with 16 px (must equal the stored benchmark, asserted) and with 8 px, and the stored OWLv2 / Grounding DINO
detections are re-scored. AP50 with 95% image-bootstrap intervals (src/ap_bootstrap.py; point values asserted equal to
pycocotools). Detections were kept at score >= 0.05, at most 300 per image, in the original run (unchanged here).
Writes results/detection/min_size_rescore.json and .md; 8 px ground truth to data/processed/detection/gt_min8 (git-ignored).
"""
import json
import os
import time

import numpy as np

import src.detection_data as dd
from src.ap_bootstrap import ap50, boot_ap50, ci95, match_table
from src.detection_eval import coco_metrics, naming

GT, GT8, DETS, OUT = "data/processed/detection/gt", "data/processed/detection/gt_min8", "data/processed/detection/dets", "results/detection"
N_BOOT, SEED = 1000, 20261203
PAIRS = {"small-vehicle": ("dota_tiles", "visdrone_ho_D1"), "large-vehicle": ("dota_tiles", "visdrone_ho_D1"),
         "car": ("xview_val", "visdrone_ho_D2"), "bus": ("xview_val", "visdrone_ho_D2"),
         "truck": ("xview_val", "visdrone_ho_D2"), "building": ("xview_val", "uavid_tv")}
SETS = ["dota_tiles", "visdrone_ho_D1", "visdrone_ho_D2", "xview_val", "uavid_tv"]
DETECTORS = {"owlv2": "OWLv2 B/16", "gdino": "Grounding DINO tiny"}


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def build(min_size, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    old, dd.MIN_CROP_SIZE = dd.MIN_CROP_SIZE, min_size
    try:
        built = list(dd.build_visdrone_heldout()) + [dd.build_dota_tiles(), dd.build_xview_val(), dd.build_uavid()]
        for cb in built:
            cb.save(f"{out_dir}/{cb.name}.json")
    finally:
        dd.MIN_CROP_SIZE = old


def main():
    chk = "data/processed/detection/gt_min16_check"
    build(16, chk)
    for s in SETS:
        a, b = json.load(open(f"{GT}/{s}.json")), json.load(open(f"{chk}/{s}.json"))
        assert a["annotations"] == b["annotations"] and a["images"] == b["images"], f"16 px rebuild differs for {s}"
        os.remove(f"{chk}/{s}.json")
    os.rmdir(chk)
    log("16 px rebuild equals the stored benchmark")
    build(8, GT8)
    rng = np.random.default_rng(SEED)
    res = {"settings": {"n_boot": N_BOOT, "seed": SEED}, "sets": {}}
    for s in SETS:
        res["sets"][s] = {}
        for px, d in ((16, GT), (8, GT8)):
            gt = json.load(open(f"{d}/{s}.json"))
            tables, r = {}, {"n_gt": {}}
            for c in gt["info"]["eval_categories"]:
                cid = dd.CAT_ID[c]
                r["n_gt"][c] = sum(1 for a in gt["annotations"] if a["category_id"] == cid and not a["iscrowd"])
            for m in DETECTORS:
                dets = json.load(open(f"{DETS}/{m}__{s}.json"))
                tables[m] = match_table(gt, dets)
                cm = coco_metrics(gt, dets)
                for c, t in tables[m].items():
                    assert abs(ap50(t) - cm[c]["AP50"]) < 1e-6, (s, m, c, ap50(t), cm[c]["AP50"])
                nm = naming(gt, dets, min_score=0.1)
                r[m] = {c: {"AP50": cm[c]["AP50"], "found": nm["found_rate"][c], "named": nm["naming_accuracy_of_found"][c]} for c in tables[m]}
            bs = boot_ap50(tables, rng, N_BOOT)
            for m in DETECTORS:
                for c in r[m]:
                    r[m][c]["AP50_ci"] = ci95(bs[m][c])
            res["sets"][s][str(px)] = r
            log(f"{s} min {px}px: " + "; ".join(f"{m} " + ", ".join(f"{c} {100 * v['AP50']:.1f}" for c, v in r[m].items()) for m in DETECTORS))
    with open(f"{OUT}/min_size_rescore.json", "w") as f:
        json.dump(res, f, indent=1)
    L = ["# Detection scores with a 16 px and an 8 px minimum box size", "",
         "The same stored detections, scored twice. AP50 (%) [95% image-bootstrap interval]. Boxes under the minimum are ignore regions.", "",
         "UAVid boxes come from masks of at least 800 px area, so the minimum size changes little there.", ""]
    for m, name in DETECTORS.items():
        L += [f"## {name}", "", "| Category | min px | overhead boxes | overhead AP50 | overhead found | UAV boxes | UAV AP50 | UAV found |", "|---|---|---|---|---|---|---|---|"]
        for c, (so, su) in PAIRS.items():
            for px in ("16", "8"):
                o, u = res["sets"][so][px], res["sets"][su][px]
                g = lambda e: f"{100 * e['AP50']:.1f} [{100 * e['AP50_ci'][0]:.1f}, {100 * e['AP50_ci'][1]:.1f}]"
                L.append(f"| {c} | {px} | {o['n_gt'][c]:,} | {g(o[m][c])} | {100 * o[m][c]['found']:.1f}% | {u['n_gt'][c]:,} | {g(u[m][c])} | {100 * u[m][c]['found']:.1f}% |")
        L.append("")
    with open(f"{OUT}/min_size_rescore.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    log("done")


if __name__ == "__main__":
    main()
