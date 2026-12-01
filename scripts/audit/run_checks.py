"""
Self-checks of the experiment code. Each prints one line; the script exits non-zero if any fails.

  python -m scripts.audit.run_checks          # CPU checks (about 5 minutes; needs the detection ground truth and detections)
  python -m scripts.audit.run_checks --gpu    # also OWLv2 and Grounding DINO against the Hugging Face forward pass (set HF_HOME, HF_HUB_OFFLINE=1)

  scorer            synthetic images with known answers (src/detection_eval.py)
  ap50              our fast AP50 equals the stored pycocotools AP50, and doubling every image's weight changes nothing
  helpers           IoU and exact Spearman p on small known cases
  splits            no development or training image is a benchmark image
  owlv2_forward     OWLv2 opened up (src/owl_open.py) equals the Hugging Face model
  gdino_wrapper     the Step 2 Grounding DINO wrapper reproduces the stored B2 detections
"""
import argparse
import json
import sys

import numpy as np

GT, DETS, ROOT = "data/processed/detection/gt", "data/processed/detection/dets", "data/processed/detection"


def scorer():
    from src.detection_eval import self_test
    return self_test()


def ap50():
    from src.ap_bootstrap import ap50 as f, match_table
    R, worst = json.load(open("results/detection/detection_results.json"))["detectors"], 0.0
    for m, s in (("owlv2", "dota_tiles"), ("gdino", "xview_val")):
        T = match_table(json.load(open(f"{GT}/{s}.json")), json.load(open(f"{DETS}/{m}__{s}.json")))
        for c, t in T.items():
            worst = max(worst, abs(f(t) - R[m]["per_set"][s]["class_aware"][c]["AP50"]))
            assert abs(f(t) - f(t, np.full(t["n_img"], 2.0))) < 1e-9
    assert worst < 1e-9, worst
    return f"largest difference from pycocotools {worst:.1e}"


def helpers():
    from experiments.detection.drift_detection_link import iou, spearman_exact
    v = iou(np.array([0, 0, 10, 10]), np.array([[0, 0, 10, 10], [5, 5, 15, 15], [20, 20, 30, 30]]))
    assert np.allclose(v, [1, 25 / 175, 0]), v
    rho, p = spearman_exact([1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6])[:2]
    assert abs(rho - 1) < 1e-9 and abs(p - 2 / 720) < 1e-9, (rho, p)  # 2 of 720 orders are perfect (up or down)
    return "IoU and exact Spearman p correct"


def splits():
    from src import adapt_data as ad
    src = {i["source"] for i in json.load(open(f"{GT}/dota_tiles.json"))["images"]}
    held = {i["source"] for i in json.load(open(f"{GT}/visdrone_ho_D1.json"))["images"]}
    seen, out = {}, []
    for s in ("dota_dev", "dota_train", "xview_dev", "xview_train", "visdrone_dev_D1", "visdrone_train_D1"):
        gt, items = ad.build(s, src)
        ids = {i["source"] for i in gt["images"]}
        assert not ids & src and not ids & held, s
        base = s.split("_")[0]
        assert not ids & seen.get(base, set()), f"{s} overlaps the other {base} split"
        seen[base] = ids
        out.append(f"{s} {len(items)}")
    assert all("validation" not in i for i in seen["xview"])
    return "no overlap with the benchmark or each other: " + ", ".join(out)


def owlv2_forward():
    from PIL import Image
    from src.owl_open import OwlOpen, selfcheck
    owl, worst = OwlOpen(), 0.0
    for s in ("dota_tiles", "xview_val"):
        im = json.load(open(f"{GT}/{s}.json"))["images"][5]
        worst = max(worst, *selfcheck(owl, Image.open(f"{ROOT}/{im['file_name']}").convert("RGB")))
    return f"largest logit or box difference {worst:.1e}"


def gdino_wrapper():
    from PIL import Image
    from experiments.improvement import prompt_search as p
    g, bad, n = p.GD(), 0, 0
    for s, t in (("dota_tiles", "D1"), ("xview_val", "D2")):
        gt, old = json.load(open(f"{GT}/{s}.json")), json.load(open(f"{DETS}/gdino__{s}.json"))
        for im in gt["images"][40:46]:
            d = sorted(g(Image.open(f"{ROOT}/{im['file_name']}").convert("RGB"), p.TASKS[t], "bare", im["id"]), key=lambda x: -x["score"])
            o = sorted((x for x in old if x["image_id"] == im["id"]), key=lambda x: -x["score"])
            n += len(o)
            bad += abs(len(d) - len(o)) + sum(abs(a["score"] - b["score"]) > 2e-3 for a, b in zip(d, o))
    assert bad == 0, f"{bad} of {n} differ"
    return f"{n} stored detections reproduced"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    fails = 0
    for check in [scorer, ap50, helpers, splits] + ([owlv2_forward, gdino_wrapper] if ap.parse_args().gpu else []):
        try:
            print(f"PASS  {check.__name__}: {check()}", flush=True)
        except Exception as e:
            fails += 1
            print(f"FAIL  {check.__name__}: {type(e).__name__}: {e}", flush=True)
    sys.exit(fails > 0)
