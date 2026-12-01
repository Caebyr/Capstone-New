"""
Step 2: does better wording help the detectors on overhead images? No training.

  python -m experiments.improvement.prompt_search owl_dev       # GPU: score every wording on development images, pick one per task and domain
  python -m experiments.improvement.prompt_search owl_test      # GPU: benchmark sets, default and picked wordings
  python -m experiments.improvement.prompt_search gdino_dev     # GPU
  python -m experiments.improvement.prompt_search gdino_test    # GPU (default wording re-uses the B2 detections)
  python -m experiments.improvement.prompt_search report        # CPU: AP50 with paired image-bootstrap intervals

Wordings are chosen on development images only (src/adapt_data.py; never benchmark images), by mean AP50 over the task's classes.
One choice per detector, task (D1, D2) and domain (overhead, UAV). On the benchmark, each choice is scored on BOTH domains, so a gain
that also appears on drone images is visible. The benchmark's default scores were known before this step.
OWLv2: templates x {class word, class word + synonyms (max)}, an average of the eight templates, and the CLIP authors' seven-template
average; detections kept at score >= 0.001 (a lower floor than B2's 0.05, so AP50 of the default is also given at 0.05).
Grounding DINO: phrases; a class score is the max over the tokens of the class words; floor 0.05 as in B2.
Every box keeps its best class only, at most 300 per image, no NMS (as in B2).
"""
import argparse
import json
import os
import re
import time

import numpy as np
import torch
from PIL import Image

from src import adapt_data as ad
from src.ap_bootstrap import ap50, boot_ap50, ci95, match_table
from src.owl_open import CAT_ID, OwlOpen, logits, to_dets

DET_ROOT, GT, DETS, OUT = "data/processed/detection", "data/processed/detection/gt", "data/processed/detection/dets", "results/detection"
TASKS = {"D1": ["small-vehicle", "large-vehicle"], "D2": ["car", "bus", "truck", "building"]}
DEV = {("D1", "overhead"): "dota_dev", ("D1", "uav"): "visdrone_dev_D1", ("D2", "overhead"): "xview_dev", ("D2", "uav"): "visdrone_dev_D2"}
TEST = {("D1", "overhead"): ["dota_tiles"], ("D1", "uav"): ["visdrone_ho_D1"], ("D2", "overhead"): ["xview_val"], ("D2", "uav"): ["visdrone_ho_D2", "uavid_tv"]}
# class -> set that is scored for it in the UAV domain (as in eval_detection.py)
UAV_SET = {"car": "visdrone_ho_D2", "bus": "visdrone_ho_D2", "truck": "visdrone_ho_D2", "building": "uavid_tv"}
WORDS = {"small-vehicle": "small vehicle", "large-vehicle": "large vehicle"}
SYN = {"small-vehicle": ["small vehicle", "car"], "large-vehicle": ["large vehicle", "truck", "bus"], "car": ["car", "sedan", "automobile"],
       "bus": ["bus", "coach"], "truck": ["truck", "lorry"], "building": ["building", "house", "roof"]}
TEMPLATES = {"photo": "a photo of a {}", "bare": "{}", "satellite": "a satellite photo of a {}", "aerial": "an aerial photo of a {}",
             "overhead": "an overhead view of a {}", "drone": "a drone photo of a {}", "above": "a {} seen from above", "small_sat": "a small {} in a satellite image"}
CLIP7 = ["itap of a {}.", "a bad photo of the {}.", "a origami {}.", "a photo of the large {}.", "a {} in a video game.", "art of the {}.", "a photo of the small {}."]
OWL_DEFAULT, GD_DEFAULT = "photo|plain", "bare"
GD_PHRASES = {"bare": "{}", "above": "{} seen from above", "aerial": "aerial view of {}", "satellite": "satellite image of {}", "tiny": "tiny {}", "syn": None}
N_BOOT, SEED = 1000, 20261205


def log(m):
    print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)


def test_sources():
    return {i["source"] for i in json.load(open(f"{GT}/dota_tiles.json"))["images"]}


def pack(dets):
    return np.array([[d["image_id"], d["category_id"], d["score"], *d["bbox"]] for d in dets], np.float32).reshape(-1, 7)


def unpack(parts):
    return [{"image_id": int(a[0]), "category_id": int(a[1]), "score": float(a[2]), "bbox": [float(v) for v in a[3:]]} for a in np.concatenate(parts).tolist()]


def mean_ap(gt, dets):
    t = match_table(gt, dets)
    v = {c: ap50(x) for c, x in t.items()}
    return float(np.nanmean(list(v.values()))), v


# ---------------------------------------------------------------- OWLv2
def owl_queries(owl, task):
    """{config: (Q [M, 512], class index of each row)}"""
    cls, out = TASKS[task], {}
    for voc in ("plain", "syn"):
        words, idx = [], []
        for k, c in enumerate(cls):
            for w in ([WORDS.get(c, c)] if voc == "plain" else SYN[c]):
                words.append(w); idx.append(k)
        E = {n: owl.text([t.format(w) for w in words]) for n, t in TEMPLATES.items()}
        avg = lambda L: torch.nn.functional.normalize(torch.stack(L).mean(0), dim=-1)
        E["avg8"] = avg(list(E.values()))
        E["clip7"] = avg([owl.text([t.format(w) for w in words]) for t in CLIP7])
        for n, e in E.items():
            out[f"{n}|{voc}"] = (e, torch.tensor(idx, device=owl.device))
    return out


def owl_score(o, q, idx, k):
    s = torch.sigmoid(logits(o, q))
    return torch.stack([s[:, idx == j].max(-1).values for j in range(k)], -1)


def owl_dev():
    owl, src, f = OwlOpen(), test_sources(), f"{OUT}/step2_owlv2_dev.json"
    res = json.load(open(f)) if os.path.exists(f) else {}
    for (task, dom), split in DEV.items():
        if f"{task}_{dom}" in res:
            continue
        gt, items = ad.build(split, src)
        Q = owl_queries(owl, task)
        dets = {n: [] for n in Q}
        t0 = time.time()
        for k, (iid, img) in enumerate(ad.images(items)):
            o = owl.image(img)
            for n, (q, idx) in Q.items():
                dets[n].append(pack(to_dets(owl_score(o, q, idx, len(TASKS[task])), o["box"], TASKS[task], iid, img.size)))
            if (k + 1) % 200 == 0:
                log(f"  {split} {k + 1}/{len(items)} ({(k + 1) / (time.time() - t0):.2f} img/s)")
        r = {}
        for n in Q:
            D = unpack(dets.pop(n))
            m, v = mean_ap(gt, D)
            m05, _ = mean_ap(gt, [d for d in D if d["score"] >= 0.05])
            r[n] = {"mean_AP50": m, "AP50": v, "mean_AP50_floor_0.05": m05}
        best = max(r, key=lambda n: r[n]["mean_AP50"])
        res[f"{task}_{dom}"] = {"split": split, "n_images": len(items), "n_gt": sum(1 for a in gt["annotations"] if not a["iscrowd"]),
                                "configs": r, "picked": best, "default": OWL_DEFAULT}
        log(f"{task} {dom}: default {100 * r[OWL_DEFAULT]['mean_AP50']:.1f} -> picked {best} {100 * r[best]['mean_AP50']:.1f}")
        with open(f, "w") as fh:
            json.dump(res, fh, indent=1)


def picks(det):
    """{task: ordered list of wordings to run on the benchmark}"""
    r = json.load(open(f"{OUT}/step2_{det}_dev.json"))
    d = OWL_DEFAULT if det == "owlv2" else GD_DEFAULT
    return {t: list(dict.fromkeys([d, r[f"{t}_overhead"]["picked"], r[f"{t}_uav"]["picked"]])) for t in TASKS}


def path(det, s, cfg):
    return f"{DETS}/step2_{det}__{s}__{cfg.replace('|', '-')}.json"


def owl_test():
    owl, pk = OwlOpen(), picks("owlv2")
    for (task, dom), sets in TEST.items():
        Q = {n: v for n, v in owl_queries(owl, task).items() if n in pk[task]}
        for s in sets:
            if all(os.path.exists(path("owlv2", s, n)) for n in Q):
                continue
            gt = json.load(open(f"{GT}/{s}.json"))
            dets, t0 = {n: [] for n in Q}, time.time()
            for k, im in enumerate(gt["images"]):
                img = Image.open(f"{DET_ROOT}/{im['file_name']}").convert("RGB")
                o = owl.image(img)
                for n, (q, idx) in Q.items():
                    dets[n] += to_dets(owl_score(o, q, idx, len(TASKS[task])), o["box"], TASKS[task], im["id"], img.size)
                if (k + 1) % 400 == 0:
                    log(f"  {s} {k + 1}/{len(gt['images'])} ({(k + 1) / (time.time() - t0):.2f} img/s)")
            for n in Q:
                json.dump(dets[n], open(path("owlv2", s, n), "w"))
            log(f"{s}: {list(Q)}")


# ---------------------------------------------------------------- Grounding DINO
class GD:
    def __init__(self):
        from experiments.detection.run_detectors import GDino
        self.g = GDino("cuda")

    def prompt(self, classes, cfg):
        ph, idx, head = [], [], []
        for k, c in enumerate(classes):
            for w in (SYN[c] if cfg == "syn" else [WORDS.get(c, c)]):
                if cfg == "syn" and w in head:  # a word may serve one class only
                    continue
                ph.append(w if cfg == "syn" else GD_PHRASES[cfg].format(w)); idx.append(k); head.append(w)
        return " . ".join(ph) + " .", idx, head, ph

    def spans(self, ids, ph, head):
        """token positions of each head word, searched phrase by phrase"""
        tok, out, start = self.g.proc.tokenizer, [], 0
        for p, h in zip(ph, head):
            pt, ht = (tok(x, add_special_tokens=False)["input_ids"] for x in (p, h))
            i = next(i for i in range(start, len(ids)) if ids[i:i + len(pt)] == pt)
            j = next(j for j in range(i, i + len(pt)) if ids[j:j + len(ht)] == ht)
            out.append(list(range(j, j + len(ht))))
            start = i + len(pt)
        return out

    @torch.no_grad()
    def __call__(self, img, classes, cfg, image_id, floor=0.05):
        text, idx, head, ph = self.prompt(classes, cfg)
        inp = self.g.proc(images=img, text=text, return_tensors="pt").to("cuda")
        out = self.g.model(**inp)
        prob = out.logits[0].sigmoid()
        sp = self.spans(inp["input_ids"][0].tolist(), ph, head)
        s = torch.stack([prob[:, x].max(-1).values for x in sp], -1)
        idx = torch.tensor(idx, device=s.device)
        s = torch.stack([s[:, idx == k].max(-1).values for k in range(len(classes))], -1)
        W, H = img.size
        cx, cy, w, h = out.pred_boxes[0].unbind(-1)
        box = torch.stack([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], -1)
        return [d for d in to_dets(s, box, classes, image_id, img.size) if d["score"] >= floor]


def gdino_dev():
    g, src, res = GD(), test_sources(), {}
    STEP = {"dota_dev": 2, "xview_dev": 3, "visdrone_dev_D1": 2, "visdrone_dev_D2": 2}  # every k-th development image
    for (task, dom), split in DEV.items():
        gt, items = ad.build(split, src)
        items = items[::STEP[split]]
        keep = {i for i, _ in items}
        gt = dict(gt, images=[i for i in gt["images"] if i["id"] in keep], annotations=[a for a in gt["annotations"] if a["image_id"] in keep])
        dets, t0 = {n: [] for n in GD_PHRASES}, time.time()
        for k, (iid, img) in enumerate(ad.images(items)):
            for n in GD_PHRASES:
                dets[n] += g(img, TASKS[task], n, iid)
            if (k + 1) % 50 == 0:
                log(f"  {split} {k + 1}/{len(items)} ({(time.time() - t0) / (k + 1):.1f} s/img), VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
        r = {}
        for n in GD_PHRASES:
            m, v = mean_ap(gt, dets[n])
            r[n] = {"mean_AP50": m, "AP50": v}
        best = max(r, key=lambda n: r[n]["mean_AP50"])
        res[f"{task}_{dom}"] = {"split": split, "n_images": len(items), "n_gt": sum(1 for a in gt["annotations"] if not a["iscrowd"]),
                                "configs": r, "picked": best, "default": GD_DEFAULT}
        log(f"{task} {dom}: default {100 * r[GD_DEFAULT]['mean_AP50']:.1f} -> picked {best} {100 * r[best]['mean_AP50']:.1f}")
        with open(f"{OUT}/step2_gdino_dev.json", "w") as f:
            json.dump(res, f, indent=1)


def gdino_test():
    g, pk = GD(), picks("gdino")
    for (task, dom), sets in TEST.items():
        for s in sets:
            gt = json.load(open(f"{GT}/{s}.json"))
            for n in pk[task]:
                if n == GD_DEFAULT or os.path.exists(path("gdino", s, n)):
                    continue
                dets, t0 = [], time.time()
                for k, im in enumerate(gt["images"]):
                    img = Image.open(f"{DET_ROOT}/{im['file_name']}").convert("RGB")
                    dets += g(img, TASKS[task], n, im["id"])
                    if (k + 1) % 400 == 0:
                        log(f"  {s} {n} {k + 1}/{len(gt['images'])} ({(k + 1) / (time.time() - t0):.2f} img/s)")
                json.dump(dets, open(path("gdino", s, n), "w"))
                log(f"{s}: {n}")


# ---------------------------------------------------------------- report
def report():
    rng, res = np.random.default_rng(SEED), {"settings": {"n_boot": N_BOOT, "seed": SEED}, "detectors": {}}
    L = ["# Step 2: wording in the detectors (no training)", "",
         "Wordings were picked on development images only, by mean AP50; then scored on the benchmark in both domains. AP50 in % with 95% paired "
         "image-bootstrap intervals; change = picked minus default on the same images. UAV building is scored on UAVid, other classes on VisDrone.", ""]
    for det, name, default in (("owlv2", "OWLv2 B/16", OWL_DEFAULT), ("gdino", "Grounding DINO tiny", GD_DEFAULT)):
        if not os.path.exists(f"{OUT}/step2_{det}_dev.json"):
            continue
        dev, pk, R = json.load(open(f"{OUT}/step2_{det}_dev.json")), picks(det), {}
        L += [f"## {name}", "", "Development scores (mean AP50 over classes):", "", "| Task | domain | default | best | all wordings, best first |", "|---|---|---|---|---|"]
        for key, d in dev.items():
            o = sorted(d["configs"], key=lambda n: -d["configs"][n]["mean_AP50"])
            L.append(f"| {key[:2]} | {key[3:]} ({d['split']}, {d['n_images']} images) | {100 * d['configs'][default]['mean_AP50']:.1f} | {d['picked']} {100 * d['configs'][d['picked']]['mean_AP50']:.1f} | "
                     + ", ".join(f"{n} {100 * d['configs'][n]['mean_AP50']:.1f}" for n in o[:6]) + " |")
        for task, cls in TASKS.items():
            vals, bs = {}, {}  # [dom][cfg][class]
            for dom in ("overhead", "uav"):
                vals[dom], bs[dom] = {n: {} for n in pk[task]}, {n: {} for n in pk[task]}
                for s in TEST[(task, dom)]:
                    gt, tabs = json.load(open(f"{GT}/{s}.json")), {}
                    for n in pk[task]:
                        p = f"{DETS}/gdino__{s}.json" if (det == "gdino" and n == default) else path(det, s, n)
                        tabs[n] = match_table(gt, json.load(open(p)))
                    b = boot_ap50(tabs, rng, N_BOOT)
                    for n in pk[task]:
                        for c in tabs[n]:
                            if c in cls and (dom == "overhead" or task == "D1" or UAV_SET[c] == s):
                                vals[dom][n][c], bs[dom][n][c] = ap50(tabs[n][c]), b[n][c]
                for n in pk[task]:
                    vals[dom][n]["mean"] = float(np.mean([vals[dom][n][c] for c in cls])); bs[dom][n]["mean"] = np.mean([bs[dom][n][c] for c in cls], 0)
            R[task] = {"picked_overhead": dev[f"{task}_overhead"]["picked"], "picked_uav": dev[f"{task}_uav"]["picked"], "scores": {}}
            L += ["", f"### {task} on the benchmark", "", "Picked for overhead: `" + R[task]["picked_overhead"] + "`; picked for UAV: `" + R[task]["picked_uav"] + "`.", "",
                  "| Wording | class | overhead AP50 | change | UAV AP50 | change | change in gap (UAV - overhead) |", "|---|---|---|---|---|---|---|"]
            for n in pk[task]:
                R[task]["scores"][n] = {}
                for c in cls + ["mean"]:
                    e = {}
                    for dom in ("overhead", "uav"):
                        e[dom] = {"AP50": vals[dom][n][c], "ci": ci95(bs[dom][n][c]), "change": vals[dom][n][c] - vals[dom][default][c],
                                  "change_ci": ci95(bs[dom][n][c] - bs[dom][default][c])}
                    e["gap_change"] = e["uav"]["change"] - e["overhead"]["change"]
                    e["gap_change_ci"] = ci95((bs["uav"][n][c] - bs["uav"][default][c]) - (bs["overhead"][n][c] - bs["overhead"][default][c]))
                    R[task]["scores"][n][c] = e
                    g = lambda v, i, sg="": f"{100 * v:{sg}.1f} [{100 * i[0]:{sg}.1f}, {100 * i[1]:{sg}.1f}]"
                    ch = lambda x: "-" if n == default else g(x["change"], x["change_ci"], "+")
                    L.append(f"| {n} | {c} | {g(e['overhead']['AP50'], e['overhead']['ci'])} | {ch(e['overhead'])} | {g(e['uav']['AP50'], e['uav']['ci'])} | {ch(e['uav'])} | "
                             + ("-" if n == default else g(e["gap_change"], e["gap_change_ci"], "+")) + " |")
        if det == "owlv2":
            L += ["", "Score floor: OWLv2 here keeps detections down to 0.001. Default wording at B2's floor of 0.05, mean AP50 on development images: "
                  + "; ".join(f"{k} {100 * d['configs'][default]['mean_AP50_floor_0.05']:.1f} (0.001: {100 * d['configs'][default]['mean_AP50']:.1f})" for k, d in dev.items()) + "."]
        L.append("")
        res["detectors"][det] = R
    with open(f"{OUT}/step2_prompts.json", "w") as f:
        json.dump(res, f, indent=1)
    with open(f"{OUT}/step2_prompts.md", "w", encoding="utf-8") as f:
        f.write(re.sub(r"\b([a-z0-9_]+)\|(plain|syn)\b", r"\1 / \2", "\n".join(L)) + "\n")  # "|" would break the tables
    log("report written")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["owl_dev", "owl_test", "gdino_dev", "gdino_test", "report"])
    globals()[ap.parse_args().cmd]()
