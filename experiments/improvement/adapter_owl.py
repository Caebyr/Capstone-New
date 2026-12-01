"""
Step 3: can better text matching recover overhead detections? OWLv2 stays frozen; only a small head is trained.

  python -m experiments.improvement.adapter_owl features     # GPU: sampled training patches, full development patches (cached, git-ignored)
  python -m experiments.improvement.adapter_owl diag         # CPU: which part of OWLv2's score differs, text match or the per-patch shift / scale?
  python -m experiments.improvement.adapter_owl train        # GPU (tiny): pick settings on development images, then 3 seeds
  python -m experiments.improvement.adapter_owl test         # GPU: benchmark sets, baselines and trained heads in one pass
  python -m experiments.improvement.adapter_owl report       # CPU
  python -m experiments.improvement.adapter_owl min8         # CPU: overhead sets again with an 8 px minimum box size

Heads, started from OWLv2's text queries ("a photo of a {}"); logit = (e . q + shift) * scale in OWLv2:
  vec      K class vectors q, one bias and one temperature per class
  adapter  vec + a 64-unit residual bottleneck on the patch embedding e and a learned correction of the per-patch shift
Training patches (frozen boxes): positive = the patch whose box best overlaps a GT box (IoU >= 0.4) and any patch with IoU >= 0.7;
negative = IoU < 0.4 with every GT box and not inside an ignore region (150 random + 150 highest-scoring per image); the rest unused.
Loss: focal (alpha 0.25, gamma 2), normalised by the positives of each class. Labels are used, so this is not zero-shot.
Trained on: overhead (DOTA scenes outside the benchmark for D1; xView train chips for D2) and, as a control, VisDrone training images
(vehicles only). Settings (head learning rate, epochs, NMS on/off) are picked on development images of the same domain.
Seeds change initialisation, patch order and nothing else.
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from experiments.improvement.prompt_search import GT, DETS, DET_ROOT, OUT, OWL_DEFAULT, TASKS, TEST, UAV_SET, WORDS, log, owl_queries, owl_score, pack, test_sources, unpack
from src import adapt_data as ad
from src.ap_bootstrap import ap50, boot_ap50, ci95, match_table
from src.owl_open import CAT_ID, OwlOpen, to_dets

CACHE = "embeddings/adapter"
TRAIN = {("D1", "overhead"): "dota_train", ("D2", "overhead"): "xview_train", ("D1", "uav"): "visdrone_train_D1", ("D2", "uav"): "visdrone_train_D2"}
DEV = {("D1", "overhead"): "dota_dev", ("D2", "overhead"): "xview_dev", ("D1", "uav"): "visdrone_dev_D1", ("D2", "uav"): "visdrone_dev_D2"}
HEADS, LRS, EPOCHS, SEEDS, NMS = ("vec", "adapter"), (1e-3, 3e-4), (4, 10, 20), (0, 1, 2), (None, 0.5)
BATCH, N_BOOT, SEED = 8192, 1000, 20261206


def iou_mat(a, b):
    lt, rb = torch.maximum(a[:, None, :2], b[None, :, :2]), torch.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])
    return inter / (area(a)[:, None] + area(b)[None] - inter + 1e-9), inter / (area(a)[:, None] + 1e-9)


def gt_by_image(gt, cls):
    """{image id: (boxes xyxy, class index, ignore boxes)}"""
    k = {CAT_ID[c]: i for i, c in enumerate(cls)}
    out = {im["id"]: ([], [], []) for im in gt["images"]}
    for a in gt["annotations"]:
        x, y, w, h = a["bbox"]
        b = [x, y, x + w, y + h]
        if a["iscrowd"]:
            out[a["image_id"]][2].append(b)
        elif a["category_id"] in k:
            out[a["image_id"]][0].append(b); out[a["image_id"]][1].append(k[a["category_id"]])
    t = lambda v: torch.tensor(v, dtype=torch.float32, device="cuda").reshape(-1, 4)
    return {i: (t(b), torch.tensor(c, device="cuda", dtype=torch.long), t(g)) for i, (b, c, g) in out.items()}


def text_q(owl, task):
    return owl.text([f"a photo of a {WORDS.get(c, c)}" for c in TASKS[task]])


def cmd_features():
    os.makedirs(CACHE, exist_ok=True)
    owl, src = OwlOpen(), test_sources()
    for (task, dom), split in TRAIN.items():
        p = f"{CACHE}/{split}.npz"
        if os.path.exists(p):
            continue
        gt, items = ad.build(split, src)
        G, q = gt_by_image(gt, TASKS[task]), text_q(owl, task)
        rng = torch.Generator(device="cuda").manual_seed(SEED)
        rec = {k: [] for k in ("e", "shift", "scale", "y", "img")}
        t0 = time.time()
        for n, (iid, img) in enumerate(ad.images(items)):
            o = owl.image(img)
            b, c, g = G[iid]
            P = len(o["box"])
            y = torch.full((P,), -2, device="cuda")  # -2 unused, -1 negative, >= 0 class
            score = ((o["e"] @ q.T + o["shift"][:, None]) * o["scale"][:, None]).max(-1).values
            neg = torch.ones(P, dtype=torch.bool, device="cuda")
            if len(b):
                iou, _ = iou_mat(o["box"], b)
                m, j = iou.max(-1)
                neg &= m < 0.4
                y[m >= 0.7] = c[j[m >= 0.7]]
                bi = iou.argmax(0)
                good = iou[bi, torch.arange(len(b), device="cuda")] >= 0.4
                y[bi[good]] = c[good]
            if len(g):
                neg &= iou_mat(o["box"], g)[1].max(-1).values < 0.5
            cand = torch.nonzero(neg & (y == -2))[:, 0]
            if len(cand):
                y[cand[torch.randperm(len(cand), generator=rng, device="cuda")[:150]]] = -1
                y[cand[score[cand].topk(min(150, len(cand))).indices]] = -1
            s = y > -2
            rec["e"].append(o["e"][s].half().cpu().numpy()); rec["shift"].append(o["shift"][s].cpu().numpy()); rec["scale"].append(o["scale"][s].cpu().numpy())
            rec["y"].append(y[s].cpu().numpy().astype(np.int8)); rec["img"].append(np.full(int(s.sum()), n, np.int32))
            if (n + 1) % 200 == 0:
                log(f"  {split} {n + 1}/{len(items)} ({(n + 1) / (time.time() - t0):.2f} img/s)")
        np.savez(p, **{k: np.concatenate(v) for k, v in rec.items()}, q=q.cpu().numpy())
        log(f"{split}: {len(np.concatenate(rec['y']))} patches, positives per class {np.bincount(np.concatenate(rec['y'])[np.concatenate(rec['y']) >= 0]).tolist()}")
    for (task, dom), split in DEV.items():
        p = f"{CACHE}/{split}_e.npy"
        base = split.replace("_D1", "").replace("_D2", "")
        if os.path.exists(f"{CACHE}/{base}_meta.npz"):
            continue
        gt, items = ad.build(split, src)
        E = np.lib.format.open_memmap(f"{CACHE}/{base}_e.npy", mode="w+", dtype=np.float16, shape=(len(items), 3600, 512))
        meta = {k: [] for k in ("shift", "scale", "box", "size", "iid")}
        for n, (iid, img) in enumerate(ad.images(items)):
            o = owl.image(img)
            E[n] = o["e"].half().cpu().numpy()
            for k in ("shift", "scale", "box"):
                meta[k].append(o[k].cpu().numpy())
            meta["size"].append(img.size); meta["iid"].append(iid)
        E.flush()
        np.savez(f"{CACHE}/{base}_meta.npz", **{k: np.stack(v) for k, v in meta.items()})
        log(f"{base}: {len(items)} development images cached")


class Dev:
    def __init__(self, task, dom):
        split = DEV[(task, dom)]
        base = split.replace("_D1", "").replace("_D2", "")
        self.gt, _ = ad.build(split, test_sources())
        self.E, self.m = np.load(f"{CACHE}/{base}_e.npy", mmap_mode="r"), np.load(f"{CACHE}/{base}_meta.npz")
        self.m = {k: self.m[k] for k in self.m.files}
        self.cls = TASKS[task]

    def __iter__(self):
        for n in range(len(self.E)):
            yield int(self.m["iid"][n]), tuple(int(v) for v in self.m["size"][n]), {
                "e": torch.from_numpy(np.array(self.E[n])).cuda().float(), **{k: torch.from_numpy(self.m[k][n]).cuda() for k in ("shift", "scale", "box")}}

    def score(self, heads):
        """{name: head} -> {(name, nms): (mean AP50, per class)}; a class with no development box is left out of the mean."""
        dets = {(n, k): [] for n in heads for k in NMS}
        with torch.no_grad():
            for iid, size, o in self:
                for n, h in heads.items():
                    s = torch.sigmoid(h(o))
                    for k in NMS:
                        dets[(n, k)] += to_dets(s, o["box"], self.cls, iid, size, k)
        out = {}
        for key, d in dets.items():
            v = {c: ap50(t) for c, t in match_table(self.gt, d).items()}
            out[key] = (float(np.nanmean(list(v.values()))), v)
        return out


class Head(torch.nn.Module):
    def __init__(self, kind, q, seed=0):
        super().__init__()
        torch.manual_seed(seed)
        self.kind, K = kind, len(q)
        self.q = torch.nn.Parameter(q.clone().float())
        self.b, self.a = torch.nn.Parameter(torch.zeros(K)), torch.nn.Parameter(torch.zeros(K))
        if kind == "adapter":
            self.down, self.up, self.ds = torch.nn.Linear(512, 64), torch.nn.Linear(64, 512), torch.nn.Linear(64, 1)
            for l in (self.up, self.ds):
                torch.nn.init.zeros_(l.weight); torch.nn.init.zeros_(l.bias)

    def forward(self, o):
        e, sh = o["e"], o["shift"]
        if self.kind == "adapter":
            z = F.gelu(self.down(e))
            e, sh = F.normalize(e + self.up(z), dim=-1), sh + self.ds(z)[:, 0]
        if self.kind == "text":
            return (e @ self.q.T + sh[:, None]) * o["scale"][:, None]
        return (e @ F.normalize(self.q, dim=-1).T + sh[:, None]) * o["scale"][:, None] * self.a.exp() + self.b


def focal(lg, y, K, cols):
    t = F.one_hot(y.clamp(min=0), K).float() * (y >= 0)[:, None]
    p = torch.sigmoid(lg)
    ce = F.binary_cross_entropy_with_logits(lg, t, reduction="none")
    pt, al = p * t + (1 - p) * (1 - t), 0.25 * t + 0.75 * (1 - t)
    l = al * (1 - pt) ** 2 * ce
    return (l.sum(0) / t.sum(0).clamp(min=1))[cols].mean()


def fit(kind, task, split, lr, seed, epochs, on_epoch=None):
    z = np.load(f"{CACHE}/{split}.npz")
    D = {k: torch.from_numpy(z[k]) for k in ("e", "shift", "scale")}
    y = torch.from_numpy(z["y"].astype(np.int64))
    K = len(TASKS[task])
    cols = [k for k in range(K) if (y == k).any()]  # a class without training boxes is not trained (building on VisDrone)
    h = Head(kind, torch.from_numpy(z["q"]), seed).cuda()
    opt = torch.optim.AdamW(h.parameters(), lr=lr, weight_decay=1e-4)
    n, g = len(y), torch.Generator().manual_seed(seed)
    steps = epochs * ((n + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    for ep in range(1, epochs + 1):
        perm, tot = torch.randperm(n, generator=g), 0.0
        for i in range(0, n, BATCH):
            j = perm[i:i + BATCH]
            o = {"e": D["e"][j].cuda().float(), "shift": D["shift"][j].cuda(), "scale": D["scale"][j].cuda()}
            loss = focal(h(o), y[j].cuda(), K, cols)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss) * len(j)
        if on_epoch:
            on_epoch(ep, h, tot / n)
    return h.eval()


def cmd_train():
    res = {}
    for (task, dom), split in TRAIN.items():
        dev = Dev(task, dom)
        q = torch.from_numpy(np.load(f"{CACHE}/{split}.npz")["q"])
        base = dev.score({"text": Head("text", q).cuda()})
        r = {"train": split, "baseline": {str(k[1]): {"mean": v[0], "AP50": v[1]} for k, v in base.items()}, "grid": [], "picked": {}}
        log(f"{task} {dom}: text baseline dev mean AP50 " + ", ".join(f"nms {k}: {100 * v['mean']:.1f}" for k, v in r["baseline"].items()))
        for kind in HEADS:
            for lr in LRS:
                for E in EPOCHS:
                    h = fit(kind, task, split, lr, SEEDS[0], E)
                    for (n, k), (m, v) in dev.score({"h": h}).items():
                        r["grid"].append({"head": kind, "lr": lr, "epochs": E, "nms": k, "mean": m, "AP50": v})
            best = max((g for g in r["grid"] if g["head"] == kind), key=lambda g: g["mean"])
            r["picked"][kind] = {k: best[k] for k in ("lr", "epochs", "nms", "mean")}
            log(f"{task} {dom} {kind}: picked {r['picked'][kind]}")
            for s in SEEDS:
                h = fit(kind, task, split, best["lr"], s, best["epochs"])
                torch.save(h.state_dict(), f"{CACHE}/head_{task}_{dom}_{kind}_seed{s}.pt")
        b = max(r["baseline"], key=lambda k: r["baseline"][k]["mean"])
        r["baseline_nms"] = b
        res[f"{task}_{dom}"] = r
        with open(f"{OUT}/step3_adapter_dev.json", "w") as f:
            json.dump(res, f, indent=1)


def dpath(s, name):
    return f"{DETS}/step3__{s}__{name}.npy"  # rows: image id, category id, score, x, y, w, h


def cmd_test():
    """Heads trained on either domain are scored on both. Baselines: default text and Step 2's overhead-picked wording, with and without NMS."""
    owl = OwlOpen()
    dev = json.load(open(f"{OUT}/step3_adapter_dev.json"))
    s2 = json.load(open(f"{OUT}/step2_owlv2_dev.json"))
    for (task, dom), sets in TEST.items():
        cls = TASKS[task]
        Q = owl_queries(owl, task)
        pick = s2[f"{task}_overhead"]["picked"]
        q0 = text_q(owl, task)
        fns = {"text": lambda o: owl_score(o, *Q[OWL_DEFAULT], len(cls)), "wording": lambda o: owl_score(o, *Q[pick], len(cls))}
        nms = {"text": NMS, "wording": NMS}
        for td in ("overhead", "uav"):
            for kind in HEADS:
                k = dev[f"{task}_{td}"]["picked"][kind]["nms"]
                for sd in SEEDS:
                    h = Head(kind, q0, sd).cuda()
                    h.load_state_dict(torch.load(f"{CACHE}/head_{task}_{td}_{kind}_seed{sd}.pt"))
                    n = f"{kind}-{td}-seed{sd}"
                    fns[n], nms[n] = (lambda o, h=h: torch.sigmoid(h(o))), (k,)
        for s in sets:
            gt = json.load(open(f"{GT}/{s}.json"))
            dets, t0 = {f"{n}-nms{k}" if n in ("text", "wording") else n: [] for n in fns for k in nms[n]}, time.time()
            for i, im in enumerate(gt["images"]):
                img = Image.open(f"{DET_ROOT}/{im['file_name']}").convert("RGB")
                o = owl.image(img)
                with torch.no_grad():
                    for n, f in fns.items():
                        sc = f(o)
                        for k in nms[n]:
                            dets[f"{n}-nms{k}" if n in ("text", "wording") else n].append(pack(to_dets(sc, o["box"], cls, im["id"], img.size, k)))
                if (i + 1) % 400 == 0:
                    log(f"  {s} {i + 1}/{len(gt['images'])} ({(i + 1) / (time.time() - t0):.2f} img/s)")
            for n, d in dets.items():
                np.save(dpath(s, n), np.concatenate(d))
            log(f"{s}: {len(dets)} variants")


def cmd_report():
    rng, dev = np.random.default_rng(SEED), json.load(open(f"{OUT}/step3_adapter_dev.json"))
    res = {"settings": {"n_boot": N_BOOT, "seed": SEED, "seeds": SEEDS}, "tasks": {}}
    L = ["# Step 3: learned class vectors and a small adapter on frozen OWLv2", "",
         "Trained with labels on images outside the benchmark; not zero-shot. Settings picked on development images. AP50 in % [95% paired image-bootstrap "
         "interval]; trained rows are the mean of 3 seeds (seed range in the JSON). 'change' is against the text baseline that development images preferred "
         "(with or without NMS). UAV building is scored on UAVid, other classes on VisDrone; the drone-trained control has no building training.", "",
         "## Development images", "", "| Task | trained on | text, no NMS / NMS 0.5 | vec (lr, epochs, NMS) | adapter (lr, epochs, NMS) |", "|---|---|---|---|---|"]
    for key, r in dev.items():
        b, p = r["baseline"], r["picked"]
        f = lambda k: f"{100 * p[k]['mean']:.1f} ({p[k]['lr']}, {p[k]['epochs']}, {p[k]['nms']})"
        L.append(f"| {key[:2]} | {key[3:]} ({r['train']}) | {100 * b['None']['mean']:.1f} / {100 * b['0.5']['mean']:.1f} | {f('vec')} | {f('adapter')} |")
    for task, cls in TASKS.items():
        val, bs = {}, {}
        for dom in ("overhead", "uav"):
            # the baseline's NMS choice comes from the overhead development images for both domains, so the comparison is like for like
            base = f"text-nms{dev[f'{task}_overhead']['baseline_nms']}"
            names = ["text-nmsNone", "text-nms0.5", "wording-nmsNone", "wording-nms0.5"] + [f"{k}-{td}-seed{s}" for td in ("overhead", "uav") for k in HEADS for s in SEEDS]
            val[dom], bs[dom] = {n: {} for n in names}, {n: {} for n in names}
            for s in TEST[(task, dom)]:
                gt = json.load(open(f"{GT}/{s}.json"))
                tabs = {n: match_table(gt, unpack([np.load(dpath(s, n))])) for n in names}
                b = boot_ap50(tabs, rng, N_BOOT)
                for n in names:
                    for c in tabs[n]:
                        if c in cls and (dom == "overhead" or task == "D1" or UAV_SET[c] == s):
                            val[dom][n][c], bs[dom][n][c] = ap50(tabs[n][c]), b[n][c]
            for n in names:
                val[dom][n]["mean"], bs[dom][n]["mean"] = float(np.mean([val[dom][n][c] for c in cls])), np.mean([bs[dom][n][c] for c in cls], 0)
            for td in ("overhead", "uav"):
                for k in HEADS:
                    S = [f"{k}-{td}-seed{s}" for s in SEEDS]
                    val[dom][f"{k}-{td}"] = {c: float(np.mean([val[dom][n][c] for n in S])) for c in cls + ["mean"]}
                    bs[dom][f"{k}-{td}"] = {c: np.mean([bs[dom][n][c] for n in S], 0) for c in cls + ["mean"]}
        word = f"wording-nms{dev[f'{task}_overhead']['baseline_nms']}"  # the free improvement a trained head has to beat
        R = {"baseline": base, "wording": word, "rows": {}}
        rows = [("text-nmsNone", "text, no NMS"), ("text-nms0.5", "text, NMS 0.5"), ("wording-nmsNone", "Step 2 wording, no NMS"), ("wording-nms0.5", "Step 2 wording, NMS 0.5")] + \
               [(f"{k}-{td}", f"{k}, trained on {td}") for td in ("overhead", "uav") for k in HEADS]
        L += ["", f"## {task} on the benchmark (baseline: `{base}`; Step 2 wording: `{word}`)", "", "| Head | class | overhead AP50 | change | vs wording | UAV AP50 | change | vs wording | change in gap (UAV - overhead) |", "|---|---|---|---|---|---|---|---|---|"]
        for n, lab in rows:
            R["rows"][n] = {}
            for c in cls + ["mean"]:
                e = {}
                for dom in ("overhead", "uav"):
                    e[dom] = {"AP50": val[dom][n][c], "ci": ci95(bs[dom][n][c]), "change": val[dom][n][c] - val[dom][base][c], "change_ci": ci95(bs[dom][n][c] - bs[dom][base][c])}
                    e[dom]["vs_wording"] = val[dom][n][c] - val[dom][word][c]
                    e[dom]["vs_wording_ci"] = ci95(bs[dom][n][c] - bs[dom][word][c])
                    if not n.startswith(("text", "wording")):
                        e[dom]["seeds"] = [val[dom][f"{n}-seed{s}"][c] for s in SEEDS]
                e["gap_change"] = e["uav"]["change"] - e["overhead"]["change"]
                e["gap_change_ci"] = ci95((bs["uav"][n][c] - bs["uav"][base][c]) - (bs["overhead"][n][c] - bs["overhead"][base][c]))
                R["rows"][n][c] = e
                g = lambda v, i, sg="": f"{100 * v:{sg}.1f} [{100 * i[0]:{sg}.1f}, {100 * i[1]:{sg}.1f}]"
                ch = lambda x: "-" if n == base else g(x["change"], x["change_ci"], "+")
                vw = lambda x: "-" if n == word else g(x["vs_wording"], x["vs_wording_ci"], "+")
                L.append(f"| {lab} | {c} | {g(e['overhead']['AP50'], e['overhead']['ci'])} | {ch(e['overhead'])} | {vw(e['overhead'])} | {g(e['uav']['AP50'], e['uav']['ci'])} | {ch(e['uav'])} | {vw(e['uav'])} | "
                         + ("-" if n == base else g(e["gap_change"], e["gap_change_ci"], "+")) + " |")
        res["tasks"][task] = R
    with open(f"{OUT}/step3_adapter.json", "w") as f:
        json.dump(res, f, indent=1)
    with open(f"{OUT}/step3_adapter.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    log("report written")


def cmd_min8():
    """The stored test detections re-scored with an 8 px minimum box size (ground truth from rescore_min_size.py). Overhead sets only."""
    rng, res = np.random.default_rng(SEED + 1), {}
    L = ["# Step 3 at an 8 px minimum box size (overhead sets)", "", "The heads were trained with a 16 px minimum. AP50 in % [95% paired image-bootstrap interval]; adapter = mean of 3 seeds.", "",
         "| Task | class | boxes | text, NMS 0.5 | Step 2 wording, NMS 0.5 | adapter, trained on overhead | adapter minus wording |", "|---|---|---|---|---|---|---|"]
    for task, cls in TASKS.items():
        s = TEST[(task, "overhead")][0]
        gt = json.load(open(f"data/processed/detection/gt_min8/{s}.json"))
        names = ["text-nms0.5", "wording-nms0.5"] + [f"adapter-overhead-seed{k}" for k in SEEDS]
        tabs = {n: match_table(gt, unpack([np.load(dpath(s, n))])) for n in names}
        bs = boot_ap50(tabs, rng, N_BOOT)
        v = {n: {c: ap50(tabs[n][c]) for c in cls} for n in names}
        for d in (v, bs):
            d["adapter"] = {c: np.mean([d[f"adapter-overhead-seed{k}"][c] for k in SEEDS], 0) for c in cls}
            for n in ("text-nms0.5", "wording-nms0.5", "adapter"):
                d[n]["mean"] = np.mean([d[n][c] for c in cls], 0)
        g = lambda x, i, sg="": f"{100 * x:{sg}.1f} [{100 * i[0]:{sg}.1f}, {100 * i[1]:{sg}.1f}]"
        for c in cls + ["mean"]:
            n_gt = int(sum(tabs["text-nms0.5"][k]["npos"].sum() for k in (cls if c == "mean" else [c])))
            e = {n: {"AP50": float(v[n][c]), "ci": ci95(bs[n][c])} for n in ("text-nms0.5", "wording-nms0.5", "adapter")}
            e["diff"], e["diff_ci"], e["n_gt"] = e["adapter"]["AP50"] - e["wording-nms0.5"]["AP50"], ci95(bs["adapter"][c] - bs["wording-nms0.5"][c]), n_gt
            res[f"{task}|{c}"] = e
            L.append(f"| {task} | {c} | {n_gt:,} | " + " | ".join(g(e[n]["AP50"], e[n]["ci"]) for n in ("text-nms0.5", "wording-nms0.5", "adapter")) + f" | {g(e['diff'], e['diff_ci'], '+')} |")
    with open(f"{OUT}/step3_min8.json", "w") as f:
        json.dump(res, f, indent=1)
    with open(f"{OUT}/step3_min8.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


def cmd_diag():
    """Best patch of every development GT box: text cosine, margin, shift, scale, score; and the share of images' top negatives above it."""
    res, L = {}, ["# What makes OWLv2's score low on overhead objects? (development images)", "",
                  "For each GT box, the patch whose predicted box overlaps it most (IoU >= 0.5 only). score = sigmoid((cos + shift) * scale). Medians. "
                  "'score with UAV shift/scale' and 'with UAV cos' swap that part's median for the UAV median of the same class (D1: VisDrone; D2: VisDrone), "
                  "to show which part accounts for the drop. Descriptive; development images, no intervals.", "",
                  "| Task | class | domain | boxes (IoU >= 0.5) | cos with own text | margin | shift | scale | score | share with score >= 0.1 |", "|---|---|---|---|---|---|---|---|---|---|"]
    for task in TASKS:
        med = {}
        for dom in ("overhead", "uav"):
            d = Dev(task, dom)
            q = torch.from_numpy(np.load(f"{CACHE}/{TRAIN[(task, dom)]}.npz")["q"]).cuda()
            G, acc = gt_by_image(d.gt, d.cls), {c: [] for c in d.cls}
            for iid, size, o in d:
                b, c, _ = G[iid]
                if not len(b):
                    continue
                iou = iou_mat(o["box"], b)[0]
                m, j = iou.max(0)
                cos = o["e"][j] @ q.T
                own = cos[torch.arange(len(b)), c]
                oth = cos.clone(); oth[torch.arange(len(b)), c] = -9
                sc = torch.sigmoid((own + o["shift"][j]) * o["scale"][j])
                M = torch.stack([m, own, own - oth.max(-1).values, o["shift"][j], o["scale"][j], sc], -1).cpu().numpy()
                for k, cl in enumerate(d.cls):
                    acc[cl].append(M[c.cpu().numpy() == k])
            for cl in d.cls:
                M = np.concatenate(acc[cl]) if acc[cl] else np.zeros((0, 6))
                n_all, M = len(M), M[M[:, 0] >= 0.5] if len(M) else M
                if not len(M):
                    continue
                v = np.median(M[:, 1:], 0)
                med[(cl, dom)] = v
                res[f"{task}|{cl}|{dom}"] = {"n_gt": n_all, "n_iou50": len(M), "cos": v[0], "margin": v[1], "shift": v[2], "scale": v[3], "score": v[4], "share_0.1": float((M[:, 5] >= 0.1).mean())}
                L.append(f"| {task} | {cl} | {dom} | {len(M)} of {n_all} | {v[0]:.3f} | {v[1]:+.3f} | {v[2]:.3f} | {v[3]:.1f} | {v[4]:.3f} | {100 * (M[:, 5] >= 0.1).mean():.0f}% |")
        sg = lambda x: 1 / (1 + np.exp(-x))
        for cl in TASKS[task]:
            if (cl, "overhead") in med and (cl, "uav") in med:
                o, u = med[(cl, "overhead")], med[(cl, "uav")]
                f = lambda c, sh, sc: float(sg((c + sh) * sc))
                res[f"{task}|{cl}|swap"] = {"overhead": f(o[0], o[2], o[3]), "uav_cos": f(u[0], o[2], o[3]), "uav_shift_scale": f(o[0], u[2], u[3]), "uav": f(u[0], u[2], u[3])}
    L += ["", "Swapping medians (score at the medians):", "", "| Task | class | overhead | overhead + UAV cos | overhead + UAV shift and scale | UAV |", "|---|---|---|---|---|---|"]
    for k, v in res.items():
        if k.endswith("swap"):
            t, c, _ = k.split("|")
            L.append(f"| {t} | {c} | {v['overhead']:.3f} | {v['uav_cos']:.3f} | {v['uav_shift_scale']:.3f} | {v['uav']:.3f} |")
    with open(f"{OUT}/step3_score_parts.json", "w") as f:
        json.dump(res, f, indent=1, default=float)
    with open(f"{OUT}/step3_score_parts.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "diag", "train", "test", "report", "min8"])
    globals()["cmd_" + ap.parse_args().cmd]()
