"""
Does a low OWLv2 score on overhead objects explain the low overhead AP50? (follow-up to Step 3's score parts)

  python -m experiments.improvement.object_vs_background features   # GPU: cos / shift / scale / box of all 3,600 patches of every benchmark image (git-ignored cache)
  python -m experiments.improvement.object_vs_background analyse    # AP50 variants, oracles, object-vs-background ranking -> results/detection/object_vs_background.*
  python -m experiments.improvement.object_vs_background withclass  # stored detections on all images vs only images that contain the class -> results/detection/images_with_class.*

AP50 depends on ranking only: lowering every score by the same amount leaves it unchanged. So the question is whether objects still
outrank background. OWLv2, "a photo of a {}", NMS 0.5, at most 300 boxes per image, 16 px minimum: the `text-nms0.5` baseline of Step 3.
logit = (cos + shift) * scale; shift and scale are the same for every class, so they change the ranking of boxes, never the class name.

Rows (95% paired image-bootstrap intervals for AP50):
  full            the detector as it is (with the 0.001 floor, as stored in Step 3; reproduced and asserted)
  lowered         1.5 subtracted from every logit, no floor (sanity check; compare with `nofloor`)
  nofloor         full without the floor (reference for the rows below)
  cos             rank by text match only (shift and scale constant)
  nocos           rank by shift and scale only (text match constant)
  swap_ss_obj     object boxes get UAV-like shift and scale (medians of the class), background unchanged: a best case, uses labels
  swap_ss_both    object and background boxes each get their own UAV-like shift and scale
  swap_cos_obj    object boxes get the UAV median text match with their own word, background unchanged
  with_class      full, only images that contain the class
Oracles (use ground truth; they bound what one kind of error costs, they are not achievable):
  o_rank          the detector's boxes and names, but every correct box ranked above all others
  o_bg            boxes that touch no object (IoU < 0.1 with every evaluated box) removed
  o_name          boxes on an object (IoU >= 0.5) get that object's class
  o_rank_name     o_name, then o_rank
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from PIL import Image
from torchvision.ops import batched_nms, box_iou

from experiments.improvement.adapter_owl import dpath, gt_by_image, iou_mat
from experiments.improvement.prompt_search import DET_ROOT, GT, OUT, TASKS, TEST, UAV_SET, log, unpack
from src.ap_bootstrap import ap50, ci95, match_table
from src.owl_open import CAT_ID, MAX_DET, MIN_SCORE, OwlOpen

CACHE, N_BOOT, SEED = "embeddings/obj_bg", 1000, 20261210
DETS_ROWS = ["full", "lowered", "nofloor", "cos", "nocos", "swap_ss_obj", "swap_ss_both", "swap_cos_obj", "o_rank", "o_bg", "o_name", "o_rank_name"]
TASK_OF = {"dota_tiles": "D1", "visdrone_ho_D1": "D1", "xview_val": "D2", "visdrone_ho_D2": "D2", "uavid_tv": "D2"}
DOM_OF = {"dota_tiles": "overhead", "xview_val": "overhead", "visdrone_ho_D1": "uav", "visdrone_ho_D2": "uav", "uavid_tv": "uav"}
MEAS = ("full", "cos", "nocos")


def load_gt(s):
    return json.load(open(f"{GT}/{s}.json"))


def scored(s):
    """classes scored on this set (UAV building on UAVid, the other UAV classes on VisDrone; as in Step 3)"""
    t = TASK_OF[s]
    return [c for c in TASKS[t] if DOM_OF[s] == "overhead" or t == "D1" or UAV_SET[c] == s]


def cmd_features():
    os.makedirs(CACHE, exist_ok=True)
    owl = OwlOpen()
    for s in TASK_OF:
        if os.path.exists(f"{CACHE}/{s}_done"):
            continue
        ims, cls = load_gt(s)["images"], TASKS[TASK_OF[s]]
        q = owl.text([f"a photo of a {c.replace('-', ' ')}" for c in cls])
        C = np.lib.format.open_memmap(f"{CACHE}/{s}_cos.npy", mode="w+", dtype=np.float32, shape=(len(ims), 3600, len(cls)))
        M = np.lib.format.open_memmap(f"{CACHE}/{s}_meta.npy", mode="w+", dtype=np.float32, shape=(len(ims), 3600, 6))  # shift, scale, box
        t0 = time.time()
        for n, im in enumerate(ims):
            o = owl.image(Image.open(f"{DET_ROOT}/{im['file_name']}").convert("RGB"))
            C[n] = (o["e"] @ q.T).cpu().numpy()
            M[n] = torch.cat([o["shift"][:, None], o["scale"][:, None], o["box"]], -1).cpu().numpy()
            if (n + 1) % 200 == 0:
                log(f"  {s} {n + 1}/{len(ims)} ({(n + 1) / (time.time() - t0):.2f} img/s)")
        C.flush(); M.flush()
        open(f"{CACHE}/{s}_done", "w").close()
        log(f"{s}: done")


def finish(logit, lab, box, size, floor):
    """The rest of to_dets(): clip, drop slivers, class-wise NMS 0.5, best 300. Returns (box, score, label, patch index)."""
    W, H = size
    s = logit
    b = box.clone()
    b[:, 0::2] = b[:, 0::2].clamp(0, W); b[:, 1::2] = b[:, 1::2].clamp(0, H)
    ok = (b[:, 2] - b[:, 0] >= 1) & (b[:, 3] - b[:, 1] >= 1)
    if floor:
        ok &= torch.sigmoid(s) >= MIN_SCORE
    idx = torch.nonzero(ok)[:, 0]
    k = batched_nms(b[idx], s[idx], lab[idx], 0.5)[:MAX_DET]
    k = idx[k]
    return b[k], s[k], lab[k], k


def assign(b, lab, gb, gc):
    """One-to-one: the boxes of the right class with IoU >= 0.5, best IoU first -> bool mask over b"""
    m = torch.zeros(len(b), dtype=torch.bool, device=b.device)
    if not len(b) or not len(gb):
        return m
    iou = box_iou(b, gb) * (lab[:, None] == gc[None])
    iou = iou.clone()
    for _ in range(min(iou.shape)):
        v, f = iou.flatten().max(0)
        if v < 0.5:
            break
        i, j = int(f) // iou.shape[1], int(f) % iou.shape[1]
        m[i] = True
        iou[i] = 0; iou[:, j] = 0
    return m


class Set:
    def __init__(self, s):
        self.name, self.gt, self.cls = s, load_gt(s), TASKS[TASK_OF[s]]
        self.C, self.M = np.load(f"{CACHE}/{s}_cos.npy", mmap_mode="r"), np.load(f"{CACHE}/{s}_meta.npy", mmap_mode="r")
        self.G = gt_by_image(self.gt, self.cls)

    def __iter__(self):
        for n, im in enumerate(self.gt["images"]):
            m = torch.from_numpy(np.array(self.M[n])).cuda()
            yield n, im["id"], (im["width"], im["height"]), torch.from_numpy(np.array(self.C[n])).cuda(), m[:, 0], m[:, 1], m[:, 2:], self.G[im["id"]]


def base(cos, sh, sc):
    c, lab = cos.max(-1)
    return c, lab, (c + sh) * sc


def part1(S):
    """Object and background medians per class, and object-vs-background ranking."""
    obj, bg = {c: [] for c in S.cls}, {c: [] for c in S.cls}
    rng = torch.Generator(device="cuda").manual_seed(SEED)
    rnd, recall = {c: [] for c in S.cls}, {c: [0, 0, 0, 0] for c in S.cls}
    for n, iid, size, cos, sh, sc, box, (gb, gc, ig) in S:
        c, lab, lg = base(cos, sh, sc)
        iou = iou_mat(box, gb)[0] if len(gb) else torch.zeros(len(box), 0, device="cuda")
        isbg = iou.max(-1).values < 0.4 if len(gb) else torch.ones(len(box), dtype=torch.bool, device="cuda")
        if len(ig):
            isbg &= iou_mat(box, ig)[1].max(-1).values < 0.5
        b, s, l, k = finish(lg, lab, box, size, True)
        kb = k[isbg[k]]
        for ci, cl in enumerate(S.cls):
            x = kb[lab[kb] == ci][:60]  # the strongest background boxes of this class after NMS (only the top ones compete)
            bg[cl].append(torch.stack([lg[x], cos[x, ci], sh[x], sc[x]], -1).cpu().numpy())
        bidx = torch.nonzero(isbg)[:, 0]
        r = bidx[torch.randperm(len(bidx), generator=rng, device="cuda")[:100]]
        const = 0.26
        for ci, cl in enumerate(S.cls):
            rnd[cl].append(torch.stack([(cos[r, ci] + sh[r]) * sc[r], cos[r, ci], (const + sh[r]) * sc[r]], -1).cpu().numpy())
        if not len(gb):
            continue
        m, j = iou.max(0)
        for ci, cl in enumerate(S.cls):
            f = gc == ci
            recall[cl][0] += int(f.sum()); recall[cl][1] += int((m[f] >= 0.5).sum())
            p = j[f & (m >= 0.5)]
            if not len(p) or not len(bidx):
                continue
            full_all, cosv, noc = (cos[:, ci] + sh) * sc, cos[:, ci], (const + sh) * sc
            top = [v[bidx].max() for v in (full_all, cosv, noc)]
            obj[cl].append(torch.stack([full_all[p], cosv[p], sh[p], sc[p], noc[p], (full_all[p] > top[0]).float(), (cosv[p] > top[1]).float(),
                                        (noc[p] > top[2]).float(), torch.full((len(p),), float(n), device="cuda")], -1).cpu().numpy())
    out = {}
    for cl in S.cls:
        if not obj[cl]:
            continue
        O, B, R = np.concatenate(obj[cl]), np.concatenate(bg[cl]), np.concatenate(rnd[cl])
        B = B[np.argsort(-B[:, 0])][:len(O)]  # as many background boxes as objects: the ones that compete with them
        auc = {}
        for k, oc in (("full", 0), ("cos", 1), ("nocos", 4)):
            rr = np.sort(R[:, MEAS.index(k)])
            auc[k] = float(np.mean((np.searchsorted(rr, O[:, oc], "left") + np.searchsorted(rr, O[:, oc], "right")) / 2 / len(rr)))
        beat = {k: O[:, 5 + i] for i, k in enumerate(MEAS)}
        img = O[:, 8].astype(int)
        g = np.random.default_rng(SEED)
        cnt = np.bincount(img, minlength=len(S.gt["images"]))
        bs = {}
        W = [np.bincount(g.integers(0, len(cnt), len(cnt)), minlength=len(cnt)) for _ in range(N_BOOT)]
        for k in MEAS:
            h = np.bincount(img, weights=beat[k], minlength=len(cnt))
            bs[k] = ci95([(w * h).sum() / max((w * cnt).sum(), 1) for w in W])
        out[cl] = {"n_gt": recall[cl][0], "n_box": recall[cl][1], "n_bg": len(B),
                   "obj": dict(zip(("logit", "cos", "shift", "scale"), np.median(O[:, :4], 0).tolist())),
                   "bg": dict(zip(("logit", "cos", "shift", "scale"), np.median(B, 0).tolist())),
                   "auc_random_bg": auc, "beats_top_bg": {k: [float(beat[k].mean()), bs[k]] for k in MEAS}}
    return out


def part2(S, P, U):
    """Detections of every row. P: part1 of this set; U: part1 of the UAV side (None on UAV sets)."""
    D = {r: [] for r in DETS_ROWS if U is not None or not r.startswith("swap")}
    K = len(S.cls)
    if U is not None:
        d = lambda g, f, r=False: torch.tensor([(U[c][g][f] / P[c][g][f]) if r else (U[c][g][f] - P[c][g][f]) for c in S.cls], device="cuda")
        dsh, rsc, dcos, bsh, bsc = d("obj", "shift"), d("obj", "scale", True), d("obj", "cos"), d("bg", "shift"), d("bg", "scale", True)

    def add(r, iid, b, s, l):
        if len(b):
            xywh = torch.cat([b[:, :2], b[:, 2:] - b[:, :2]], -1)
            ids = torch.tensor([CAT_ID[c] for c in S.cls], device="cuda")[l].float()
            D[r].append(torch.cat([torch.full((len(b), 1), float(iid), device="cuda"), ids[:, None], s[:, None], xywh], -1).cpu().numpy())

    for n, iid, size, cos, sh, sc, box, (gb, gc, ig) in S:
        c, lab, lg = base(cos, sh, sc)
        iou = iou_mat(box, gb)[0] if len(gb) else None
        onobj = (iou.max(-1).values >= 0.5) if len(gb) else torch.zeros(len(box), dtype=torch.bool, device="cuda")
        own = gc[iou.argmax(-1)] if len(gb) else lab
        bf = finish(lg, lab, box, size, True)
        # sigmoid only rescales; stored scores are rounded to 5 decimals, so ties can differ slightly from the raw logits used here
        add("full", iid, bf[0], torch.sigmoid(bf[1]), bf[2])
        for r, v in (("lowered", lg - 1.5), ("nofloor", lg), ("cos", c), ("nocos", (0.26 + sh) * sc)):
            x = finish(v, lab, box, size, False); add(r, iid, x[0], x[1], x[2])
        if U is not None:
            # swap_ss_obj
            s1, k1 = sh.clone(), sc.clone()
            s1[onobj] += dsh[own[onobj]]; k1[onobj] *= rsc[own[onobj]]
            x = finish((c + s1) * k1, lab, box, size, False); add("swap_ss_obj", iid, x[0], x[1], x[2])
            s2, k2 = s1.clone(), k1.clone()
            nb = ~onobj
            s2[nb] += bsh[lab[nb]]; k2[nb] *= bsc[lab[nb]]
            x = finish((c + s2) * k2, lab, box, size, False); add("swap_ss_both", iid, x[0], x[1], x[2])
            cc = cos.clone()
            o = torch.nonzero(onobj)[:, 0]
            cc[o, own[o]] += dcos[own[o]]
            c3, l3 = cc.max(-1)
            x = finish((c3 + sh) * sc, l3, box, size, False); add("swap_cos_obj", iid, x[0], x[1], x[2])
        # oracles
        m = assign(bf[0], bf[2], gb, gc)
        add("o_rank", iid, bf[0], torch.sigmoid(bf[1]) + m.float(), bf[2])
        keep = (box_iou(bf[0], gb).max(-1).values >= 0.1) if len(gb) and len(bf[0]) else torch.zeros(len(bf[0]), dtype=torch.bool, device="cuda")
        add("o_bg", iid, bf[0][keep], torch.sigmoid(bf[1])[keep], bf[2][keep])
        l4 = torch.where(onobj, own, lab)
        x = finish(lg, l4, box, size, True)
        add("o_name", iid, x[0], torch.sigmoid(x[1]), x[2])
        m = assign(x[0], x[2], gb, gc)
        add("o_rank_name", iid, x[0], torch.sigmoid(x[1]) + m.float(), x[2])
    tabs = {r: match_table(S.gt, unpack(v)) for r, v in D.items()}
    old = match_table(S.gt, unpack([np.load(dpath(S.name, "text-nms0.5"))]))
    for cl in scored(S.name):
        a, b = ap50(tabs["full"][cl]), ap50(old[cl])
        log(f"  {S.name} {cl}: AP50 {100 * a:.2f}, stored {100 * b:.2f}")
        assert abs(a - b) < 0.005, (S.name, cl, a, b)
        assert abs(ap50(tabs["lowered"][cl]) - ap50(tabs["nofloor"][cl])) < 1e-9
    return tabs


def fa_per_object(t, rec=0.5):
    """False boxes per true box once half the objects are found; None when half are never found."""
    npos = t["npos"].sum()
    tp, fp = np.cumsum(t["tp"]), np.cumsum(~t["tp"])
    i = np.searchsorted(tp, rec * npos)
    return float(fp[i] / tp[i]) if i < len(tp) else None


def boot(tabs, classes, rng):
    """{row: {class: values}}; `with_class` re-uses full with weights on images that contain the class."""
    n = len(next(iter(tabs["full"].values()))["npos"])
    out = {r: {c: np.zeros(N_BOOT) for c in classes} for r in list(tabs) + ["with_class"]}
    for b in range(N_BOOT):
        w = np.bincount(rng.integers(0, n, n), minlength=n).astype(float)
        for c in classes:
            for r, t in tabs.items():
                out[r][c][b] = ap50(t[c], w)
            t = tabs["full"][c]
            out["with_class"][c][b] = ap50(t, w * (t["npos"] > 0))
    return out


def cmd_analyse():
    res = {"settings": {"n_boot": N_BOOT, "seed": SEED}, "tasks": {}}
    rng = np.random.default_rng(SEED)
    P = {}
    for s in TASK_OF:
        P[s] = part1(Set(s))
        log(f"{s}: object / background medians")
    for task, cls in TASKS.items():
        so = TEST[(task, "overhead")][0]
        U = {c: P[TEST[(task, 'uav')][0] if task == "D1" else UAV_SET[c]][c] for c in cls}
        val, bs, fa, box = {"overhead": {}, "uav": {}}, {"overhead": {}, "uav": {}}, {"overhead": {}, "uav": {}}, {"overhead": {}, "uav": {}}
        for dom in ("overhead", "uav"):
            for s in TEST[(task, dom)]:
                S = Set(s)
                tabs = part2(S, P[s], U if dom == "overhead" else None)
                use = scored(s)
                B = boot(tabs, use, rng)
                for r in B:
                    for c in use:
                        t = tabs["full" if r == "with_class" else r][c]
                        val[dom].setdefault(r, {})[c] = ap50(t, (t["npos"] > 0).astype(float)) if r == "with_class" else ap50(t)
                        bs[dom].setdefault(r, {})[c] = B[r][c]
                for c in use:
                    fa[dom][c] = fa_per_object(tabs["full"][c])
                    box[dom][c] = {"images": len(S.gt["images"]), "images_with_class": int((tabs["full"][c]["npos"] > 0).sum()), "objects": int(tabs["full"][c]["npos"].sum())}
                log(f"{s}: rows done")
            for r in val[dom]:
                val[dom][r]["mean"] = float(np.mean([val[dom][r][c] for c in cls]))
                bs[dom][r]["mean"] = np.mean([bs[dom][r][c] for c in cls], 0)
        R = {"ap50": {}, "gap": {}, "false_per_true_at_half_recall": fa, "counts": box, "ranking": {"overhead": {c: P[so][c] for c in cls}, "uav": U}}
        for dom in ("overhead", "uav"):
            R["ap50"][dom] = {r: {c: {"v": v, "ci": ci95(bs[dom][r][c]), "change": v - val[dom]["full"][c], "change_ci": ci95(bs[dom][r][c] - bs[dom]["full"][c]),
                                      "change_nf": v - val[dom]["nofloor"][c], "change_nf_ci": ci95(bs[dom][r][c] - bs[dom]["nofloor"][c])} for c, v in x.items()}
                              for r, x in val[dom].items()}
        for r in val["overhead"]:
            # swaps exist on the overhead side only: compared with the unchanged UAV score
            ur = r if r in val["uav"] else "nofloor"
            R["gap"][r] = {c: {"v": val["uav"][ur][c] - val["overhead"][r][c], "ci": ci95(bs["uav"][ur][c] - bs["overhead"][r][c])} for c in cls + ["mean"]}
        res["tasks"][task] = R
    with open(f"{OUT}/object_vs_background.json", "w") as f:
        json.dump(res, f, indent=1)
    write_md(res)


def write_md(res):
    g = lambda e, sg="": f"{100 * e['v']:{sg}.1f} [{100 * e['ci'][0]:{sg}.1f}, {100 * e['ci'][1]:{sg}.1f}]"
    h = lambda v, i: f"{100 * v:+.1f} [{100 * i[0]:+.1f}, {100 * i[1]:+.1f}]"
    LAB = {"full": "as it is", "nofloor": "as it is, no score floor", "cos": "rank by text match only", "nocos": "rank by shift and scale only",
           "swap_ss_obj": "objects get drone-like shift and scale (best case)", "swap_ss_both": "objects and background get drone-like shift and scale",
           "swap_cos_obj": "objects get drone-like text match", "with_class": "only images containing the class", "o_rank": "oracle: correct boxes ranked first",
           "o_bg": "oracle: background boxes removed", "o_name": "oracle: names corrected", "o_rank_name": "oracle: names corrected, then ranked first"}
    L = ["# Does a low OWLv2 score explain the low overhead AP50? (benchmark images)", "",
         'OWLv2, "a photo of a ...", NMS 0.5, 16 px minimum, AP50 in % [95% paired image-bootstrap interval]. Rows are defined at the top of '
         "`object_vs_background.py`. Lowering every score equally was checked to leave AP50 unchanged (0.0 in every class). Swaps and oracles use labels; "
         "they bound an effect and are not achievable results.", ""]
    for task, R in res["tasks"].items():
        cls = TASKS[task]
        L += [f"## {task}: AP50", "", "| Row | class | overhead | change | drone | change | gap (drone - overhead) |", "|---|---|---|---|---|---|---|"]
        for r, lab in LAB.items():
            for c in cls + ["mean"]:
                o, u = R["ap50"]["overhead"][r][c], R["ap50"]["uav"].get(r, {}).get(c)
                key = ("change", "change_ci") if r in ("full", "nofloor", "with_class") or r.startswith("o_") else ("change_nf", "change_nf_ci")
                f = lambda e: "-" if e is None or r == "full" else h(e[key[0]], e[key[1]])
                L.append(f"| {lab} | {c} | {g(o)} | {f(o)} | {g(u) if u else '-'} | {f(u)} | {g(R['gap'][r][c], '+')} |")
        L += ["", f"## {task}: objects against background", "",
              "'Box' = share of objects with some patch box at IoU >= 0.5. Medians of those object boxes, and of the strongest background boxes of the class (as many "
              "as there are such objects). 'Beats' = share of those objects that score above every background box of their own image, by full score, by text match only, "
              "by shift and scale only [95% interval]. AUC against random background patches. 'False per true' = false boxes per true box when half the objects are found.", "",
              "| class | domain | images (with class) | objects | box | logit obj / bg | cos obj / bg | shift obj / bg | scale obj / bg | beats: full | beats: cos | beats: shift+scale | AUC full / cos / shift+scale | false per true |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for c in cls:
            for dom in ("overhead", "uav"):
                e, n = R["ranking"][dom][c], R["counts"][dom][c]
                pr = lambda k, f: f"{e['obj'][k]:{f}} / {e['bg'][k]:{f}}"
                bt = lambda k: f"{100 * e['beats_top_bg'][k][0]:.0f}% [{100 * e['beats_top_bg'][k][1][0]:.0f}, {100 * e['beats_top_bg'][k][1][1]:.0f}]"
                a, fp = e["auc_random_bg"], R["false_per_true_at_half_recall"][dom][c]
                L.append(f"| {c} | {dom} | {n['images']:,} ({n['images_with_class']:,}) | {n['objects']:,} | {100 * e['n_box'] / e['n_gt']:.0f}% | {pr('logit', '.2f')} | {pr('cos', '.3f')} | "
                         f"{pr('shift', '.3f')} | {pr('scale', '.1f')} | {bt('full')} | {bt('cos')} | {bt('nocos')} | {a['full']:.3f} / {a['cos']:.3f} / {a['nocos']:.3f} | "
                         + ("half never found" if fp is None else f"{fp:.2f}") + " |")
        L.append("")
    with open(f"{OUT}/object_vs_background.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    log("report written")


def cmd_withclass():
    """Every stored detector run, on all images and only on images that contain the class (empty images give false alarms but no objects)."""
    rng, res = np.random.default_rng(SEED + 1), {}
    L = ["# All images, or only images that contain the class", "",
         "AP50 in % [95% paired image-bootstrap interval]; same detections, only the image set differs. Images without the class add false boxes but no objects, and the "
         "overhead sets have many of them. The last two columns are the gap (drone - overhead), or for adapter rows the change against better wording. 16 px minimum.", "",
         "| Detector | Task | class | overhead, all | overhead, with class | drone, all | drone, with class | gap, all | gap, with class |", "|---|---|---|---|---|---|---|---|---|"]
    J = lambda s: json.load(open(f"data/processed/detection/dets/{s}.json"))
    N = lambda s, n: unpack([np.load(dpath(s, n))])
    runs = {"OWLv2, photo of a": lambda s: [N(s, "text-nms0.5")], "OWLv2, better wording": lambda s: [N(s, "wording-nms0.5")],
            "OWLv2, adapter (overhead)": lambda s: [N(s, f"adapter-overhead-seed{k}") for k in (0, 1, 2)], "Grounding DINO (B2)": lambda s: [J(f"gdino__{s}")]}
    g = lambda v, i, sg="": f"{100 * v:{sg}.1f} [{100 * i[0]:{sg}.1f}, {100 * i[1]:{sg}.1f}]"
    keep = {}
    for task, cls in TASKS.items():
        for name, f in runs.items():
            V = {}
            for dom in ("overhead", "uav"):
                for s in TEST[(task, dom)]:
                    gt, use = load_gt(s), scored(s)
                    T = [match_table(gt, d) for d in f(s)]
                    n = T[0][use[0]]["n_img"]
                    # the same resamples for every detector on a set, so differences between detectors are paired
                    r = np.random.default_rng([SEED, len(s), sum(map(ord, s))])
                    W = [np.bincount(r.integers(0, n, n), minlength=n).astype(float) for _ in range(N_BOOT)]
                    for c in use:
                        has = (T[0][c]["npos"] > 0).astype(float)
                        m = lambda w: float(np.mean([ap50(t[c], w) for t in T]))
                        for k, h in (("all", np.ones(n)), ("with", has)):
                            V[(dom, k, c)] = (m(h), np.array([m(w * h) for w in W]))
                for k in ("all", "with"):
                    V[(dom, k, "mean")] = (float(np.mean([V[(dom, k, c)][0] for c in cls])), np.mean([V[(dom, k, c)][1] for c in cls], 0))
            keep[(task, name)] = V
            for c in cls + ["mean"]:
                q = lambda dom, k: (V[(dom, k, c)][0], ci95(V[(dom, k, c)][1]))
                gap = {k: (V[("uav", k, c)][0] - V[("overhead", k, c)][0], ci95(V[("uav", k, c)][1] - V[("overhead", k, c)][1])) for k in ("all", "with")}
                res[f"{task}|{name}|{c}"] = {"overhead_all": q("overhead", "all"), "overhead_with": q("overhead", "with"), "uav_all": q("uav", "all"), "uav_with": q("uav", "with"),
                                             "gap_all": gap["all"], "gap_with": gap["with"]}
                L.append(f"| {name} | {task} | {c} | {g(*q('overhead', 'all'))} | {g(*q('overhead', 'with'))} | {g(*q('uav', 'all'))} | {g(*q('uav', 'with'))} | {g(*gap['all'], '+')} | {g(*gap['with'], '+')} |")
            log(f"{task} {name}")
    L += ["", "Adapter minus better wording, overhead:", "", "| Task | class | all images | images with the class |", "|---|---|---|---|"]
    for task, cls in TASKS.items():
        a, w = keep[(task, "OWLv2, adapter (overhead)")], keep[(task, "OWLv2, better wording")]
        for c in cls + ["mean"]:
            e = {k: (a[("overhead", k, c)][0] - w[("overhead", k, c)][0], ci95(a[("overhead", k, c)][1] - w[("overhead", k, c)][1])) for k in ("all", "with")}
            res[f"{task}|adapter_minus_wording|{c}"] = e
            L.append(f"| {task} | {c} | {g(*e['all'], '+')} | {g(*e['with'], '+')} |")
    with open(f"{OUT}/images_with_class.json", "w") as f:
        json.dump(res, f, indent=1)
    with open(f"{OUT}/images_with_class.md", "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "analyse", "withclass"])
    globals()["cmd_" + ap.parse_args().cmd]()
