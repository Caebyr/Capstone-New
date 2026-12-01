"""
Figures for the improvement steps (30 Nov - 1 Dec 2026). Reads committed result JSONs only.

  python scripts/plots/make_improvement_figures.py      -> results/figures_2026-12/

  fig5_wording_and_adapter.png   mean AP50, plain text -> better wording -> adapter, overhead and UAV      (Steps 2, 3)
  fig6_score_parts.png           which part of OWLv2's score differs overhead (development images)          (Step 3)
  fig7_car_min_size.png          car AP50 with a 16 px and an 8 px minimum box size                         (Step 0)
  fig8_drone_like_scores.png     overhead AP50 when object boxes get drone-like score parts (label-using test) (object vs background)
  fig9_images_with_class.png     mean AP50 on all images and on images that contain the class              (object vs background)
"""
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_november_figures as base
from make_november_figures import AQUA, BLUE, GRID, INK2, ORANGE, SURFACE, load, style

base.OUT = os.path.join(base.ROOT, "results", "figures_2026-12")


def fig5():
    T = load("results/detection/step3_adapter.json")["tasks"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    rows = []
    cols = [("text-nms0.5", '"a photo of a ..."'), ("wording-nms0.5", "better wording\n(Step 2)"), ("adapter-overhead", "adapter trained on\noverhead (Step 3)")]
    for ax, (t, title) in zip(axes, (("D1", "DOTA vs VisDrone (small, large vehicle)"), ("D2", "xView vs VisDrone + UAVid (car, bus, truck, building)"))):
        x, w = np.arange(len(cols)), 0.36
        for off, dom, col, lab in ((-w / 2, "overhead", BLUE, "Overhead"), (w / 2, "uav", ORANGE, "UAV")):
            e = [T[t]["rows"][c]["mean"][dom] for c, _ in cols]
            v = [100 * k["AP50"] for k in e]
            err = [[a - 100 * k["ci"][0] for a, k in zip(v, e)], [100 * k["ci"][1] - a for a, k in zip(v, e)]]
            ax.bar(x + off, v, w, color=col, edgecolor=SURFACE, linewidth=1.5, label=lab)
            ax.errorbar(x + off, v, yerr=np.maximum(err, 0), fmt="none", ecolor=INK2, elinewidth=1, capsize=2)
            for xi, a, k in zip(x + off, v, e):
                ax.text(xi, 100 * k["ci"][1] + 1.2, f"{a:.0f}", ha="center", va="bottom", fontsize=9, color=INK2)
            rows += [[t, dom, c, round(a, 1), round(100 * k["ci"][0], 1), round(100 * k["ci"][1], 1)] for (c, _), a, k in zip(cols, v, e)]
        ax.set_xticks(x, [l for _, l in cols], fontsize=9)
        ax.set_title(title, loc="left", fontsize=10)
        style(ax)
    axes[0].set_ylabel("mean AP50 (%), OWLv2, NMS 0.5")
    axes[0].set_ylim(0, 80)
    fig.suptitle("An overhead-trained adapter raises overhead AP50 but harms UAV images", x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.04)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    base.save(fig, "fig5_wording_and_adapter", rows, ["task", "domain", "head", "AP50", "ci_lo", "ci_hi"])


def fig6():
    R = load("results/detection/step3_score_parts.json")
    keys = ["D1|small-vehicle", "D1|large-vehicle", "D2|car", "D2|bus", "D2|truck"]
    fig, ax = plt.subplots(figsize=(9, 3.8))
    x, w, rows = np.arange(len(keys)), 0.2, []
    grey = "#a3a29c"
    for i, (f, lab, col) in enumerate((("overhead", "overhead", BLUE), ("uav_cos", "overhead + UAV text match", AQUA),
                                       ("uav_shift_scale", "overhead + UAV shift and scale", grey), ("uav", "UAV", ORANGE))):
        v = [R[k + "|swap"][f] for k in keys]
        ax.bar(x + (i - 1.5) * w, v, w, color=col, edgecolor=SURFACE, linewidth=1.2, label=lab)
        for xi, a in zip(x + (i - 1.5) * w, v):
            ax.text(xi, a + 0.004, f"{a:.2f}", ha="center", va="bottom", fontsize=7, color=INK2)
        rows += [[k, f, round(a, 4)] for k, a in zip(keys, v)]
    ax.set_xticks(x, [k.split("|")[1] for k in keys])
    ax.set_ylabel("OWLv2 score at the medians")
    ax.set_ylim(0, 0.34)
    style(ax)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=8.5)
    ax.set_title("Small vehicles, cars, trucks: low overhead scores come from shift and scale", loc="left", fontsize=11, fontweight="bold")
    base.save(fig, "fig6_score_parts", rows, ["class", "variant", "score"])


def fig7():
    R = load("results/detection/min_size_rescore.json")["sets"]
    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    groups = [("owlv2", "16", "OWLv2\n16 px min"), ("owlv2", "8", "OWLv2\n8 px min"), ("gdino", "16", "G-DINO\n16 px min"), ("gdino", "8", "G-DINO\n8 px min")]
    x, w, rows = np.arange(len(groups)), 0.36, []
    for off, s, col, lab in ((-w / 2, "xview_val", BLUE, "Overhead (xView)"), (w / 2, "visdrone_ho_D2", ORANGE, "UAV (VisDrone)")):
        e = [R[s][px][m]["car"] for m, px, _ in groups]
        v = [100 * k["AP50"] for k in e]
        ax.bar(x + off, v, w, color=col, edgecolor=SURFACE, linewidth=1.5, label=lab)
        for xi, a in zip(x + off, v):
            ax.text(xi, a + 1.2, f"{a:.0f}", ha="center", va="bottom", fontsize=9, color=INK2)
        rows += [[lab, m, px, round(a, 1)] for (m, px, _), a in zip(groups, v)]
    ax.set_xticks(x, [g[2] for g in groups])
    ax.set_ylabel("car AP50 (%)")
    ax.set_ylim(0, 100)
    style(ax)
    ax.legend(frameon=False, loc="upper right", ncol=2, fontsize=9)
    ax.set_title("The car gap depends on the minimum box size", loc="left", fontsize=11, fontweight="bold")
    base.save(fig, "fig7_car_min_size", rows, ["set", "detector", "min_px", "AP50"])


def fig8():
    T = load("results/detection/object_vs_background.json")["tasks"]
    keys = [("D1", "small-vehicle"), ("D1", "large-vehicle"), ("D2", "car"), ("D2", "bus"), ("D2", "truck"), ("D2", "building")]
    fig, ax = plt.subplots(figsize=(10, 4))
    x, w, rows = np.arange(len(keys)), 0.2, []
    for i, (dom, r, lab, col) in enumerate((("overhead", "full", "overhead", BLUE), ("overhead", "swap_cos_obj", "overhead, drone-like text match", AQUA),
                                            ("overhead", "swap_ss_obj", "overhead, drone-like shift and scale", "#a3a29c"), ("uav", "full", "drone (UAV)", ORANGE))):
        e = [T[t]["ap50"][dom][r][c] for t, c in keys]
        v = [100 * k["v"] for k in e]
        err = [[max(a - 100 * k["ci"][0], 0) for a, k in zip(v, e)], [max(100 * k["ci"][1] - a, 0) for a, k in zip(v, e)]]
        xs = x + (i - 1.5) * w
        ax.bar(xs, v, w, color=col, edgecolor=SURFACE, linewidth=1.2, label=lab)
        ax.errorbar(xs, v, yerr=err, fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2)
        for xi, a, k in zip(xs, v, e):
            ax.text(xi, 100 * k["ci"][1] + 1.2, f"{a:.0f}", ha="center", va="bottom", fontsize=7.5, color=INK2)
        rows += [[t, c, lab, round(a, 1), round(100 * k["ci"][0], 1), round(100 * k["ci"][1], 1)] for (t, c), a, k in zip(keys, v, e)]
    ax.set_xticks(x, [c for _, c in keys])
    ax.set_ylabel("AP50 (%), OWLv2")
    ax.set_ylim(0, 108)
    style(ax)
    ax.legend(frameon=False, ncol=2, loc="upper left", fontsize=8.5)
    ax.set_title("What if overhead objects were scored like drone objects? (uses labels; not achievable)", loc="left", fontsize=11, fontweight="bold")
    base.save(fig, "fig8_drone_like_scores", rows, ["task", "class", "variant", "AP50", "ci_lo", "ci_hi"])


def fig9():
    R = load("results/detection/images_with_class.json")
    runs = [("OWLv2, photo of a", "OWLv2"), ("OWLv2, better wording", "OWLv2,\nbetter wording"), ("Grounding DINO (B2)", "Grounding\nDINO")]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    rows = []
    for ax, (t, title) in zip(axes, (("D1", "DOTA vs VisDrone"), ("D2", "xView vs VisDrone + UAVid"))):
        x, w = np.arange(len(runs)), 0.2
        for i, (k, lab, col, hatch) in enumerate((("overhead_all", "Overhead, all images", BLUE, None), ("overhead_with", "Overhead, images with the class", BLUE, "///"),
                                                  ("uav_all", "UAV, all images", ORANGE, None), ("uav_with", "UAV, images with the class", ORANGE, "///"))):
            e = [R[f"{t}|{n}|mean"][k] for n, _ in runs]
            v = [100 * a for a, _ in e]
            xs = x + (i - 1.5) * w
            ax.bar(xs, v, w, color=col, alpha=0.55 if hatch else 1, hatch=hatch, edgecolor=SURFACE, linewidth=1.2, label=lab)
            ax.errorbar(xs, v, yerr=[[max(a - 100 * c[0], 0) for a, (_, c) in zip(v, e)], [max(100 * c[1] - a, 0) for a, (_, c) in zip(v, e)]],
                        fmt="none", ecolor=INK2, elinewidth=0.9, capsize=2)
            for xi, a, (_, c) in zip(xs, v, e):
                ax.text(xi, 100 * c[1] + 0.8, f"{a:.0f}", ha="center", va="bottom", fontsize=8, color=INK2)
            rows += [[t, n, lab, round(a, 1), round(100 * c[0], 1), round(100 * c[1], 1)] for (n, _), a, (_, c) in zip(runs, v, e)]
        ax.set_xticks(x, [l for _, l in runs], fontsize=9)
        ax.set_title(title, loc="left", fontsize=10)
        style(ax)
    axes[0].set_ylabel("mean AP50 (%)")
    axes[0].set_ylim(0, 72)
    fig.suptitle("Images without the class account for most of OWLv2's DOTA gap, not the xView gap", x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.02)
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", ncol=4, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    base.save(fig, "fig9_images_with_class", rows, ["task", "detector", "variant", "AP50", "ci_lo", "ci_hi"])


if __name__ == "__main__":
    os.makedirs(base.OUT, exist_ok=True)
    for f in (fig5, fig6, fig7, fig8, fig9):
        f()
        print("done", f.__name__)
