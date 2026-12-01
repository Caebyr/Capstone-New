"""
The tables and excerpts of Section D in docs/paper/PROJECT_FACTS_FOR_PAPER.md (October 2026), copied by script from the result files.
The rest of that document is hand-written. Saved here on 2 December 2026; the computation is the October one.

  python -m experiments.paper.paper_fact_tables OUT.md
"""
import json
import sys

import numpy as np

from src.crop_sets import TASKS, read_manifest

out_path = sys.argv[1]
F = json.load(open("results/paper_facts/facts.json"))
DS = json.load(open("results/drift_stats/drift_stats.json"))
CB = json.load(open("results/classification/classification_bootstrap.json"))
MR = json.load(open("results/crop_manifests/manifest_report.json"))
NAMES = {"clip": "CLIP ViT-B/32", "remoteclip": "RemoteCLIP ViT-L/14", "finetuned": "Fine-tuned CLIP"}


def ci(v, nd=4, s=False):
    return f"[{v[0]:+.{nd}f}, {v[1]:+.{nd}f}]" if s else f"[{v[0]:.{nd}f}, {v[1]:.{nd}f}]"


L = ["## D. Result tables and excerpts", "",
     "Values are copied by script from the named files. Original result files that store four decimals are shown with four; "
     "values from the October analyses are shown to four or more decimals, and the full-precision numbers are in the JSON keys named under each table.", ""]

# D1 crop sizes
L += ["### D1. Size and shape of the evaluated crops", "",
      "Source: `results/crop_manifests/*.csv` (width and height columns), evaluated categories only. \"Long/short\" is the longer side divided by "
      "the shorter side; with a centre crop, anything beyond the central square of an elongated crop is not seen by the encoder.", "",
      "| Crop list | Evaluated crops | Min width | Min height | Crops with a side < 16 | Median shorter side | Median long/short | Share with long/short > 1.5 | Share > 2 |",
      "|---|---|---|---|---|---|---|---|---|"]
used = {}
for t, spec in TASKS.items():
    for d in ("overhead", "uav"):
        for name, cats in spec[d]:
            used.setdefault(name, set()).update(cats)
for name, cats in used.items():
    rows = [r for r in read_manifest(name) if r["label"] in cats]
    w = np.array([int(r["width"]) for r in rows], float)
    h = np.array([int(r["height"]) for r in rows], float)
    ar = np.maximum(w, h) / np.minimum(w, h)
    s = F["evaluated_crop_sizes"][name]
    L.append(f"| {name} | {s['evaluated_crops']} | {s['min_width']} | {s['min_height']} | {s['crops_with_a_side_below_16']} | "
             f"{s['median_min_side']:.0f} | {np.median(ar):.2f} | {100 * (ar > 1.5).mean():.1f}% | {100 * (ar > 2).mean():.1f}% |")
L += ["", "Images and sequences behind each category's 300 crops:", "",
      "| Crop list | Category | Crops | Source images | UAV sequences | Max crops from one image |", "|---|---|---|---|---|---|"]
for name in used:
    for c, v in F["evaluated_crop_sizes"][name]["per_label"].items():
        L.append(f"| {name} | {c} | {v['n']} | {v['images']} | {v['sequences'] if v['sequences'] else '—'} | {v['max_crops_from_one_image']} |")

# D2 re-encode identity under the two JPEG decoders
IDC = json.load(open("results/paper_facts/crop_identity_conda_pillow_11.1.0_jpeg9.json"))
IDP = json.load(open("results/paper_facts/crop_identity_pip_pillow_11.1.0.json"))
L += ["", "### D2. Cached embeddings versus re-encoding of the replayed crops, by JPEG decoder", "",
      "Source: `results/paper_facts/crop_identity_conda_pillow_11.1.0_jpeg9.json` (conda-built Pillow 11.1.0, IJG libjpeg 9: the original decoder) and "
      "`crop_identity_pip_pillow_11.1.0.json` (pip wheel, libjpeg-turbo 3.1.0; pixel-identical to the pip wheel of 11.3.0). "
      "\"Own row\" = the cached row with the same index. \"Optimal matching\" = one-to-one assignment maximising total cosine. "
      "\"Misaligned control\" = median cosine after deliberately shifting rows within each label. "
      "Labels matched the cached label files for every list and encoder under both decoders, and raw crop counts before sampling equal the August logs for all six lists.", "",
      "| Crop list | Encoder | n | Original decoder: min cosine to own row | Original decoder: share > 0.999999 | Original decoder: optimal matching = own row | "
      "Pip decoder: median cosine | Pip decoder: min cosine | Pip decoder: nearest = own row | Pip decoder: optimal matching = own row | Misaligned control (median) |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for name, e in IDC["lists"].items():
    for m, c in e["encoders"].items():
        pp = IDP["lists"][name]["encoders"][m]
        L.append(f"| {name} | {NAMES[m]} | {e['n']} | {c['cosine_to_own_row']['min']:.7f} | {100 * c['cosine_to_own_row']['share_above_0.999999']:.1f}% | "
                 f"{c['optimal_one_to_one_assignment_is_own_row']} / {e['n']} | {pp['cosine_to_own_row']['median']:.6f} | {pp['cosine_to_own_row']['min']:.6f} | "
                 f"{pp['nearest_neighbour_is_own_row']} / {e['n']} | {pp['optimal_one_to_one_assignment_is_own_row']} / {e['n']} | {c['control_misaligned_rows_cosine']['median']:.4f} |")
n_pairs = sum(e["n"] * len(e["encoders"]) for e in IDC["lists"].values())
worst = min(c["cosine_to_own_row"]["min"] for e in IDC["lists"].values() for c in e["encoders"].values())
maxd = max(c["max_abs_elementwise_difference"] for e in IDC["lists"].values() for c in e["encoders"].values())
L += ["", f"Totals under the original decoder: {n_pairs} crop–encoder pairs; lowest cosine to own row {worst:.8f}; largest element-wise difference {maxd:.2e}.",
      "", "In P3 xView building (CLIP), the optimal matching swaps rows 94 and 210. Those two crops are exact duplicates (identical embeddings), so the swap is a tie, not a mismatch.",
      "", "Raw per-class crop counts before sampling (replay = August log in every case):", "", "| Crop list | Counts |", "|---|---|"]
for name, e in IDC["lists"].items():
    L.append(f"| {name} | {e['raw_counts_replayed']} |")
DUP = json.load(open("results/paper_facts/exact_duplicate_crops.json"))
L += ["", "Exact duplicate crops among the evaluated samples (cosine > 0.999999 between two different cached rows, under every encoder). Source: `results/paper_facts/exact_duplicate_crops.json`.", "",
      "| Crop list | Evaluated crops | Duplicate pairs | Pairs (rows; chips; boxes) |", "|---|---|---|---|"]
for name, d in DUP.items():
    desc = "; ".join(f"rows {p['rows'][0]} & {p['rows'][1]} ({p['labels'][0]}), {p['sources'][0]} {p['boxes'][0]} and {p['sources'][1]} {p['boxes'][1]}" for p in d["pairs"]) or "—"
    L.append(f"| {name} | {d['evaluated_crops']} | {d['exact_duplicate_pairs_in_every_encoder']} | {desc} |")

# D3 permutation
L += ["", "### D3. Image-level permutation tests", "",
      "Source: `results/drift_stats/drift_stats.json` → `tasks.<task>.permutation`. 2,000 permutations; p = (1 + count of null ≥ observed) / 2001.", "",
      "| Task | Category | Encoder | Images (overhead / UAV) | Observed L2 | Null 95th pct | Null 99.9th pct | Null maximum | p |",
      "|---|---|---|---|---|---|---|---|---|"]
for t, T in DS["tasks"].items():
    for c in T["categories"]:
        for m in T["models"]:
            p = T["permutation"][m][c]
            L.append(f"| {t} | {c} | {NAMES[m]} | {p['n_images_overhead']} / {p['n_images_uav']} | {p['observed_l2']:.4f} | {p['null_l2_q95']:.4f} | "
                     f"{p['null_l2_q999']:.4f} | {p['null_l2_max']:.4f} | {p['p_value']:.7f} |")
x = DS["extra_permutation"]["P1/finetuned/large-vehicle"]
L += ["", f"Extended run (fine-tuned CLIP, large-vehicle): {x['n_perm']} permutations, seed {x['seed']}, p = {x['p_value']}; observed L2 {x['observed_l2']}, "
      f"null 99.9th percentile {x['null_l2_q999']}, null maximum {x['null_l2_max']}."]

# D4 drift image vs sequence
L += ["", "### D4. Drift intervals: image-level versus sequence-level resampling", "",
      "Source: `results/drift_stats/drift_stats.json` → `tasks.<task>.bootstrap.image` and `.sequence`. 95% percentile intervals, 2,000 replicates. "
      "\"Sequence\" resamples UAV crops by sequence; overhead crops are resampled by image in both.", "",
      "| Task | Category | Encoder | L2 (point) | L2 image CI | L2 sequence CI | Ratio (point) | Ratio image CI | Ratio sequence CI |",
      "|---|---|---|---|---|---|---|---|---|"]
for t, T in DS["tasks"].items():
    for c in T["categories"]:
        for m in T["models"]:
            p, bi, bs = T["point"][m][c], T["bootstrap"]["image"][m][c], T["bootstrap"]["sequence"][m][c]
            L.append(f"| {t} | {c} | {NAMES[m]} | {p['l2']:.4f} | {ci(bi['l2'])} | {ci(bs['l2'])} | {p['ratio']:.4f} | {ci(bi['ratio'])} | {ci(bs['ratio'])} |")
L += ["", "Paired change in the drift ratio relative to CLIP (percent), same replicates:", "",
      "| Task | Category | Encoder | Point | Image CI | Sequence CI |", "|---|---|---|---|---|---|"]
for t, T in DS["tasks"].items():
    for c in T["categories"]:
        for m in T["models"]:
            if m == "clip":
                continue
            pt = 100 * (T["point"][m][c]["ratio"] / T["point"]["clip"][c]["ratio"] - 1)
            L.append(f"| {t} | {c} | {NAMES[m]} | {pt:+.2f} | {ci(T['bootstrap']['image'][m][c]['ratio_pct_vs_clip'], 2, True)} | "
                     f"{ci(T['bootstrap']['sequence'][m][c]['ratio_pct_vs_clip'], 2, True)} |")
T = DS["tasks"]["P2+P3"]
L += ["", "Category-spacing-normalised drift Y_c (pooled task):", "",
      "| Category | Encoder | Y (point) | Image CI | Sequence CI | Y minus CLIP's Y: image CI | Y minus CLIP's Y: sequence CI |", "|---|---|---|---|---|---|---|"]
for c in T["categories"]:
    for m in T["models"]:
        bi, bs = T["bootstrap"]["image"][m][c], T["bootstrap"]["sequence"][m][c]
        d = (ci(bi["Y_diff_vs_clip"], 3, True), ci(bs["Y_diff_vs_clip"], 3, True)) if m != "clip" else ("—", "—")
        L.append(f"| {c} | {NAMES[m]} | {T['point'][m][c]['Y']:.4f} | {ci(bi['Y'], 3)} | {ci(bs['Y'], 3)} | {d[0]} | {d[1]} |")

# D5 classification
L += ["", "### D5. Classification and text alignment: image-level versus sequence-level", "",
      "Source: `results/classification/classification_bootstrap.json`. Recall gap = overhead − UAV, percentage points. Δm_c = overhead margin − UAV margin.", "",
      "| Task | Category | Encoder | Recall overhead | Recall UAV | Gap (point) | Gap image CI | Gap sequence CI | Δm_c (point) | Δm_c image CI | Δm_c sequence CI |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for t, T in CB["tasks"].items():
    for c in T["categories"]:
        for m in T["models"]:
            p = T["point"][m]
            bi, bs = T["bootstrap"]["image"][m][c], T["bootstrap"]["sequence"][m][c]
            L.append(f"| {t} | {c} | {NAMES[m]} | {100 * p['overhead']['per_category'][c]['recall']:.2f}% | {100 * p['uav']['per_category'][c]['recall']:.2f}% | "
                     f"{p['gap']['recall_pp'][c]:+.2f} | {ci(bi['recall_gap_pp'], 2, True)} | {ci(bs['recall_gap_pp'], 2, True)} | "
                     f"{p['gap']['delta_m'][c]:+.5f} | {ci(bi['delta_m'], 5, True)} | {ci(bs['delta_m'], 5, True)} |")
L += ["", "Anchor similarities and margins at the centroid (point estimates):", "",
      "| Task | Category | Encoder | a overhead | a UAV | A_c | Margin overhead | Margin UAV | Nearest other label (overhead / UAV) |",
      "|---|---|---|---|---|---|---|---|---|"]
for t, T in CB["tasks"].items():
    for c in T["categories"]:
        for m in T["models"]:
            o, u = T["point"][m]["overhead"]["text"][c], T["point"][m]["uav"]["text"][c]
            L.append(f"| {t} | {c} | {NAMES[m]} | {o['a']:.5f} | {u['a']:.5f} | {T['point'][m]['gap']['A'][c]:.5f} | {o['margin']:+.5f} | {u['margin']:+.5f} | "
                     f"{o['nearest_other']} / {u['nearest_other']} |")
L += ["", "Confusion matrices (rows = true label, columns = predicted label, in the task's category order):", ""]
for t, T in CB["tasks"].items():
    L.append(f"- **{t}** (order: {', '.join(T['categories'])})")
    for m in T["models"]:
        for d in ("overhead", "uav"):
            L.append(f"  - {NAMES[m]}, {d}: `{[[int(v) for v in row] for row in T['point'][m][d]['confusion']]}`")

# D6 accuracy
L += ["", "### D6. Accuracy, accuracy gaps and paired encoder differences", "",
      "Source: `results/classification/classification_bootstrap.json`; `results/paper_facts/facts.json` → `accuracy_gaps`, `paired_encoder_accuracy_difference`. "
      "Gap = overhead accuracy − UAV accuracy, percentage points.", "",
      "| Task | Encoder | Accuracy overhead | Accuracy UAV | Macro-F1 overhead | Macro-F1 UAV | Gap (point) | Gap image CI | Gap sequence CI |",
      "|---|---|---|---|---|---|---|---|---|"]
for t, T in CB["tasks"].items():
    for m in T["models"]:
        p = T["point"][m]
        g = F["accuracy_gaps"][t][m]
        L.append(f"| {t} | {NAMES[m]} | {100 * p['overhead']['accuracy']:.2f}% | {100 * p['uav']['accuracy']:.2f}% | {p['overhead']['macro_f1']:.4f} | "
                 f"{p['uav']['macro_f1']:.4f} | {g['point_gap_pp']:+.2f} | {ci(g['image_ci'], 2, True)} | {ci(g['sequence_ci'], 2, True)} |")
L += ["", "Paired difference between encoder gaps (this encoder's gap minus CLIP's gap, same replicates):", "",
      "| Task | Encoder | Point | Image CI | Sequence CI |", "|---|---|---|---|---|"]
for t in CB["tasks"]:
    for m, g in F["accuracy_gaps"][t].items():
        if m == "clip":
            continue
        L.append(f"| {t} | {NAMES[m]} | {g['point_gap_minus_clip_gap_pp']:+.2f} | {ci(g['gap_minus_clip_gap_image_ci'], 2, True)} | "
                 f"{ci(g['gap_minus_clip_gap_sequence_ci'], 2, True)} |")
L += ["", "Paired accuracy difference between encoders within one domain (encoder minus CLIP; image bootstrap, 4,000 replicates, seed 11, "
      "computed 14 October from `predictions.csv`):", "",
      "| Task | Domain | Comparison | Point (pp) | 95% image CI (pp) |", "|---|---|---|---|---|"]
for k, v in F["paired_encoder_accuracy_difference"].items():
    t, d, cmp_ = k.split("/")
    label = cmp_.replace("_minus_clip", " − CLIP").replace("remoteclip", "RemoteCLIP").replace("finetuned", "Fine-tuned CLIP")
    L.append(f"| {t} | {d} | {label} | {v['point_pp']:+.2f} | {ci(v['image_bootstrap_95ci_pp'], 2, True)} |")

# D7 correlations
C = F["correlations"]
L += ["", "### D7. Correlation inputs and values", "",
      "Source: `results/joined/joined_table.csv` (rows) and `results/joined/association.json` (stored values); recomputed in "
      "`results/paper_facts/facts.json` → `correlations`. Spearman rank correlation via `scipy.stats.spearmanr`. No ties in any column.", "",
      "| Encoder | Category | Cosine displacement | Recall overhead | Recall UAV | Recall gap (overhead − UAV, pp) | Absolute recall gap | A_c | Δm_c | "
      "Rank of cosine displacement (pooled) | Rank of absolute recall gap (pooled) |",
      "|---|---|---|---|---|---|---|---|---|---|---|"]
for r, rx, ry in zip(C["rows"], C["ranks_cos_drift"], C["ranks_abs_recall_gap"]):
    L.append(f"| {NAMES[r['model']]} | {r['category']} | {r['cos_drift']:.6f} | {100 * r['recall_overhead']:.2f}% | {100 * r['recall_uav']:.2f}% | "
             f"{r['recall_gap_pp_overhead_minus_uav']:+.2f} | {abs(r['recall_gap_pp_overhead_minus_uav']):.2f} | {r['A_c']:.5f} | {r['delta_m']:+.5f} | {rx:.0f} | {ry:.0f} |")
P = C["pooled_8_points"]
W = C["within_encoder"]
L += ["", "| Correlation of cosine displacement with… | Pooled, 8 rows | CLIP, 4 rows | RemoteCLIP, 4 rows |", "|---|---|---|---|",
      f"| absolute recall gap (the reported 0.02) | {P['cos_vs_abs_recall_gap  (the reported 0.02)']:.7f} | {W['clip']['cos_vs_abs_recall_gap']:.2f} | {W['remoteclip']['cos_vs_abs_recall_gap']:.2f} |",
      f"| signed recall gap (overhead − UAV) | {P['cos_vs_signed_recall_gap (overhead - UAV)']:.7f} | {W['clip']['cos_vs_signed_recall_gap']:.2f} | {W['remoteclip']['cos_vs_signed_recall_gap']:.2f} |",
      f"| A_c | {P['cos_vs_A_c']:.7f} | {W['clip']['cos_vs_A_c']:.2f} | {W['remoteclip']['cos_vs_A_c']:.2f} |",
      f"| absolute Δm_c | {P['cos_vs_abs_delta_m']:.7f} | {W['clip']['cos_vs_abs_delta_m']:.2f} | {W['remoteclip']['cos_vs_abs_delta_m']:.2f} |",
      "", "With 4 rows and no ties, Spearman's coefficient can only take the values 0, ±0.2, ±0.4, ±0.6, ±0.8 and ±1."]

# D8 DOTA
dm = F["dota_metadata"]
L += ["", "### D8. DOTA platform metadata of the sampled images", "",
      "Source: lines 1–2 of each `data/raw/DOTA/labelTxt/<image>.txt`; `results/paper_facts/facts.json` → `dota_metadata`.", "",
      f"- Sampled images: {dm['sampled_images']}; `imagesource` values: {dm['sampled_images_by_imagesource']}.",
      f"- Sampled crops by label and `imagesource`: {dm['sampled_crops_by_label_and_imagesource']}.",
      f"- All {sum(dm['all_469_local_images_by_imagesource'].values())} local images by `imagesource`: {dm['all_469_local_images_by_imagesource']}.",
      f"- GSD is present for all sampled images (missing: {dm['sampled_images_gsd_missing']}). Minimum, median, maximum as stored: {dm['sampled_images_gsd_min_median_max']}. "
      "The minimum is the single value in `P0256.txt`; excluding it, the range is 0.1070 to 0.5079 m/pixel (median 0.1305, n = 148)."]

# D9 VisDrone prefix groups
VP = json.load(open("results/paper_facts/visdrone_prefix_groups.json"))
tc = VP["thumbnail_correlation_16x16_grey"]
L += ["", "### D9. VisDrone filename-prefix groups", "",
      "Source: `results/paper_facts/visdrone_prefix_groups.json`. File names have the form `<prefix>_<second field>_d_<id>.jpg`. "
      "Resemblance is the mean correlation of 16×16 grey thumbnails over randomly drawn image pairs.", "",
      "| Kind of group | Groups | Images | Mean thumbnail correlation within a group |", "|---|---|---|---|",
      f"| Second field varies (clip-like) | {VP['group_kinds']['frame field varies']} | 2,105 | {tc['within_group (frame field varies)']:.3f} "
      f"(adjacent frames {tc['adjacent frames in a varying group']:.3f}; first vs last frame {tc['first vs last frame in a varying group']:.3f}) |",
      f"| Second field always `00000` (still-image sets) | {VP['group_kinds']['all frame field = 00000']} | 4,366 | {tc['within_group (all frame field = 00000)']:.3f} |",
      f"| Reference: pairs from different groups | — | — | {tc['across_groups']:.3f} |", "",
      "| Evaluated crop list | Evaluated crops | From clip-like groups | From still-image sets | Groups used (clip-like / still-image) | Largest share of crops in one group |",
      "|---|---|---|---|---|---|"]
for name in ("p1_visdrone_heldout", "p2_visdrone"):
    v = VP[name]
    L.append(f"| {name} | {v['evaluated_crops']} | {v['crops_by_group_kind']['frame field varies']} | {v['crops_by_group_kind']['all frame field = 00000']} | "
             f"{v['groups_by_kind']['frame field varies']} / {v['groups_by_kind']['all frame field = 00000']} | {100 * v['largest_share_of_crops_in_one_group']:.1f}% |")

# D10 CLIP weight files
WF = json.load(open("results/paper_facts/clip_weight_files.json"))
L += ["", "### D10. CLIP weight files", "", "Source: `results/paper_facts/clip_weight_files.json`.", "",
      f"- Tensors in `pytorch_model.bin`: {WF['bin_tensors']}; in `model.safetensors`: {WF['safetensors_tensors']}; names only in one file: "
      f"{len(WF['keys_only_in_bin']) + len(WF['keys_only_in_safetensors'])}.",
      f"- Tensors compared: {WF['common_tensors']}; not bit-identical: {len(WF['common_tensors_not_bit_identical'])}; values compared: {WF['parameters_compared']:,}; "
      f"maximum absolute difference: {WF['max_abs_difference_over_common']}.",
      f"- Transformers {WF['transformers_version']} log lines on loading:"]
L += [f"  - `{l.strip()}`" for l in WF["from_pretrained_log"]]
L += [f"- Loaded model equals the `.bin` tensors for every parameter: {WF['loaded_model_params_equal_bin']}."]

with open(out_path, "w", encoding="utf-8", newline="\n") as f:
    f.write("\n".join(L) + "\n")
print("wrote", out_path)
