"""
Build the teammates' report pack (zip) from committed results, next to the repository folder.

  python -m scripts.make_report_pack Capstone_Report_Pack_2026-12-01_v2

Stops if a zip of that name exists. E-mail addresses are removed from the copied Markdown files.
"""
import os
import re
import shutil
import sys
import tempfile
import zipfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = sys.argv[1]
SC = tempfile.mkdtemp()
OUT = os.path.join(SC, NAME)
ZIP = os.path.join(os.path.dirname(REPO), NAME + ".zip")
assert not os.path.exists(ZIP), "zip already exists"
os.makedirs(OUT)


def cp(src, dst, note=None):
    s = src if os.path.isabs(src) else os.path.join(REPO, src)
    d = os.path.join(OUT, dst)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    if note or s.endswith(".md"):
        t = open(s, encoding="utf-8").read()
        t = re.sub(r"<?[\w.+-]+@gmail\.com>?", "[email removed]", t)
        open(d, "w", encoding="utf-8", newline="\n").write((f"> **Pack note:** {note}\n\n" if note else "") + t)
    else:
        shutil.copy2(s, d)


def cpdir(src, dst, skip=()):
    for r, _, fs in os.walk(os.path.join(REPO, src)):
        for f in fs:
            p = os.path.join(r, f)
            rel = os.path.relpath(p, os.path.join(REPO, src))
            if f not in skip:
                cp(p, os.path.join(dst, rel))


cp("PROJECT_EXPLAINED.md", "PROJECT_EXPLAINED.md")
cp("docs/paper/RAIT_paper_submitted.pdf", "01_Submitted_paper/RAIT_paper_submitted.pdf")

# 02 paper results
D = "02_Paper_results_300_crops"
for n in ("remoteclip_vs_clip", "xview_vs_visdrone", "drift_stats", "classification", "joined", "category_yardstick"):
    cpdir(f"results/{n}", f"{D}/{n}")
cpdir("final_premst_results", f"{D}/final_figures", skip=("make_final_figures.py",))
cp("results/NEW_EXPERIMENTS_2026-10.md", f"{D}/how_the_october_results_were_made.md")

# 03 November READY
D = "03_New_results_READY"
for f in ("drift_full_scale", "same_domain_baseline", "controls_a5"):
    for e in (".md", ".json"):
        cp(f"results/full_scale/{f}{e}", f"{D}/A_larger_samples_and_controls/{f}{e}")
cp("results/full_scale/same_backbone.md", f"{D}/C2_CLIP_L14_numbers_only/same_backbone.md",
   "Use the numbers only. The word \"isolates\" below is too strong: CLIP B/32 and L/14 also differ in patch size, and RemoteCLIP trained on DOTA and VisDrone. See PROJECT_EXPLAINED.md, Section 6.14.")
cp("results/full_scale/same_backbone.json", f"{D}/C2_CLIP_L14_numbers_only/same_backbone.json")
for f in ("detection_results.md", "detection_results.json", "sam_pipeline_results.md", "sam_pipeline_results.json",
          "drift_vs_detection.md", "drift_vs_detection.json", "owlv2_space_drift.json", "benchmark_report.json", "model_revisions.json"):
    cp(f"results/detection/{f}", f"{D}/B_detection/{f}")
for d in ("figures_2026-11", "figures_2026-12"):
    cpdir(f"results/{d}", f"{D}/figures", skip=())
for f in ("min_size_rescore.md", "min_size_rescore.json", "object_level.md", "object_level.json"):
    cp(f"results/detection/{f}", f"{D}/{'C1_object_level' if f.startswith('object') else 'B_detection'}/{f}")
for f in ("controls_quality.md", "controls_quality.json"):
    cp(f"results/full_scale/{f}", f"{D}/C3_blur_colour/{f}")
for f in ("step2_prompts.md", "step2_prompts.json", "step2_owlv2_dev.json", "step2_gdino_dev.json", "step3_adapter.md", "step3_adapter.json", "step3_adapter_dev.json",
          "step3_score_parts.md", "step3_score_parts.json", "step3_min8.md", "step3_min8.json"):
    cp(f"results/detection/{f}", f"{D}/Improvement_steps_2_and_3/{f}")
for f in ("object_vs_background", "images_with_class"):
    for e in (".md", ".json"):
        cp(f"results/detection/{f}{e}", f"{D}/Objects_vs_background/{f}{e}")
cp("results/NEW_EXPERIMENTS_2026-12.md", f"{D}/how_the_improvement_results_were_made.md")

# 04 background
D = "04_Earlier_work_and_background"
cpdir("results/pca_tsne", f"{D}/pca_tsne_true_labels")
cpdir("results/phase1_local", f"{D}/phase1_local_guessed_labels")
cpdir("diagrams", f"{D}/diagrams")
for f in ("Midsem-ppt.pdf", "Capstone Research Proposal Presentation-2 - UPDATED.pptx"):
    cp(f"docs/midsem/{f}", f"{D}/midsem/{f}")
N = "Dated August 2026. Useful for history. Where it differs from PROJECT_EXPLAINED.md, use PROJECT_EXPLAINED.md; in particular, do not repeat statements that altitude is the cause."
for f in ("PROGRESS_SUMMARY.md", "PRESENTATION_SCRIPT.md"):
    cp(f"docs/midsem/{f}", f"{D}/midsem/{f}", N)
cp("docs/TECHNICAL_REPORT.md", f"{D}/TECHNICAL_REPORT_Sept.md",
   "Dated 19 September 2026. Its \"not yet done\" items were done later. Where it differs from PROJECT_EXPLAINED.md, use PROJECT_EXPLAINED.md.")

# 05 do not cite
D = "05_DO_NOT_CITE"
cpdir("results/archive", f"{D}/superseded_results")
for f in ("drift_scores.png", "tsne_drift.png"):
    cp(f"results/phase1_lightning/{f}", f"{D}/invalid_cloud_comparison/{f}")

open(os.path.join(OUT, "00_START_HERE.md"), "w", encoding="utf-8", newline="\n").write("""# Capstone report pack, version 2 (1 December 2026; replaces the 30 November pack and the first 1 December pack)

**Start with `PROJECT_EXPLAINED.md`, Section 0.** Section 0.2 lists what changed since the earlier packs, including a corrected conclusion (Sections 6.19 and 10). Section 0.4 lists related work to read. Section 10 has the conclusion and Section 14 has the prompt to paste into an AI assistant. If any file here disagrees with it, PROJECT_EXPLAINED.md wins for the November and December work, and the submitted PDF wins for the paper.

## Folders

| Folder | What it is | Can we cite it? |
|---|---|---|
| `01_Submitted_paper` | The paper submitted to RAIT 2027 (under review) | Yes |
| `02_Paper_results_300_crops` | The numbers and images behind the paper | Yes |
| `03_New_results_READY` | Larger samples, controls, detection, improvement steps, figures | Yes, with the limits stated |
| `04_Earlier_work_and_background` | Phase 1, PCA/t-SNE, diagrams, midsem slides, September technical report | For history and method; see the notes |
| `05_DO_NOT_CITE` | Superseded results and invalid charts | **No** |

## Which image to use

| Report topic | Image | Note |
|---|---|---|
| Pipeline / method | `02.../final_figures/fig4_pipeline` | |
| Architecture and activity diagrams | `04.../diagrams/*_preview.png` | August design; check it still matches your text |
| Drift, DOTA vs VisDrone, three models | `02.../remoteclip_vs_clip/three_way_drift_comparison_heldout.png` | `_heldout` only. The split is by image (PROJECT_EXPLAINED, Section 9) |
| Drift, four xView categories | `02.../xview_vs_visdrone/four_class_drift_comparison.png` | |
| Drift as % of CLIP | `02.../final_figures/fig1_drift_vs_clip_baseline` | |
| Drift vs spacing between categories | `02.../final_figures/fig3_cross_altitude_vs_cross_category` | The image says "altitude"; explain it as overhead vs drone |
| t-SNE | `02.../final_figures/fig2_tsne_building_domain_split`, `04.../pca_tsne_true_labels` | Pictures only, not evidence |
| Same-platform baseline | `03.../figures/fig2_same_domain_baseline.png` | CLIP B/32 |
| Shrinking test | `03.../figures/fig3_resolution_control.png` | |
| Detector AP50 | `03.../figures/fig1_detection_ap50.png` | 16 px minimum, all images: show with fig7 and fig9 |
| Car AP50, 16 px vs 8 px | `03.../figures/fig7_car_min_size.png` | Use with any car result |
| SAM: outlined vs still found | `03.../figures/fig4_sam_found_vs_proposed.png` | Subset of images |
| Wording and adapter | `03.../figures/fig5_wording_and_adapter.png` | Adapter is trained with labels; it harms UAV images |
| Why OWLv2 scores overhead low | `03.../figures/fig6_score_parts.png` | Medians, development images; show with fig8 |
| What if overhead objects were scored like drone objects | `03.../figures/fig8_drone_like_scores.png` | Uses labels; not an achievable result |
| All images vs images with the class | `03.../figures/fig9_images_with_class.png` | Use with any DOTA detector result |

## Care needed

- **`04.../phase1_local_guessed_labels`:** labels were the model's own guesses. Use only to say drift was first observed there.
- **`05.../invalid_cloud_comparison`:** these charts mixed two different models. Never use them.
- **`05.../superseded_results`:** includes the first three-way run, which tested on training images.
- **Full-scale tables:** "FULL" means up to 5,000 crops per category and side, not every image.
- Older documents may say "satellite" for DOTA and "altitude" for the overhead/drone difference. Prefer "overhead" and "cross-domain".

## Not included

Datasets, model files, embeddings and per-crop lists (too large), `README.md` and the November working notes (PROJECT_EXPLAINED.md replaces them).
""")

n = 0
with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
    for r, _, fs in os.walk(OUT):
        for f in sorted(fs):
            p = os.path.join(r, f)
            z.write(p, os.path.relpath(p, SC)); n += 1
with zipfile.ZipFile(ZIP) as z:
    assert z.testzip() is None
    names = z.namelist()
print(ZIP, n, "files", round(os.path.getsize(ZIP) / 2**20, 1), "MB; longest path", max(map(len, names)))
for top in sorted({x.split("/")[1] for x in names}):
    sub = [x for x in names if x.split("/")[1] == top]
    print(f"  {top}: {len(sub)} files, {sum(x.endswith(('.png', '.pdf')) for x in sub)} images/PDFs")
