# Visual Drift of Vision-Language Embeddings Between Overhead and UAV Imagery

Capstone project (CPG No. 141), Thapar Institute of Engineering and Technology, Patiala. Mentor: Dr. Geeta Kasana.
Team: Anoop Singh Sachdev · Arnav Gupta · Kabir Oberoi · Khushpreet Kaur · Siddhant Saxena

We measure how far a category's embedding centroid moves between overhead imagery (DOTA, xView) and UAV imagery (VisDrone, UAVid), using one frozen encoder per comparison: CLIP ViT-B/32, RemoteCLIP ViT-L/14, and a CLIP fine-tuned on held-out VisDrone images. We then test whether that movement goes with a loss of zero-shot recognition.

- **New to the project?** Read [PROJECT_EXPLAINED.md](PROJECT_EXPLAINED.md), a plain-English account of every concept, step, result and mistake fixed.
- **Reviewing the code?** Read [CODE_GUIDE.md](CODE_GUIDE.md): every result, its script, and where the main ideas are.
- **The paper:** [docs/paper/RAIT_paper_submitted.pdf](docs/paper/RAIT_paper_submitted.pdf), submitted to RAIT 2027 and under review.

## Status (1 Dec 2026): all planned work done

**In the paper** (300 ground-truth crops per category and domain, seed 42):
- Drift for six categories in three comparisons: P1 DOTA–VisDrone (small and large vehicle, three encoders), P2 xView–VisDrone (car, bus, truck) and P3 xView–UAVid (building).
- Image-level permutation tests and bootstrap intervals.
- Zero-shot crop classification and the text-alignment measures A_c and Δm_c.
- A crop manifest that links every cached embedding to its source image and box.

**Added in November** (details: [results/NEW_EXPERIMENTS_2026-11.md](results/NEW_EXPERIMENTS_2026-11.md)):
- The paper's qualitative claims re-tested with up to 5,000 crops per category and domain, and over 20 seeds. All hold in at least 19 of 20.
- A same-domain baseline, a resolution-matching control and five prompt templates.
- Zero-shot detection on a five-set overhead/UAV benchmark, with COCO AP and found-vs-named diagnostics:
  - OWLv2;
  - Grounding DINO;
  - SAM proposals named by CLIP / RemoteCLIP.
- Drift measured inside OWLv2's embedding space, linked to per-category detection loss.
- Follow-up controls:
  - an object-level test of text margin vs detection, per task, with size held fixed;
  - a same-backbone encoder (OpenAI CLIP ViT-L/14);
  - a blur / colour control with a placebo and intervals;
  - detector scores at an 8 px minimum box size as well as 16 px (the xView car gap depends on it).
- Limitations are listed as threats to validity in `PROJECT_EXPLAINED.md` §9.

**Improvement steps** (30 Nov – 1 Dec; [results/NEW_EXPERIMENTS_2026-12.md](results/NEW_EXPERIMENTS_2026-12.md)):
- Everyday wording raises DOTA–VisDrone AP50 on both platforms; no gain on xView.
- OWLv2's low overhead score is mostly its word-independent shift and scale for small-vehicle, car and truck; AP50 is limited by ranking against false alarms, and on DOTA many of those are on images without vehicles (`PROJECT_EXPLAINED.md` §6.19).
- An adapter trained on overhead images raises DOTA mean AP50 from 42 to 63 and lowers drone AP50; mixed on xView.

Conclusion and future work: `PROJECT_EXPLAINED.md` §10. Not done: zooming, viewing angle (UAVDT).

## Repository layout

```
README.md, PROJECT_EXPLAINED.md   start here
environment.yml, requirements.txt the pinned `hf` environment

src/
  dataset.py        ground-truth crop extraction (DOTA, VisDrone, xView streaming, UAVid masks), label mappings, VisDrone 80/20 split
  embeddings.py     CLIP / RemoteCLIP loading, batched encoding, fine-tuning helpers
  crop_sets.py      where each cached embedding set lives; task definitions for the October analyses
  stats.py          image-level permutation and bootstrap helpers
  full_scale.py     full box pools (same filters as dataset.py), local xView parquet reader, seeded sampling
  detection_data.py COCO-format detection benchmark (DOTA tiles, VisDrone held-out, xView val, UAVid)
  detection_eval.py pycocotools scoring, class-agnostic AP, found-vs-named diagnostics (+ self-test)
  ap_bootstrap.py   AP50 with paired image-bootstrap intervals
  adapt_data.py, owl_open.py   development / training images and OWLv2 internals for the improvement steps

experiments/        run from the root as `python -m experiments.<group>.<script>`; CODE_GUIDE.md maps every result to its script
  paper/            the submitted paper: run_remoteclip_vs_clip, run_xview_vs_visdrone, run_uavid_building, build_crop_manifests,
                    drift_stats, classify_crops, join_results, verify_crop_identity, collect_paper_facts, paper_facts_extra, paper_fact_tables
  full_scale/       A1-A5, C2, C3: build_full_pools, encode_full_scale, drift_full_scale, same_domain_baseline, controls_a5,
                    same_backbone, controls_quality
  detection/        B1-B5, C1, 8 px: build_detection_sets, run_detectors, eval_detection, sam_pipeline, drift_detection_link,
                    object_level, rescore_min_size
  improvement/      Steps 2, 3 and objects vs background: prompt_search, adapter_owl, object_vs_background

scripts/
  plots/            figures (mid-semester, November, December)
  audit/            run_checks (self-checks), quoted_numbers (numbers used in the documents)
  setup/            download_models (pinned weights)
  make_report_pack.py   zip of results for the report

notebooks/
  01_phase1_reproduction.ipynb    local reproduction of the original cloud Phase-1 experiment
  03_remoteclip.ipynb             loads P1 results, CLIP vs RemoteCLIP analysis and plot
  04_finetune_visdrone_clip.ipynb fine-tuned CLIP arm (held-out split), three-way comparison

results/            all result JSON/CSV/tables/figures (committed); results/figures_2026-11 and figures_2026-12; results/archive/ holds superseded ones
final_premst_results/  paper-ready figures + make_final_figures.py (the paper's t-SNE figure comes from here)
configs/experiment.yaml   Phase-1 reproduction configuration
diagrams/           draw.io sources for the midsem report diagrams
docs/               working log and rules (PROJECT_CONTEXT.md), technical report, midsem material, paper material

data/  models/  embeddings/    git-ignored (multi-GB); see below
```

## Environment setup (from scratch)

1. Install Miniconda, then once, in Anaconda Prompt: `conda init powershell`. Reopen VS Code.
2. From the repo root:
   ```
   conda env create -f environment.yml
   conda activate hf
   python -m ipykernel install --user --name hf --display-name "Python (hf)"
   python -m ipykernel install --user --name hf-capstone --display-name "Python (hf-capstone)"
   ```
3. Check: `python -c "import torch, transformers; print(torch.__version__, torch.cuda.is_available(), transformers.__version__)"` should print `2.5.1+cu118 True 4.49.0`.
4. In VS Code, run **Python: Select Interpreter** and pick the `hf` env. In notebooks, pick the kernel **Python (hf)** (notebook 03 uses **Python (hf-capstone)**).

Pinned on purpose: `torch 2.5.1+cu118`, `transformers 4.49.0` (newer versions refuse to `torch.load` this CLIP checkpoint under torch < 2.6), `scikit-learn 1.3.2`, `numpy 1.26.4`. Don't upgrade these without a demonstrated need.

GPU: RTX 3050 Laptop, 4 GB. Keep batch sizes at 1–4, use `torch.no_grad()`, and load one encoder at a time.

Hugging Face cache: the CLIP revision used throughout (`openai/clip-vit-base-patch32` @ `3d74acf9…`) and the xView/UAVid caches are kept at `D:\C drive data\Kabir Oberoi\.cache\huggingface`. Point `HF_HOME` there to reuse them instead of downloading again.

## Data and models (not in git)

```
data/raw/DOTA/images/, labelTxt/           part1 (469 images, the paper's set); labels for all parts
data/raw/DOTA/images_part2_part3/          parts 2-3, extracted Nov 2026 (used only by the full-scale scripts)
data/raw/VisDrone/VisDrone2019-DET-train/  images/ + annotations/ (6,471)
data/raw/UAVid/modified_uavid_dataset/     train_data, val_data, test_data (Kaggle mirror)
xView                                      HichTala/xview parquet in the HF cache (pinned revision); the paper's scripts stream it
models/RemoteCLIP/RemoteCLIP-ViT-L-14.pt
models/finetuned_clip_visdrone_heldout/finetuned_clip_visdrone_heldout_epoch3.pt
embeddings/{phase1_lightning,phase1_local,remoteclip_vs_clip,xview_vs_visdrone}/   the paper's cached *_feats.npy / *_labels.npy
embeddings/full_scale/                     November full-scale, control and OWLv2-space embeddings
embeddings/adapter/                        Step 3 training patches, development features and trained heads (regenerable)
data/processed/detection/                  detection benchmark images, COCO ground truth, detections, SAM proposals
```

Checkpoint checksums and dataset revisions are in `results/NEW_EXPERIMENTS_2026-10.md`; detector, SAM and CLIP-L revisions in `results/detection/model_revisions.json`. Set `HF_HUB_OFFLINE=1` to load everything from the cache.

## Reproducing

Run everything from the repo root with the `hf` env active. First check the code with `python -m scripts.audit.run_checks`. Heavy GPU jobs are plain scripts, not notebooks: an earlier notebook-driven run hung (see `docs/PROJECT_CONTEXT.md` §7b).

```
python -m experiments.paper.run_remoteclip_vs_clip        # P1 (fine-tuned arm: notebooks/04_finetune_visdrone_clip.ipynb)
python -m experiments.paper.run_xview_vs_visdrone         # P2
python -m experiments.paper.run_uavid_building            # P3
python -m experiments.paper.build_crop_manifests          # ~25 min, GPU, streams xView
python -m experiments.paper.drift_stats                   # ~13 min, CPU
python -m experiments.paper.classify_crops --bootstrap    # ~7 min
python -m experiments.paper.join_results
```

The November full-scale, control and detection runs (commands and run times): [results/NEW_EXPERIMENTS_2026-11.md](results/NEW_EXPERIMENTS_2026-11.md).

All reported numbers come from the cached embeddings. Re-extracting them with today's pip Pillow (libjpeg-turbo) shifts JPEG-derived values slightly, within the reported intervals. See `docs/paper/CLARIFICATIONS_FOR_PAPER.md`, item 10.
