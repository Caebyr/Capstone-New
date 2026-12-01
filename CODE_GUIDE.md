# Code guide

For reviewing the code or presenting it. It says what each script does, which results it writes, and where the main ideas are in the code. Results are explained in [PROJECT_EXPLAINED.md](PROJECT_EXPLAINED.md).

## 1. How the repository is organised

| Folder | What is in it |
|---|---|
| [src/](src/) | Shared library: reading datasets, loading models, statistics, detection scoring |
| [experiments/paper/](experiments/paper/) | The submitted paper (August – October) |
| [experiments/full_scale/](experiments/full_scale/) | Larger samples, baselines and controls (November: A1–A5, C2, C3) |
| [experiments/detection/](experiments/detection/) | Detectors and their analysis (November: B1–B5, C1, 8 px re-scoring) |
| [experiments/improvement/](experiments/improvement/) | Wording, adapter, objects against background (30 November – 1 December) |
| [notebooks/](notebooks/) | Phase 1, the RemoteCLIP analysis, and CLIP fine-tuning |
| [scripts/plots/](scripts/plots/), [final_premst_results/](final_premst_results/) | Figures, drawn from saved results and embeddings |
| [scripts/audit/](scripts/audit/) | Self-checks, and the numbers quoted in the documents |
| [scripts/setup/](scripts/setup/) | Pinned model downloads |
| [results/](results/) | Every result file |

**Running a script:** from the repository root, with the `hf` environment active:

```
python -m experiments.detection.eval_detection
```

Each script starts with a description, its commands and the files it writes. Until 2 December the scripts were in the repository root, so older documents in `docs/` call them by file name only (`drift_stats.py` is now `experiments/paper/drift_stats.py`). File names did not change.

## 2. From result to code

| # | Question | Script | Writes |
|---|---|---|---|
| **Paper** | | | |
| P1 | Drift, DOTA vs VisDrone | [run_remoteclip_vs_clip.py](experiments/paper/run_remoteclip_vs_clip.py); fine-tuned arm: [notebook 04](notebooks/04_finetune_visdrone_clip.ipynb) | `results/remoteclip_vs_clip/` |
| P2, P3 | Drift, xView vs VisDrone and UAVid | [run_xview_vs_visdrone.py](experiments/paper/run_xview_vs_visdrone.py), [run_uavid_building.py](experiments/paper/run_uavid_building.py) | `results/xview_vs_visdrone/` |
| | Which crop is behind each embedding | [build_crop_manifests.py](experiments/paper/build_crop_manifests.py), [verify_crop_identity.py](experiments/paper/verify_crop_identity.py) | `results/crop_manifests/`, `results/paper_facts/crop_identity_*` |
| | Is the drift larger than chance? | [drift_stats.py](experiments/paper/drift_stats.py) | `results/drift_stats/` |
| | Does recognition drop? Text alignment | [classify_crops.py](experiments/paper/classify_crops.py) | `results/classification/` |
| | Drift and recognition side by side | [join_results.py](experiments/paper/join_results.py) | `results/joined/` |
| | Facts checked for the paper | [collect_paper_facts.py](experiments/paper/collect_paper_facts.py), [paper_facts_extra.py](experiments/paper/paper_facts_extra.py), [paper_fact_tables.py](experiments/paper/paper_fact_tables.py) | `results/paper_facts/`; Section D of `docs/paper/PROJECT_FACTS_FOR_PAPER.md` |
| **Larger samples** | | | |
| A1 | Every usable box | [build_full_pools.py](experiments/full_scale/build_full_pools.py) | `results/full_scale/pools/` |
| A2 | Up to 5,000 crops per category | [encode_full_scale.py](experiments/full_scale/encode_full_scale.py) | `embeddings/full_scale/`, manifests in `results/full_scale/` |
| A3 | Do the paper's claims hold? 20 seeds | [drift_full_scale.py](experiments/full_scale/drift_full_scale.py) | `drift_full_scale.*` |
| A4 | Drift between two sets of one platform | [same_domain_baseline.py](experiments/full_scale/same_domain_baseline.py) | `same_domain_baseline.*` |
| A5 | Shrinking drone crops; prompts | [controls_a5.py](experiments/full_scale/controls_a5.py) | `controls_a5.*` |
| C2 | CLIP with RemoteCLIP's architecture | [same_backbone.py](experiments/full_scale/same_backbone.py) | `same_backbone.*` |
| C3 | Blur and colour | [controls_quality.py](experiments/full_scale/controls_quality.py) | `controls_quality.*` |
| **Detection** | | | |
| B1 | Build the benchmark | [build_detection_sets.py](experiments/detection/build_detection_sets.py) | `benchmark_report.json`; ground truth in `data/processed/` |
| B2 | Run OWLv2 and Grounding DINO | [run_detectors.py](experiments/detection/run_detectors.py) | detections in `data/processed/` |
| B2/B3 | AP50; found or misnamed | [eval_detection.py](experiments/detection/eval_detection.py) | `detection_results.*` |
| B4 | SAM with CLIP / RemoteCLIP | [sam_pipeline.py](experiments/detection/sam_pipeline.py) | `sam_pipeline_results.*` |
| B5 | Drift inside OWLv2; drift vs loss | [drift_detection_link.py](experiments/detection/drift_detection_link.py) | `drift_vs_detection.*`, `owlv2_space_drift.json` |
| C1 | Text margin, object by object | [object_level.py](experiments/detection/object_level.py) | `object_level.*`, `object_table.csv.gz` |
| Step 0 | 16 px or 8 px minimum | [rescore_min_size.py](experiments/detection/rescore_min_size.py) | `min_size_rescore.*` |
| **Improvement** | | | |
| Step 2 | Better wording | [prompt_search.py](experiments/improvement/prompt_search.py) | `step2_*` |
| Step 3 | Score parts; trained adapter | [adapter_owl.py](experiments/improvement/adapter_owl.py) | `step3_*` |
| 6.19 | Objects against background; empty images | [object_vs_background.py](experiments/improvement/object_vs_background.py) | `object_vs_background.*`, `images_with_class.*` |
| **Figures and checks** | | | |
| | November and December figures | [make_november_figures.py](scripts/plots/make_november_figures.py), [make_improvement_figures.py](scripts/plots/make_improvement_figures.py) | `results/figures_2026-11/`, `results/figures_2026-12/` |
| | Mid-semester figures | the other scripts in [scripts/plots/](scripts/plots/) | `results/category_yardstick/`, `results/pca_tsne/` |
| | Paper figures | [make_final_figures.py](final_premst_results/make_final_figures.py) | `final_premst_results/` |
| | Quoted numbers, such as "16 px keeps 4.9% of xView cars" | [quoted_numbers.py](scripts/audit/quoted_numbers.py) | `results/quoted_numbers.*` |
| | Self-checks | [run_checks.py](scripts/audit/run_checks.py) | prints PASS or FAIL |

Detection and improvement results are in `results/detection/`; larger-sample results are in `results/full_scale/`. Commands in order, with run times: [October](results/NEW_EXPERIMENTS_2026-10.md), [November](results/NEW_EXPERIMENTS_2026-11.md), [December](results/NEW_EXPERIMENTS_2026-12.md).

## 3. Where to find the main ideas

| Idea | Code |
|---|---|
| Crops from ground truth, 16 px minimum, label mappings | [src/dataset.py](src/dataset.py): `get_dota_crops`, `get_visdrone_crops`, `get_xview_crops`, `get_uavid_crops` |
| VisDrone 80/20 split by image, before cropping | [src/dataset.py](src/dataset.py): `split_visdrone_images` |
| Embedding images; fine-tuning CLIP | [src/embeddings.py](src/embeddings.py): `encode_with_clip`, `encode_with_remoteclip`, `finetune_clip_on_crops` |
| Centroid, radius, drift, normalised drift (paper equations 1–4) | [src/stats.py](src/stats.py): `centroid`, `radius`, `drift`, `spacing_ratio` |
| Permutation test that shuffles whole images | [drift_stats.py](experiments/paper/drift_stats.py): `permutation_test` |
| Bootstrap that resamples whole images | [src/stats.py](src/stats.py): `cluster_weights`, `ci` |
| Zero-shot naming; text margin Δm (equations 5–6) | [classify_crops.py](experiments/paper/classify_crops.py): `classify`, `text_metrics` |
| 20 repeats of the 300-crop design | [drift_full_scale.py](experiments/full_scale/drift_full_scale.py): `seed_sample`, `claims_p1`, `claims_p2p3` |
| Shrinking drone crops to overhead sizes | [controls_a5.py](experiments/full_scale/controls_a5.py): `plan`, `cmd_resample` |
| Blur, colour and placebo variants | [controls_quality.py](experiments/full_scale/controls_quality.py): `variant`, `colour_transfer` |
| Detection benchmark and ignore rules | [src/detection_data.py](src/detection_data.py): `CocoBuilder` and the `build_*` functions |
| Running the detectors | [run_detectors.py](experiments/detection/run_detectors.py): `Owl`, `GDino` |
| AP50; "found" vs "misnamed" | [src/detection_eval.py](src/detection_eval.py): `coco_metrics`, `naming` |
| AP50 with paired image-bootstrap intervals | [src/ap_bootstrap.py](src/ap_bootstrap.py): `ap50`, `boot_ap50` |
| Logistic model with object size held fixed | [object_level.py](experiments/detection/object_level.py): `logit_fit`, `analyze_task` |
| OWLv2's score = (text match + shift) × scale | [src/owl_open.py](src/owl_open.py): `OwlOpen.image`, `logits` |
| Training and development images kept apart from the benchmark | [src/adapt_data.py](src/adapt_data.py): `build`, `dota_scenes` |
| Wording chosen on development images | [prompt_search.py](experiments/improvement/prompt_search.py): `owl_dev`, `picks` |
| Adapter model, loss and training | [adapter_owl.py](experiments/improvement/adapter_owl.py): `Head`, `focal`, `fit` |
| "What if" tests and perfect-ranking tests | [object_vs_background.py](experiments/improvement/object_vs_background.py): `part2`, `assign` |

## 4. A short walk through the code for a panel

1. [src/stats.py](src/stats.py): the drift formulas fit on one screen.
2. [drift_stats.py](experiments/paper/drift_stats.py), `permutation_test`: why the drift is not chance.
3. [classify_crops.py](experiments/paper/classify_crops.py), `classify`: how a crop is named.
4. [run_detectors.py](experiments/detection/run_detectors.py), then [src/detection_eval.py](src/detection_eval.py), `naming`: what the detectors do, and how misses are split.
5. [src/owl_open.py](src/owl_open.py), `OwlOpen.image` and `logits`: the parts of OWLv2's score.
6. [adapter_owl.py](experiments/improvement/adapter_owl.py), `Head` and `fit`: the trained adapter.
7. [object_vs_background.py](experiments/improvement/object_vs_background.py), `part2`: why ranking is the problem.

## 5. What is not in the repository

| Not included | Why | How to get it |
|---|---|---|
| Datasets, model weights, fine-tuned checkpoint | Many GB; the datasets have their own licences | README, "Data and models"; [download_models.py](scripts/setup/download_models.py) for detector weights |
| Embeddings, detections, benchmark ground truth | Large | Regenerated by the scripts above |
| Scripts that only edited documents | They produced no results | - |

## 6. Notes for an honest review

- Four October fact files in `results/paper_facts/` (duplicate crops, VisDrone groups, CLIP weight files, run records), some quoted numbers, the model downloads and several checks were first made with one-off commands. The code was added on 2 December: `paper_facts_extra.py`, `paper_fact_tables.py`, `quoted_numbers.py`, `run_checks.py` and `download_models.py`. Two results first added by hand to files are now made by their scripts: the 20,000-permutation check (`drift_stats.py`) and the balanced-accuracy table (`drift_full_scale.py`).
- `results/paper_facts/original_environment_records.txt` quotes local session logs, so it can't be rebuilt elsewhere.
- Image decoding differs slightly from August (see README, "Reproducing"), so re-encoding crops gives close but not identical embeddings. Reported numbers come from the saved embeddings.
