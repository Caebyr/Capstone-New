# Improvement steps (30 November – 1 December 2026)

The follow-up in `experiments/improvement/object_vs_background.py` (end of this file) limits what Step 3's score parts show about AP50.

Reference text: `PROJECT_EXPLAINED.md`, Sections 6.16–6.19 and 10. GPU: RTX 3050 Laptop (4 GB), batch 1, frozen OWLv2 in fp32; peak GPU memory about 2 GB in the steps that report it.

## Commands (hf env, from the repo root; `HF_HUB_OFFLINE=1` and `HF_HOME` as in the November notes)

```
python -m experiments.detection.rescore_min_size                 # Step 0: 16 px and 8 px minimum (CPU, ~50 min)
python -m experiments.improvement.prompt_search owl_dev            # Step 2: choose wordings on development images
python -m experiments.improvement.prompt_search owl_test
python -m experiments.improvement.prompt_search gdino_dev
python -m experiments.improvement.prompt_search gdino_test
python -m experiments.improvement.prompt_search report
python -m experiments.improvement.adapter_owl features             # Step 3: training patches and development features (GPU, ~1 h 45 min)
python -m experiments.improvement.adapter_owl diag                 # parts of OWLv2's score
python -m experiments.improvement.adapter_owl train                # settings on development images, then 3 seeds (~20 min)
python -m experiments.improvement.adapter_owl test                 # benchmark sets, all heads in one pass (~1 h 35 min)
python -m experiments.improvement.adapter_owl report               # CPU
python -m experiments.improvement.adapter_owl min8                 # overhead sets at 8 px
python -m experiments.improvement.object_vs_background features    # cos, shift, scale, box of every patch, all benchmark images (GPU, ~1.5 h; cache embeddings/obj_bg, git-ignored)
python -m experiments.improvement.object_vs_background analyse     # ~20 min
python -m experiments.improvement.object_vs_background withclass   # CPU, stored detections
python scripts/plots/make_improvement_figures.py
```

## Data

| Split | Images | Used for |
|---|---|---|
| DOTA, 404 scenes not in the benchmark (2,018 tiles) | training the D1 overhead head | Step 3 |
| DOTA, 100 further scenes (457 tiles) | development | Steps 2, 3 |
| xView train rows 4,000–17,999 (2,500 chips) / rows 0–2,499 (1,000 chips) | training / development | Steps 2, 3 |
| VisDrone training 80% (200 development; 800 training) | development, drone-trained control | Steps 2, 3 |
| Benchmark (unchanged) | 80 DOTA scenes, xView validation, VisDrone held-out 20%, UAVid | final scores |

DOTA's split is by scene. xView chips carry no scene id; VisDrone training and held-out images share file-name groups. The benchmark's baseline scores were known before these steps.

## Step 0: 8 px minimum (`results/detection/min_size_rescore.md`)

xView car AP50, overhead / UAV: OWLv2 10.3 / 78.5 (16 px), 32.7 / 70.4 (8 px); Grounding DINO 5.7 / 75.5, 24.1 / 68.6.

## Step 2: wording (`results/detection/step2_prompts.md`)

- D1 mean AP50: OWLv2 30.0 → 41.7 overhead, 42.9 → 53.7 UAV; Grounding DINO 9.9 → 23.5, 39.4 → 48.3.
- D2: OWLv2 +0.2 [−0.2, +0.6] overhead with its picked wording; Grounding DINO picked the original wording.
- Satellite, aerial and drone templates were worse on development images.

## Step 3: score parts and adapter (`results/detection/step3_score_parts.md`, `step3_adapter.md`, `step3_min8.md`)

- For small-vehicle, car and truck, OWLv2's low overhead score comes from the per-patch shift and scale; text cosine is nearly equal across platforms. Large-vehicle and bus: both parts.
- Adapter trained on overhead, mean AP50 vs the Step 2 wording: D1 42.3 → 63.3 (+20.9 [13.3, 27.5]); D2 13.3 → 20.7 (+7.5 [5.8, 9.1]).
- UAV mean AP50 falls to 27.1 (D1) and 11.4 (D2).
- At 8 px: D1 +19.8 [13.2, 26.1]; D2 +2.3 [1.1, 3.5] with car −15.5 [−16.8, −14.0].
- Grid: heads vec / adapter, lr 1e-3 / 3e-4, 4 / 10 / 20 epochs, NMS none / 0.5. The overhead settings picked are at the edge of the grid (1e-3, 20 epochs).
- Trained with labels: not zero-shot.

## Figures (`results/figures_2026-12/`, each with a CSV)

fig5 wording and adapter; fig6 score parts; fig7 car AP50 at 16 px and 8 px; fig8 overhead AP50 with drone-like score parts (uses labels); fig9 all images vs images with the class.

## Objects against background (`results/detection/object_vs_background.md`, `images_with_class.md`)

OWLv2, "a photo of a", NMS 0.5, benchmark images; the full run reproduces the stored AP50 within 0.03 points; lowering every logit equally changes AP50 by 0.0.

- With names corrected and correct boxes ranked first (uses labels): D1 93.1 overhead / 88.1 UAV; D2 78.5 / 88.6. Ranking, not boxes, is the main limit.
- Images that contain the class only: OWLv2 D1 gap 12.4 [6.6, 16.8] → 0.9 [−5.0, 5.2]; Grounding DINO D1 29.5 → 24.1; OWLv2 D2 38.4 → 35.3; Grounding DINO D2 36.1 → 36.0. Adapter minus wording: D1 +14.8 [8.1, 20.6], D2 +5.9 [3.8, 7.9].
- Objects given drone-like shift and scale (uses labels): small-vehicle 38.9 → 73.6, car 10.4 → 39.1, truck 8.2 → 29.4; text match instead: 44.3, 17.3, 11.0. Bus: 13.5 vs 33.7 (text match). Building: no gain from shift and scale.
- Ranking by text match alone lowers AP50 on both sides; D2 gap 35.1.
