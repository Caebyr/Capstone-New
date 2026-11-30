# Object-level test: does an object's text margin go with being detected? (C1)

Unit = one ground-truth box, from the B5 sample (400 seeded images per set). **The two tasks are analysed separately**: they share VisDrone boxes, and an earlier version pooled them and counted 7,791 boxes twice. Different boxes over both tasks: 20,209. Margin = cos(own class text) - max cos(other class texts) for the box's crop, prompt "a photo of a {}", z-scored within the task; CLIP and RemoteCLIP are not part of either detector. Size = log2 sqrt(area) and log2 aspect ratio. Category fixed effects throughout. 95% CIs: image-cluster bootstrap. Found: an overlapping detection (IoU >= 0.5) with score >= 0.1; success: found and named.

This asks which objects get detected. It does not answer B5's question (which categories lose more), and it is an association, not a cause.

## Task D1 (13,113 boxes, 557 images, 500 bootstrap reps)

| Category | overhead boxes | UAV boxes |
|---|---|---|
| small-vehicle | 3116 | 6851 |
| large-vehicle | 986 | 2160 |

| Detector | outcome | overhead | UAV |
|---|---|---|---|
| OWLv2 B/16 | found | 58.9% | 87.0% |
| OWLv2 B/16 | named_given_found | 92.3% | 86.4% |
| OWLv2 B/16 | success | 54.4% | 75.1% |
| Grounding DINO tiny | found | 43.5% | 75.1% |
| Grounding DINO tiny | named_given_found | 82.4% | 78.9% |
| Grounding DINO tiny | success | 35.9% | 59.3% |

Odds ratio per +1 SD of margin, holding size, category and domain fixed (M2):

| Detector | outcome | CLIP margin | RemoteCLIP margin |
|---|---|---|---|
| OWLv2 B/16 | found | 1.25 [1.02, 1.57] | 1.18 [1.08, 1.27] |
| OWLv2 B/16 | named_given_found | 2.04 [1.75, 2.42] | 1.58 [1.45, 1.75] |
| OWLv2 B/16 | success | 1.60 [1.33, 1.97] | 1.33 [1.25, 1.44] |
| Grounding DINO tiny | found | 1.84 [1.60, 2.10] | 1.11 [1.04, 1.18] |
| Grounding DINO tiny | named_given_found | 1.43 [1.23, 1.66] | 1.50 [1.40, 1.63] |
| Grounding DINO tiny | success | 1.95 [1.72, 2.25] | 1.32 [1.24, 1.40] |

Within one domain (success; category and size held fixed):

| Detector | domain | CLIP margin | RemoteCLIP margin |
|---|---|---|---|
| OWLv2 B/16 | overhead | 1.13 [0.74, 1.73] | 1.14 [0.99, 1.35] |
| OWLv2 B/16 | uav | 2.41 [2.12, 2.80] | 1.43 [1.33, 1.54] |
| Grounding DINO tiny | overhead | 2.01 [1.45, 2.83] | 1.00 [0.88, 1.11] |
| Grounding DINO tiny | uav | 1.91 [1.65, 2.14] | 1.45 [1.36, 1.54] |

Overhead minus UAV, average marginal effect in percentage points (M0 category; M1 + size; M2 + size + margin):

| Detector | outcome | M0 | M1 | M2 CLIP | M2 RemoteCLIP |
|---|---|---|---|---|---|
| OWLv2 B/16 | found | -28.1 [-36.5, -19.1] | -24.4 [-32.6, -16.1] | -25.2 [-33.3, -16.3] | -23.5 [-31.5, -15.4] |
| OWLv2 B/16 | named_given_found | +5.6 [+2.7, +7.9] | +5.7 [+3.0, +7.7] | +6.1 [+3.4, +8.1] | +6.0 [+3.2, +8.1] |
| OWLv2 B/16 | success | -20.7 [-30.2, -11.3] | -15.8 [-24.7, -7.3] | -17.6 [-26.6, -9.0] | -14.2 [-22.8, -6.1] |
| Grounding DINO tiny | found | -31.6 [-38.1, -23.9] | -26.1 [-32.2, -18.8] | -28.3 [-34.3, -21.6] | -25.5 [-31.6, -18.2] |
| Grounding DINO tiny | named_given_found | +0.6 [-4.5, +5.3] | +0.8 [-4.0, +5.4] | +0.0 [-5.0, +4.7] | +2.3 [-2.3, +6.6] |
| Grounding DINO tiny | success | -23.4 [-29.6, -16.4] | -19.0 [-25.1, -12.2] | -21.7 [-27.5, -15.2] | -17.2 [-23.3, -10.1] |

Success rate in the lowest -> highest third of margin, within each category and domain (descriptive, no intervals):

| Encoder | detector | category | overhead | UAV |
|---|---|---|---|---|
| CLIP ViT-B/32 | OWLv2 B/16 | small-vehicle | 56% -> 65% | 76% -> 96% |
| CLIP ViT-B/32 | OWLv2 B/16 | large-vehicle | 49% -> 33% | 31% -> 52% |
| CLIP ViT-B/32 | Grounding DINO tiny | small-vehicle | 30% -> 61% | 48% -> 83% |
| CLIP ViT-B/32 | Grounding DINO tiny | large-vehicle | 19% -> 14% | 37% -> 46% |
| RemoteCLIP ViT-L/14 | OWLv2 B/16 | small-vehicle | 62% -> 56% | 86% -> 90% |
| RemoteCLIP ViT-L/14 | OWLv2 B/16 | large-vehicle | 33% -> 53% | 22% -> 59% |
| RemoteCLIP ViT-L/14 | Grounding DINO tiny | small-vehicle | 49% -> 38% | 62% -> 78% |
| RemoteCLIP ViT-L/14 | Grounding DINO tiny | large-vehicle | 10% -> 22% | 21% -> 62% |

## Task D2 (14,887 boxes, 920 images, 500 bootstrap reps)

| Category | overhead boxes | UAV boxes |
|---|---|---|
| car | 168 | 6851 |
| bus | 127 | 306 |
| truck | 273 | 634 |
| building | 6139 | 389 |

| Detector | outcome | overhead | UAV |
|---|---|---|---|
| OWLv2 B/16 | found | 30.4% | 87.8% |
| OWLv2 B/16 | named_given_found | 85.8% | 95.9% |
| OWLv2 B/16 | success | 26.1% | 84.2% |
| Grounding DINO tiny | found | 35.1% | 90.5% |
| Grounding DINO tiny | named_given_found | 73.7% | 93.0% |
| Grounding DINO tiny | success | 25.9% | 84.1% |

Odds ratio per +1 SD of margin, holding size, category and domain fixed (M2):

| Detector | outcome | CLIP margin | RemoteCLIP margin |
|---|---|---|---|
| OWLv2 B/16 | found | 1.53 [1.40, 1.69] | 2.58 [2.33, 2.90] |
| OWLv2 B/16 | named_given_found | 2.09 [1.83, 2.45] | 1.61 [1.40, 1.88] |
| OWLv2 B/16 | success | 1.74 [1.59, 1.93] | 2.51 [2.30, 2.78] |
| Grounding DINO tiny | found | 1.29 [1.19, 1.42] | 2.12 [1.87, 2.42] |
| Grounding DINO tiny | named_given_found | 2.06 [1.81, 2.36] | 1.39 [1.22, 1.62] |
| Grounding DINO tiny | success | 1.64 [1.50, 1.79] | 2.04 [1.83, 2.27] |

Within one domain (success; category and size held fixed):

| Detector | domain | CLIP margin | RemoteCLIP margin |
|---|---|---|---|
| OWLv2 B/16 | overhead | 1.08 [0.94, 1.23] | 1.92 [1.61, 2.32] |
| OWLv2 B/16 | uav | 2.30 [2.08, 2.56] | 2.80 [2.58, 3.12] |
| Grounding DINO tiny | overhead | 1.02 [0.89, 1.18] | 1.51 [1.27, 1.85] |
| Grounding DINO tiny | uav | 2.31 [2.07, 2.54] | 2.44 [2.18, 2.79] |

Overhead minus UAV, average marginal effect in percentage points (M0 category; M1 + size; M2 + size + margin):

| Detector | outcome | M0 | M1 | M2 CLIP | M2 RemoteCLIP |
|---|---|---|---|---|---|
| OWLv2 B/16 | found | -40.4 [-45.3, -34.8] | -17.6 [-22.7, -12.4] | -15.0 [-20.1, -10.0] | -17.7 [-22.8, -12.7] |
| OWLv2 B/16 | named_given_found | -6.7 [-9.7, -4.2] | -2.5 [-5.1, -0.4] | -2.0 [-4.7, +0.3] | -2.7 [-5.3, -0.5] |
| OWLv2 B/16 | success | -42.7 [-48.0, -37.8] | -17.7 [-23.0, -11.9] | -13.9 [-19.0, -8.7] | -17.2 [-22.6, -11.8] |
| Grounding DINO tiny | found | -40.9 [-46.5, -35.8] | -21.0 [-26.5, -16.1] | -19.5 [-24.8, -14.6] | -20.8 [-26.3, -16.1] |
| Grounding DINO tiny | named_given_found | -15.6 [-19.6, -12.4] | -7.4 [-10.2, -5.3] | -6.3 [-9.0, -4.1] | -7.3 [-10.1, -5.2] |
| Grounding DINO tiny | success | -50.1 [-55.1, -45.1] | -26.0 [-31.5, -20.0] | -22.2 [-27.7, -16.8] | -24.0 [-29.4, -18.2] |

Success rate in the lowest -> highest third of margin, within each category and domain (descriptive, no intervals):

| Encoder | detector | category | overhead | UAV |
|---|---|---|---|---|
| CLIP ViT-B/32 | OWLv2 B/16 | car | 50% -> 62% | 75% -> 98% |
| CLIP ViT-B/32 | OWLv2 B/16 | bus | 33% -> 40% | 70% -> 90% |
| CLIP ViT-B/32 | OWLv2 B/16 | truck | 31% -> 19% | 52% -> 70% |
| CLIP ViT-B/32 | OWLv2 B/16 | building | 18% -> 36% | 80% -> 87% |
| CLIP ViT-B/32 | Grounding DINO tiny | car | 39% -> 68% | 79% -> 98% |
| CLIP ViT-B/32 | Grounding DINO tiny | bus | 0% -> 2% | 21% -> 65% |
| CLIP ViT-B/32 | Grounding DINO tiny | truck | 13% -> 5% | 38% -> 70% |
| CLIP ViT-B/32 | Grounding DINO tiny | building | 22% -> 36% | 82% -> 92% |
| RemoteCLIP ViT-L/14 | OWLv2 B/16 | car | 48% -> 62% | 71% -> 98% |
| RemoteCLIP ViT-L/14 | OWLv2 B/16 | bus | 43% -> 33% | 61% -> 92% |
| RemoteCLIP ViT-L/14 | OWLv2 B/16 | truck | 26% -> 23% | 50% -> 74% |
| RemoteCLIP ViT-L/14 | OWLv2 B/16 | building | 9% -> 47% | 74% -> 94% |
| RemoteCLIP ViT-L/14 | Grounding DINO tiny | car | 45% -> 71% | 76% -> 98% |
| RemoteCLIP ViT-L/14 | Grounding DINO tiny | bus | 2% -> 2% | 27% -> 58% |
| RemoteCLIP ViT-L/14 | Grounding DINO tiny | truck | 12% -> 4% | 42% -> 68% |
| RemoteCLIP ViT-L/14 | Grounding DINO tiny | building | 14% -> 45% | 79% -> 95% |

