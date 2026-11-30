# What makes OWLv2's score low on overhead objects? (development images)

For each GT box, the patch whose predicted box overlaps it most (IoU >= 0.5 only). score = sigmoid((cos + shift) * scale). Medians. 'score with UAV shift/scale' and 'with UAV cos' swap that part's median for the UAV median of the same class (D1: VisDrone; D2: VisDrone), to show which part accounts for the drop. Descriptive; development images, no intervals.

| Task | class | domain | boxes (IoU >= 0.5) | cos with own text | margin | shift | scale | score | share with score >= 0.1 |
|---|---|---|---|---|---|---|---|---|---|
| D1 | small-vehicle | overhead | 2319 of 2385 | 0.254 | +0.011 | -0.397 | 17.6 | 0.070 | 39% |
| D1 | large-vehicle | overhead | 2399 of 2438 | 0.215 | +0.007 | -0.417 | 17.9 | 0.023 | 19% |
| D1 | small-vehicle | uav | 3223 of 3554 | 0.259 | +0.015 | -0.354 | 16.2 | 0.193 | 67% |
| D1 | large-vehicle | uav | 1071 of 1210 | 0.258 | -0.003 | -0.363 | 16.2 | 0.164 | 63% |
| D2 | car | overhead | 157 of 190 | 0.279 | +0.035 | -0.417 | 18.3 | 0.065 | 42% |
| D2 | bus | overhead | 172 of 176 | 0.262 | -0.018 | -0.403 | 18.3 | 0.063 | 40% |
| D2 | truck | overhead | 617 of 656 | 0.257 | +0.003 | -0.419 | 18.7 | 0.043 | 34% |
| D2 | building | overhead | 17156 of 18024 | 0.217 | +0.048 | -0.451 | 23.0 | 0.003 | 8% |
| D2 | car | uav | 3223 of 3554 | 0.286 | +0.094 | -0.354 | 16.2 | 0.265 | 71% |
| D2 | bus | uav | 154 of 179 | 0.296 | +0.031 | -0.368 | 16.6 | 0.245 | 66% |
| D2 | truck | uav | 338 of 402 | 0.258 | +0.025 | -0.364 | 16.2 | 0.160 | 65% |

Swapping medians (score at the medians):

| Task | class | overhead | overhead + UAV cos | overhead + UAV shift and scale | UAV |
|---|---|---|---|---|---|
| D1 | small-vehicle | 0.074 | 0.081 | 0.165 | 0.177 |
| D1 | large-vehicle | 0.026 | 0.055 | 0.084 | 0.156 |
| D2 | car | 0.074 | 0.083 | 0.228 | 0.248 |
| D2 | bus | 0.071 | 0.125 | 0.148 | 0.234 |
| D2 | truck | 0.046 | 0.047 | 0.151 | 0.153 |
