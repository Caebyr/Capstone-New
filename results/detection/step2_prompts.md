# Step 2: wording in the detectors (no training)

Wordings were picked on development images only, by mean AP50; then scored on the benchmark in both domains. AP50 in % with 95% paired image-bootstrap intervals; change = picked minus default on the same images. UAV building is scored on UAVid, other classes on VisDrone.

## OWLv2 B/16

Development scores (mean AP50 over classes):

| Task | domain | default | best | all wordings, best first |
|---|---|---|---|---|
| D1 | overhead (dota_dev, 457 images) | 24.1 | bare / syn 36.0 | bare / syn 36.0, photo / syn 33.3, clip7 / syn 32.2, avg8 / syn 29.8, overhead / syn 28.4, satellite / syn 28.0 |
| D1 | uav (visdrone_dev_D1, 200 images) | 40.9 | bare / syn 51.6 | bare / syn 51.6, photo / syn 50.1, clip7 / syn 48.5, avg8 / syn 47.7, satellite / syn 45.5, drone / syn 45.3 |
| D2 | overhead (xview_dev, 1000 images) | 11.6 | bare / syn 12.1 | bare / syn 12.1, bare / plain 12.0, clip7 / plain 11.7, photo / plain 11.6, clip7 / syn 11.4, photo / syn 11.2 |
| D2 | uav (visdrone_dev_D2, 200 images) | 52.9 | bare / plain 54.8 | bare / plain 54.8, bare / syn 54.4, photo / plain 52.9, clip7 / plain 52.8, clip7 / syn 52.8, photo / syn 52.7 |

### D1 on the benchmark

Picked for overhead: `bare / syn`; picked for UAV: `bare / syn`.

| Wording | class | overhead AP50 | change | UAV AP50 | change | change in gap (UAV - overhead) |
|---|---|---|---|---|---|---|
| photo / plain | small-vehicle | 37.7 [31.7, 44.6] | - | 58.7 [57.4, 59.9] | - | - |
| photo / plain | large-vehicle | 22.3 [15.9, 29.5] | - | 27.1 [25.6, 28.9] | - | - |
| photo / plain | mean | 30.0 [25.6, 35.7] | - | 42.9 [41.9, 44.2] | - | - |
| bare / syn | small-vehicle | 51.4 [44.0, 59.9] | +13.6 [+10.8, +17.0] | 74.3 [73.1, 75.5] | +15.6 [+14.8, +16.3] | +1.9 [-1.4, +4.9] |
| bare / syn | large-vehicle | 32.0 [24.1, 39.3] | +9.8 [+6.7, +11.9] | 33.1 [31.4, 35.1] | +6.0 [+5.1, +6.8] | -3.8 [-6.1, -0.6] |
| bare / syn | mean | 41.7 [36.4, 47.8] | +11.7 [+9.7, +13.4] | 53.7 [52.6, 55.0] | +10.8 [+10.2, +11.4] | -0.9 [-2.8, +1.2] |

### D2 on the benchmark

Picked for overhead: `bare / syn`; picked for UAV: `bare / plain`.

| Wording | class | overhead AP50 | change | UAV AP50 | change | change in gap (UAV - overhead) |
|---|---|---|---|---|---|---|
| photo / plain | car | 10.4 [8.4, 12.6] | - | 78.5 [77.4, 79.7] | - | - |
| photo / plain | bus | 6.7 [4.6, 9.7] | - | 52.7 [48.5, 57.2] | - | - |
| photo / plain | truck | 8.2 [6.6, 10.2] | - | 38.9 [35.7, 42.3] | - | - |
| photo / plain | building | 23.0 [22.1, 24.1] | - | 33.5 [30.3, 36.9] | - | - |
| photo / plain | mean | 12.1 [11.3, 13.3] | - | 50.9 [49.5, 52.6] | - | - |
| bare / syn | car | 13.3 [10.7, 16.1] | +2.9 [+1.9, +4.1] | 79.2 [78.1, 80.3] | +0.6 [+0.4, +0.9] | -2.3 [-3.5, -1.2] |
| bare / syn | bus | 7.4 [5.3, 10.8] | +0.8 [+0.0, +1.7] | 54.7 [50.5, 59.3] | +2.0 [+1.1, +2.8] | +1.2 [-0.1, +2.4] |
| bare / syn | truck | 6.9 [5.3, 8.8] | -1.3 [-1.9, -0.9] | 37.8 [34.5, 41.4] | -1.1 [-2.0, -0.4] | +0.2 [-0.8, +1.2] |
| bare / syn | building | 21.3 [20.5, 22.3] | -1.7 [-2.2, -1.2] | 33.2 [30.3, 37.0] | -0.2 [-3.0, +2.6] | +1.5 [-1.2, +4.4] |
| bare / syn | mean | 12.2 [11.4, 13.5] | +0.2 [-0.2, +0.6] | 51.2 [49.8, 53.2] | +0.3 [-0.4, +1.2] | +0.1 [-0.7, +1.1] |
| bare / plain | car | 13.5 [11.0, 16.3] | +3.1 [+2.1, +4.4] | 79.6 [78.5, 80.6] | +1.1 [+0.8, +1.2] | -2.1 [-3.4, -1.1] |
| bare / plain | bus | 7.5 [5.4, 10.9] | +0.9 [+0.1, +1.8] | 55.1 [51.0, 59.6] | +2.4 [+1.5, +3.3] | +1.5 [+0.1, +2.7] |
| bare / plain | truck | 6.7 [5.2, 8.7] | -1.5 [-2.0, -0.9] | 38.1 [34.7, 41.7] | -0.8 [-1.6, -0.1] | +0.7 [-0.4, +1.5] |
| bare / plain | building | 21.3 [20.5, 22.4] | -1.7 [-1.8, -1.4] | 29.9 [27.2, 33.3] | -3.5 [-4.1, -2.8] | -1.8 [-2.5, -1.1] |
| bare / plain | mean | 12.3 [11.5, 13.7] | +0.2 [-0.1, +0.7] | 50.7 [49.3, 52.4] | -0.2 [-0.6, +0.2] | -0.4 [-1.0, +0.0] |

Score floor: OWLv2 here keeps detections down to 0.001. Default wording at B2's floor of 0.05, mean AP50 on development images: D1_overhead 22.9 (0.001: 24.1); D1_uav 40.8 (0.001: 40.9); D2_overhead 10.2 (0.001: 11.6); D2_uav 52.9 (0.001: 52.9).

## Grounding DINO tiny

Development scores (mean AP50 over classes):

| Task | domain | default | best | all wordings, best first |
|---|---|---|---|---|
| D1 | overhead (dota_dev, 229 images) | 5.5 | syn 12.3 | syn 12.3, bare 5.5, above 4.3, tiny 2.1, satellite 1.3, aerial 1.0 |
| D1 | uav (visdrone_dev_D1, 100 images) | 40.3 | syn 49.8 | syn 49.8, bare 40.3, above 26.2, tiny 16.1, satellite 5.5, aerial 4.4 |
| D2 | overhead (xview_dev, 334 images) | 5.3 | bare 5.3 | bare 5.3, syn 4.1, tiny 2.8, above 2.1, aerial 1.4, satellite 0.9 |
| D2 | uav (visdrone_dev_D2, 100 images) | 46.4 | bare 46.4 | bare 46.4, syn 35.0, above 28.7, tiny 27.4, aerial 14.2, satellite 12.0 |

### D1 on the benchmark

Picked for overhead: `syn`; picked for UAV: `syn`.

| Wording | class | overhead AP50 | change | UAV AP50 | change | change in gap (UAV - overhead) |
|---|---|---|---|---|---|---|
| bare | small-vehicle | 18.4 [15.0, 22.7] | - | 55.8 [54.2, 57.2] | - | - |
| bare | large-vehicle | 1.4 [0.8, 2.4] | - | 23.0 [21.3, 24.7] | - | - |
| bare | mean | 9.9 [8.1, 12.1] | - | 39.4 [38.2, 40.6] | - | - |
| syn | small-vehicle | 45.0 [38.0, 52.6] | +26.6 [+20.7, +32.3] | 69.3 [68.0, 70.5] | +13.5 [+12.5, +14.6] | -13.1 [-18.7, -7.2] |
| syn | large-vehicle | 2.0 [1.2, 3.2] | +0.6 [+0.1, +1.2] | 27.4 [25.7, 29.1] | +4.4 [+3.4, +5.4] | +3.8 [+2.7, +5.0] |
| syn | mean | 23.5 [19.9, 27.3] | +13.6 [+10.6, +16.5] | 48.3 [47.1, 49.4] | +9.0 [+8.1, +9.7] | -4.6 [-7.6, -1.6] |

### D2 on the benchmark

Picked for overhead: `bare`; picked for UAV: `bare`.

| Wording | class | overhead AP50 | change | UAV AP50 | change | change in gap (UAV - overhead) |
|---|---|---|---|---|---|---|
| bare | car | 5.7 [4.6, 7.1] | - | 75.5 [74.2, 76.7] | - | - |
| bare | bus | 0.9 [0.5, 1.7] | - | 24.5 [20.3, 28.6] | - | - |
| bare | truck | 1.0 [0.7, 1.8] | - | 27.8 [24.5, 30.8] | - | - |
| bare | building | 10.8 [10.0, 11.6] | - | 35.0 [31.3, 38.9] | - | - |
| bare | mean | 4.6 [4.3, 5.1] | - | 40.7 [38.9, 42.3] | - | - |

