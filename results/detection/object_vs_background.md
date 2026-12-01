# Does a low OWLv2 score explain the low overhead AP50? (benchmark images)

OWLv2, "a photo of a ...", NMS 0.5, 16 px minimum, AP50 in % [95% paired image-bootstrap interval]. Rows are defined at the top of `object_vs_background.py`. Lowering every score equally was checked to leave AP50 unchanged (0.0 in every class). Swaps and oracles use labels; they bound an effect and are not achievable results.

## D1: AP50

| Row | class | overhead | change | drone | change | gap (drone - overhead) |
|---|---|---|---|---|---|---|
| as it is | small-vehicle | 38.9 [33.7, 45.7] | - | 59.0 [57.7, 60.3] | - | +20.1 [+13.2, +25.4] |
| as it is | large-vehicle | 22.5 [16.1, 30.3] | - | 27.3 [25.5, 29.2] | - | +4.7 [-3.2, +11.7] |
| as it is | mean | 30.7 [26.3, 36.0] | - | 43.1 [42.1, 44.3] | - | +12.4 [+7.1, +16.8] |
| as it is, no score floor | small-vehicle | 38.9 [33.7, 45.7] | +0.0 [+0.0, +0.0] | 59.0 [57.7, 60.3] | +0.0 [+0.0, +0.0] | +20.1 [+13.2, +25.4] |
| as it is, no score floor | large-vehicle | 22.5 [16.1, 30.3] | +0.0 [+0.0, +0.0] | 27.3 [25.5, 29.2] | +0.0 [+0.0, +0.0] | +4.7 [-3.2, +11.7] |
| as it is, no score floor | mean | 30.7 [26.3, 36.0] | +0.0 [+0.0, +0.0] | 43.1 [42.1, 44.3] | +0.0 [+0.0, +0.0] | +12.4 [+7.1, +16.8] |
| rank by text match only | small-vehicle | 30.3 [25.6, 36.8] | -8.6 [-12.1, -5.3] | 44.2 [42.9, 45.6] | -14.8 [-15.6, -13.8] | +13.9 [+7.3, +19.0] |
| rank by text match only | large-vehicle | 17.6 [11.1, 24.5] | -4.9 [-8.3, -2.2] | 21.2 [19.5, 23.1] | -6.1 [-6.8, -5.4] | +3.5 [-3.5, +10.5] |
| rank by text match only | mean | 24.0 [19.9, 29.0] | -6.8 [-9.4, -4.7] | 32.7 [31.6, 33.9] | -10.4 [-11.1, -9.8] | +8.7 [+3.6, +13.0] |
| rank by shift and scale only | small-vehicle | 15.3 [12.6, 19.0] | -23.5 [-27.8, -19.9] | 17.0 [16.0, 18.0] | -42.0 [-43.0, -41.0] | +1.6 [-2.1, +4.5] |
| rank by shift and scale only | large-vehicle | 5.8 [3.5, 8.7] | -16.7 [-22.5, -11.9] | 6.1 [5.6, 6.7] | -21.2 [-22.6, -19.8] | +0.3 [-2.7, +2.6] |
| rank by shift and scale only | mean | 10.6 [8.6, 13.0] | -20.1 [-24.1, -17.1] | 11.5 [10.9, 12.1] | -31.6 [-32.6, -30.7] | +1.0 [-1.5, +3.1] |
| objects get drone-like shift and scale (best case) | small-vehicle | 73.6 [68.3, 80.3] | +34.8 [+31.2, +38.0] | - | - | -14.7 [-21.6, -9.3] |
| objects get drone-like shift and scale (best case) | large-vehicle | 57.6 [47.1, 66.7] | +35.0 [+29.1, +38.8] | - | - | -30.3 [-39.8, -19.9] |
| objects get drone-like shift and scale (best case) | mean | 65.6 [59.6, 71.7] | +34.9 [+31.0, +37.8] | - | - | -22.5 [-28.8, -16.6] |
| objects and background get drone-like shift and scale | small-vehicle | 59.9 [53.9, 67.7] | +21.0 [+18.7, +23.7] | - | - | -0.9 [-8.8, +5.2] |
| objects and background get drone-like shift and scale | large-vehicle | 52.3 [41.6, 61.3] | +29.7 [+24.6, +33.0] | - | - | -25.0 [-34.6, -14.5] |
| objects and background get drone-like shift and scale | mean | 56.1 [50.0, 62.5] | +25.4 [+22.2, +27.9] | - | - | -13.0 [-19.5, -6.9] |
| objects get drone-like text match | small-vehicle | 44.3 [38.7, 51.7] | +5.4 [+4.5, +6.6] | - | - | +14.6 [+7.2, +20.5] |
| objects get drone-like text match | large-vehicle | 63.4 [54.6, 71.3] | +40.9 [+35.0, +46.7] | - | - | -36.2 [-44.2, -26.6] |
| objects get drone-like text match | mean | 53.9 [48.3, 59.4] | +23.2 [+20.0, +26.4] | - | - | -10.8 [-16.3, -5.1] |
| only images containing the class | small-vehicle | 53.9 [48.7, 60.2] | +15.0 [+11.1, +19.2] | 59.2 [58.0, 60.5] | +0.2 [+0.1, +0.4] | +5.3 [-0.9, +10.4] |
| only images containing the class | large-vehicle | 31.2 [23.9, 39.3] | +8.7 [+5.9, +12.0] | 27.6 [25.8, 29.6] | +0.3 [+0.2, +0.5] | -3.6 [-12.0, +4.2] |
| only images containing the class | mean | 42.6 [38.2, 47.9] | +11.8 [+9.2, +14.5] | 43.4 [42.3, 44.6] | +0.3 [+0.2, +0.4] | +0.8 [-4.8, +5.2] |
| oracle: correct boxes ranked first | small-vehicle | 93.1 [89.1, 97.0] | +54.2 [+48.7, +59.2] | 87.1 [87.1, 88.1] | +28.2 [+27.3, +29.7] | -5.9 [-8.9, -2.0] |
| oracle: correct boxes ranked first | large-vehicle | 73.3 [64.4, 81.2] | +50.7 [+43.0, +57.7] | 41.6 [39.6, 43.6] | +14.3 [+13.0, +15.4] | -31.7 [-39.6, -22.8] |
| oracle: correct boxes ranked first | mean | 83.2 [78.2, 87.6] | +52.5 [+47.8, +56.6] | 64.4 [63.4, 65.3] | +21.2 [+20.5, +22.1] | -18.8 [-23.3, -13.9] |
| oracle: background boxes removed | small-vehicle | 76.6 [71.6, 82.5] | +37.7 [+32.9, +42.3] | 66.9 [65.9, 68.2] | +7.9 [+7.5, +8.6] | -9.7 [-15.7, -4.4] |
| oracle: background boxes removed | large-vehicle | 48.7 [40.8, 57.1] | +26.2 [+21.3, +31.4] | 32.1 [30.2, 34.2] | +4.8 [+4.3, +5.5] | -16.6 [-25.5, -8.3] |
| oracle: background boxes removed | mean | 62.7 [57.8, 68.1] | +31.9 [+27.9, +36.2] | 49.5 [48.5, 50.7] | +6.4 [+6.0, +6.9] | -13.2 [-18.7, -8.1] |
| oracle: names corrected | small-vehicle | 41.4 [35.9, 48.6] | +2.5 [+1.7, +3.6] | 70.7 [69.4, 72.1] | +11.7 [+11.1, +12.5] | +29.3 [+22.0, +35.1] |
| oracle: names corrected | large-vehicle | 37.8 [29.6, 46.4] | +15.2 [+9.8, +21.5] | 71.6 [69.7, 73.4] | +44.3 [+42.3, +46.6] | +33.8 [+24.9, +41.9] |
| oracle: names corrected | mean | 39.6 [34.5, 45.4] | +8.9 [+5.9, +12.3] | 71.1 [69.9, 72.5] | +28.0 [+26.9, +29.3] | +31.6 [+25.5, +36.6] |
| oracle: names corrected, then ranked first | small-vehicle | 94.1 [90.1, 97.0] | +55.2 [+49.2, +59.7] | 88.1 [87.1, 89.1] | +29.2 [+28.0, +30.4] | -5.9 [-8.9, -2.0] |
| oracle: names corrected, then ranked first | large-vehicle | 92.1 [88.1, 96.0] | +69.5 [+62.4, +76.8] | 88.1 [87.1, 89.1] | +60.9 [+58.5, +62.6] | -4.0 [-7.9, -0.0] |
| oracle: names corrected, then ranked first | mean | 93.1 [90.1, 95.5] | +62.4 [+57.3, +66.6] | 88.1 [87.1, 88.6] | +45.0 [+43.7, +46.1] | -5.0 [-7.4, -2.0] |

## D1: objects against background

'Box' = share of objects with some patch box at IoU >= 0.5. Medians of those object boxes, and of the strongest background boxes of the class (as many as there are such objects). 'Beats' = share of those objects that score above every background box of their own image, by full score, by text match only, by shift and scale only [95% interval]. AUC against random background patches. 'False per true' = false boxes per true box when half the objects are found.

| class | domain | images (with class) | objects | box | logit obj / bg | cos obj / bg | shift obj / bg | scale obj / bg | beats: full | beats: cos | beats: shift+scale | AUC full / cos / shift+scale | false per true |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| small-vehicle | overhead | 284 (149) | 3,116 | 99% | -2.46 / -1.87 | 0.258 / 0.269 | -0.389 / -0.374 | 18.1 / 17.2 | 9% [7, 12] | 6% [4, 9] | 1% [0, 1] | 0.972 / 0.982 / 0.921 | 1.51 |
| small-vehicle | uav | 1,294 (1,209) | 22,368 | 91% | -1.37 / -1.77 | 0.261 / 0.253 | -0.352 / -0.362 | 16.2 / 15.4 | 24% [22, 25] | 11% [10, 12] | 2% [2, 3] | 0.964 / 0.980 / 0.919 | 0.42 |
| large-vehicle | overhead | 284 (92) | 986 | 100% | -3.52 / -1.97 | 0.227 / 0.263 | -0.414 / -0.376 | 18.0 / 16.6 | 6% [3, 10] | 3% [1, 8] | 0% [0, 0] | 0.907 / 0.948 / 0.841 | 3.19 |
| large-vehicle | uav | 1,294 (1,108) | 7,341 | 91% | -1.46 / -1.80 | 0.260 / 0.259 | -0.357 / -0.368 | 16.2 / 15.5 | 28% [26, 30] | 20% [18, 21] | 1% [1, 2] | 0.958 / 0.978 / 0.907 | half never found |

## D2: AP50

| Row | class | overhead | change | drone | change | gap (drone - overhead) |
|---|---|---|---|---|---|---|
| as it is | car | 10.4 [8.3, 12.7] | - | 78.5 [77.4, 79.6] | - | +68.1 [+65.5, +70.3] |
| as it is | bus | 6.7 [4.7, 9.8] | - | 52.7 [48.4, 57.0] | - | +46.0 [+40.5, +51.1] |
| as it is | truck | 8.2 [6.6, 10.1] | - | 39.0 [35.8, 42.4] | - | +30.8 [+27.0, +34.6] |
| as it is | building | 24.9 [23.9, 26.0] | - | 33.8 [30.4, 37.4] | - | +8.9 [+5.2, +12.6] |
| as it is | mean | 12.6 [11.7, 13.7] | - | 51.0 [49.4, 52.7] | - | +38.4 [+36.4, +40.3] |
| as it is, no score floor | car | 10.4 [8.3, 12.7] | +0.0 [+0.0, +0.0] | 78.5 [77.4, 79.6] | +0.0 [-0.0, +0.0] | +68.1 [+65.5, +70.3] |
| as it is, no score floor | bus | 6.7 [4.7, 9.8] | +0.0 [+0.0, +0.0] | 52.7 [48.4, 57.0] | +0.0 [+0.0, +0.0] | +46.0 [+40.5, +51.1] |
| as it is, no score floor | truck | 8.2 [6.7, 10.1] | +0.0 [+0.0, +0.0] | 39.0 [35.8, 42.4] | +0.0 [+0.0, +0.0] | +30.8 [+27.0, +34.6] |
| as it is, no score floor | building | 25.2 [24.1, 26.2] | +0.3 [+0.1, +0.3] | 33.8 [30.4, 37.4] | +0.0 [+0.0, +0.0] | +8.6 [+5.0, +12.3] |
| as it is, no score floor | mean | 12.6 [11.8, 13.7] | +0.1 [+0.0, +0.1] | 51.0 [49.4, 52.7] | +0.0 [-0.0, +0.0] | +38.4 [+36.3, +40.3] |
| rank by text match only | car | 2.2 [1.7, 2.8] | -8.3 [-10.1, -6.6] | 63.8 [62.3, 65.4] | -14.7 [-15.8, -13.7] | +61.7 [+60.0, +63.3] |
| rank by text match only | bus | 2.7 [1.7, 4.4] | -4.0 [-5.8, -2.6] | 50.8 [46.4, 55.8] | -1.9 [-3.2, -0.4] | +48.1 [+43.3, +53.2] |
| rank by text match only | truck | 4.6 [3.6, 6.1] | -3.6 [-4.5, -2.4] | 34.5 [30.9, 38.2] | -4.5 [-5.8, -3.1] | +29.9 [+25.9, +33.7] |
| rank by text match only | building | 15.9 [15.1, 16.8] | -9.3 [-9.9, -8.5] | 16.7 [14.5, 19.7] | -17.1 [-18.9, -15.1] | +0.8 [-1.6, +3.8] |
| rank by text match only | mean | 6.3 [6.0, 7.0] | -6.3 [-7.0, -5.6] | 41.4 [39.8, 43.3] | -9.5 [-10.2, -8.8] | +35.1 [+33.3, +36.8] |
| rank by shift and scale only | car | 3.0 [2.4, 3.7] | -7.5 [-9.1, -5.9] | 20.3 [19.2, 21.4] | -58.2 [-59.3, -57.1] | +17.3 [+16.0, +18.6] |
| rank by shift and scale only | bus | 3.8 [2.6, 5.7] | -2.9 [-4.8, -1.5] | 10.0 [8.6, 11.9] | -42.6 [-46.2, -39.1] | +6.2 [+3.9, +8.3] |
| rank by shift and scale only | truck | 3.2 [2.5, 4.1] | -5.0 [-6.4, -3.8] | 6.2 [5.4, 7.2] | -32.8 [-35.8, -29.9] | +3.0 [+1.9, +4.2] |
| rank by shift and scale only | building | 20.0 [19.1, 20.8] | -5.2 [-5.9, -4.5] | 11.6 [10.6, 13.1] | -22.2 [-25.7, -18.7] | -8.4 [-9.6, -6.6] |
| rank by shift and scale only | mean | 7.5 [7.1, 8.1] | -5.1 [-5.9, -4.6] | 12.0 [11.5, 12.9] | -39.0 [-40.4, -37.4] | +4.5 [+3.8, +5.5] |
| objects get drone-like shift and scale (best case) | car | 39.1 [35.1, 43.9] | +28.7 [+25.9, +32.0] | - | - | +39.4 [+34.4, +43.6] |
| objects get drone-like shift and scale (best case) | bus | 13.5 [9.0, 19.5] | +6.8 [+3.7, +10.5] | - | - | +39.2 [+31.9, +46.2] |
| objects get drone-like shift and scale (best case) | truck | 29.4 [25.8, 32.8] | +21.1 [+18.9, +23.3] | - | - | +9.6 [+4.8, +14.9] |
| objects get drone-like shift and scale (best case) | building | 16.7 [15.9, 17.7] | -8.4 [-8.7, -8.0] | - | - | +17.1 [+13.3, +20.7] |
| objects get drone-like shift and scale (best case) | mean | 24.7 [23.0, 26.9] | +12.0 [+10.9, +13.4] | - | - | +26.3 [+23.6, +28.8] |
| objects and background get drone-like shift and scale | car | 38.4 [34.4, 43.3] | +28.0 [+25.3, +31.3] | - | - | +40.1 [+35.0, +44.2] |
| objects and background get drone-like shift and scale | bus | 10.6 [7.0, 15.5] | +4.0 [+2.0, +6.3] | - | - | +42.0 [+35.6, +48.2] |
| objects and background get drone-like shift and scale | truck | 23.4 [20.2, 26.7] | +15.2 [+13.3, +16.9] | - | - | +15.6 [+11.1, +20.8] |
| objects and background get drone-like shift and scale | building | 10.9 [10.4, 11.7] | -14.2 [-14.7, -13.6] | - | - | +22.9 [+19.2, +26.4] |
| objects and background get drone-like shift and scale | mean | 20.8 [19.4, 22.8] | +8.2 [+7.3, +9.3] | - | - | +30.1 [+27.6, +32.3] |
| objects get drone-like text match | car | 17.3 [14.3, 20.4] | +6.9 [+5.9, +7.9] | - | - | +61.2 [+57.8, +64.3] |
| objects get drone-like text match | bus | 33.7 [28.1, 40.2] | +27.0 [+23.1, +31.1] | - | - | +18.9 [+11.1, +26.2] |
| objects get drone-like text match | truck | 11.0 [9.0, 13.4] | +2.8 [+2.3, +3.5] | - | - | +27.9 [+24.0, +32.1] |
| objects get drone-like text match | building | 26.2 [25.3, 27.4] | +1.1 [+1.0, +1.4] | - | - | +7.5 [+3.8, +11.2] |
| objects get drone-like text match | mean | 22.1 [20.5, 24.1] | +9.4 [+8.4, +10.6] | - | - | +28.9 [+26.3, +31.2] |
| only images containing the class | car | 16.3 [14.0, 19.2] | +5.9 [+4.9, +7.2] | 78.6 [77.4, 79.6] | +0.0 [+0.0, +0.1] | +62.2 [+59.0, +64.8] |
| only images containing the class | bus | 18.0 [13.4, 24.1] | +11.3 [+8.2, +15.2] | 57.3 [53.2, 61.4] | +4.6 [+3.3, +6.0] | +39.3 [+32.1, +45.5] |
| only images containing the class | truck | 10.7 [8.9, 13.0] | +2.5 [+2.0, +3.2] | 41.3 [38.2, 44.6] | +2.3 [+1.8, +3.0] | +30.6 [+26.5, +34.5] |
| only images containing the class | building | 25.9 [24.8, 27.0] | +1.0 [+0.8, +1.2] | 34.9 [31.5, 38.7] | +1.2 [+0.7, +1.7] | +9.1 [+5.3, +13.0] |
| only images containing the class | mean | 17.7 [16.4, 19.7] | +5.2 [+4.3, +6.3] | 53.0 [51.5, 54.7] | +2.0 [+1.7, +2.4] | +35.3 [+32.9, +37.4] |
| oracle: correct boxes ranked first | car | 65.3 [62.4, 69.3] | +54.9 [+52.0, +58.7] | 87.1 [86.1, 88.1] | +8.6 [+7.8, +9.3] | +21.8 [+17.8, +24.8] |
| oracle: correct boxes ranked first | bus | 42.6 [33.7, 51.5] | +35.9 [+27.7, +42.5] | 65.3 [61.4, 69.3] | +12.7 [+10.2, +14.9] | +22.8 [+13.8, +32.7] |
| oracle: correct boxes ranked first | truck | 48.5 [44.6, 52.4] | +40.3 [+37.3, +43.5] | 64.4 [61.4, 67.3] | +25.4 [+23.1, +27.8] | +15.9 [+11.0, +20.8] |
| oracle: correct boxes ranked first | building | 68.3 [66.3, 69.3] | +43.4 [+42.1, +44.4] | 95.0 [93.1, 96.0] | +61.3 [+57.4, +64.3] | +26.7 [+24.8, +28.7] |
| oracle: correct boxes ranked first | mean | 56.2 [53.5, 58.9] | +43.6 [+41.3, +45.6] | 78.0 [76.7, 79.2] | +27.0 [+25.7, +28.1] | +21.8 [+18.8, +24.5] |
| oracle: background boxes removed | car | 28.1 [24.6, 32.4] | +17.7 [+15.6, +20.3] | 82.7 [81.7, 83.7] | +4.2 [+3.8, +4.6] | +54.6 [+50.2, +58.1] |
| oracle: background boxes removed | bus | 12.0 [8.2, 17.5] | +5.3 [+3.4, +7.8] | 55.5 [51.3, 59.7] | +2.9 [+2.1, +3.7] | +43.5 [+36.9, +49.5] |
| oracle: background boxes removed | truck | 16.9 [14.3, 19.5] | +8.6 [+7.4, +9.9] | 45.9 [42.8, 49.2] | +7.0 [+6.0, +8.0] | +29.1 [+24.9, +33.6] |
| oracle: background boxes removed | building | 35.8 [34.5, 37.1] | +10.9 [+10.3, +11.4] | 49.0 [45.8, 52.8] | +15.2 [+13.8, +16.8] | +13.2 [+9.5, +17.1] |
| oracle: background boxes removed | mean | 23.2 [21.8, 25.1] | +10.6 [+9.8, +11.6] | 58.3 [56.7, 60.0] | +7.3 [+6.8, +7.8] | +35.1 [+32.4, +37.4] |
| oracle: names corrected | car | 12.8 [10.6, 15.4] | +2.3 [+1.7, +3.2] | 80.0 [78.9, 81.1] | +1.5 [+1.3, +1.7] | +67.2 [+64.5, +69.6] |
| oracle: names corrected | bus | 35.1 [29.9, 42.5] | +28.4 [+23.2, +35.3] | 76.4 [72.8, 80.1] | +23.7 [+20.7, +27.1] | +41.2 [+33.3, +47.8] |
| oracle: names corrected | truck | 18.2 [15.8, 21.1] | +10.0 [+8.4, +11.9] | 60.0 [57.2, 63.3] | +21.0 [+18.8, +23.4] | +41.8 [+37.7, +46.0] |
| oracle: names corrected | building | 29.6 [28.5, 30.6] | +4.7 [+4.1, +5.2] | 34.3 [30.8, 38.0] | +0.5 [+0.1, +1.1] | +4.7 [+1.0, +8.6] |
| oracle: names corrected | mean | 23.9 [22.4, 26.1] | +11.4 [+10.0, +13.2] | 62.7 [61.2, 64.3] | +11.7 [+10.7, +12.8] | +38.8 [+36.3, +41.0] |
| oracle: names corrected, then ranked first | car | 72.3 [68.3, 75.2] | +61.9 [+58.3, +64.7] | 88.1 [87.1, 89.1] | +9.6 [+8.8, +10.4] | +15.8 [+12.9, +19.8] |
| oracle: names corrected, then ranked first | bus | 85.1 [78.2, 93.1] | +78.5 [+70.2, +86.3] | 86.1 [84.2, 89.1] | +33.5 [+30.1, +37.8] | +1.0 [-6.9, +8.9] |
| oracle: names corrected, then ranked first | truck | 81.2 [79.1, 83.2] | +73.0 [+70.3, +75.2] | 85.1 [83.2, 87.1] | +46.2 [+42.6, +49.0] | +4.0 [+1.0, +7.0] |
| oracle: names corrected, then ranked first | building | 75.2 [73.3, 76.2] | +50.3 [+48.6, +51.1] | 95.0 [94.1, 97.0] | +61.3 [+58.1, +64.9] | +19.8 [+18.8, +22.8] |
| oracle: names corrected, then ranked first | mean | 78.5 [76.0, 80.4] | +65.9 [+63.2, +67.9] | 88.6 [87.6, 89.9] | +37.6 [+36.2, +39.4] | +10.2 [+8.2, +12.9] |

## D2: objects against background

'Box' = share of objects with some patch box at IoU >= 0.5. Medians of those object boxes, and of the strongest background boxes of the class (as many as there are such objects). 'Beats' = share of those objects that score above every background box of their own image, by full score, by text match only, by shift and scale only [95% interval]. AUC against random background patches. 'False per true' = false boxes per true box when half the objects are found.

| class | domain | images (with class) | objects | box | logit obj / bg | cos obj / bg | shift obj / bg | scale obj / bg | beats: full | beats: cos | beats: shift+scale | AUC full / cos / shift+scale | false per true |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| car | overhead | 2,762 (488) | 1,475 | 83% | -2.42 / -0.90 | 0.279 / 0.313 | -0.406 / -0.365 | 18.1 / 16.5 | 13% [10, 15] | 3% [1, 4] | 2% [1, 3] | 0.955 / 0.960 / 0.921 | 20.97 |
| car | uav | 1,294 (1,209) | 22,368 | 91% | -0.97 / -1.60 | 0.287 / 0.268 | -0.352 / -0.366 | 16.2 / 15.4 | 43% [41, 44] | 21% [20, 23] | 2% [2, 3] | 0.966 / 0.985 / 0.919 | 0.07 |
| bus | overhead | 2,762 (277) | 763 | 98% | -3.02 / -1.42 | 0.247 / 0.304 | -0.404 / -0.384 | 18.7 / 16.7 | 18% [14, 25] | 10% [7, 14] | 2% [1, 3] | 0.933 / 0.956 / 0.885 | half never found |
| bus | uav | 1,294 (373) | 1,044 | 89% | -1.17 / -1.51 | 0.286 / 0.275 | -0.360 / -0.368 | 16.6 / 15.3 | 48% [44, 52] | 45% [40, 50] | 1% [1, 2] | 0.965 / 0.990 / 0.900 | 0.35 |
| truck | overhead | 2,762 (765) | 2,101 | 93% | -3.09 / -0.91 | 0.257 / 0.326 | -0.425 / -0.377 | 18.4 / 16.7 | 10% [8, 11] | 7% [5, 8] | 2% [1, 3] | 0.905 / 0.941 / 0.847 | half never found |
| truck | uav | 1,294 (675) | 2,260 | 89% | -1.61 / -1.28 | 0.263 / 0.277 | -0.363 / -0.357 | 16.2 / 15.3 | 30% [27, 33] | 27% [25, 30] | 1% [0, 1] | 0.964 / 0.985 / 0.894 | 1.54 |
| building | overhead | 2,762 (2,078) | 38,658 | 95% | -5.68 / -2.40 | 0.218 / 0.263 | -0.457 / -0.393 | 23.0 / 17.7 | 2% [1, 2] | 1% [1, 1] | 0% [0, 0] | 0.800 / 0.888 / 0.727 | 2.50 |
| building | uav | 1,080 (502) | 915 | 100% | -6.14 / -0.99 | 0.220 / 0.325 | -0.466 / -0.380 | 24.4 / 17.2 | 12% [10, 14] | 12% [10, 14] | 1% [1, 2] | 0.765 / 0.957 / 0.651 | 2.26 |
