# Image-quality control: size, blur and colour matched UAV crops (C3)

P2+P3 (xView vs VisDrone / UAVid). The same UAV crops and overhead size donors as A5. S = shrink to the donor's size (A5); B = Gaussian blur calibrated so median crop sharpness matches the overhead crops; C = per-channel mean / std transferred from the donor crop. Prompt "a photo of a {}".

## Calibration

| Category | overhead sharpness | UAV original | UAV shrunk | sigma chosen | UAV shrunk + blur |
|---|---|---|---|---|---|
| car | 0.642 | 0.315 | 0.511 | 0.0 | 0.511 |
| bus | 0.412 | 0.285 | 0.451 | 0.25 | 0.431 |
| truck | 0.447 | 0.275 | 0.412 | 0.0 | 0.412 |
| building | 0.303 | 0.211 | 0.376 | 0.5 | 0.287 |

sigma 0 means no blur was applied: shrunk UAV cars and trucks are already LESS sharp than overhead ones by this measure, and blur cannot sharpen. So B tests blur for bus and building only. Brackets: 95% image-cluster bootstrap intervals; colour and size donors are not resampled (1000 reps). S+Cu is the placebo (colours of another UAV crop).

## CLIP ViT-B/32

Cosine drift, overhead vs UAV variant:

| Category | original | S | S+B | S+C | S+B+C | S+Cu | S+C minus placebo |
|---|---|---|---|---|---|---|---|
| car | 0.0724 [0.0688, 0.0766] | 0.0233 [0.0222, 0.0246] | 0.0233 [0.0222, 0.0246] | 0.0109 [0.0103, 0.0116] | 0.0109 [0.0103, 0.0116] | 0.0179 [0.0172, 0.0187] | -0.0071 [-0.0078, -0.0064] |
| bus | 0.0517 [0.0479, 0.0564] | 0.0166 [0.0156, 0.0179] | 0.0165 [0.0155, 0.0177] | 0.0168 [0.0156, 0.0182] | 0.0164 [0.0152, 0.0178] | 0.0166 [0.0158, 0.0176] | +0.0002 [-0.0007, 0.0012] |
| truck | 0.0558 [0.0521, 0.0597] | 0.0221 [0.0209, 0.0236] | 0.0221 [0.0209, 0.0236] | 0.0123 [0.0115, 0.0132] | 0.0123 [0.0115, 0.0132] | 0.0164 [0.0158, 0.0171] | -0.0041 [-0.0052, -0.0030] |
| building | 0.1471 [0.1386, 0.1564] | 0.0511 [0.0484, 0.0542] | 0.0479 [0.0461, 0.0502] | 0.0473 [0.0453, 0.0497] | 0.0437 [0.0422, 0.0456] | 0.0461 [0.0441, 0.0484] | +0.0012 [-0.0013, 0.0038] |

Zero-shot crop classification, balanced accuracy (overhead crops: 32.6%):

| | original | S | S+B | S+C | S+B+C | S+Cu |
|---|---|---|---|---|---|---|
| balanced accuracy % | 61.5 [60.4, 62.6] | 47.7 [46.7, 48.8] | 45.8 [44.7, 46.9] | 43.8 [42.8, 44.9] | 41.2 [40.2, 42.2] | 44.3 [43.3, 45.4] |
| share of the gap closed % | - | 48 [44, 51] | 54 [51, 58] | 61 [57, 65] | 70 [66, 74] | 59 [56, 63] |

Overhead colours beyond the placebo (S+Cu minus S+C): +0.5 points [-0.6, 1.5]. Blur beyond shrinking (S minus S+B): +2.0 points [1.5, 2.5].

Zero-shot crop classification, plain accuracy (overhead crops: 35.2%):

| | original | S | S+B | S+C | S+B+C | S+Cu |
|---|---|---|---|---|---|---|
| plain accuracy % | 59.1 [57.7, 60.7] | 46.3 [44.9, 47.6] | 45.1 [43.8, 46.5] | 43.5 [42.1, 44.9] | 41.7 [40.4, 43.1] | 43.1 [41.7, 44.5] |
| share of the gap closed % | - | 54 [48, 60] | 58 [52, 66] | 65 [58, 74] | 73 [65, 82] | 67 [60, 76] |

Overhead colours beyond the placebo (S+Cu minus S+C): -0.4 points [-1.5, 0.7]. Blur beyond shrinking (S minus S+B): +1.1 points [0.7, 1.6].

| | overhead | original | S | S+B | S+C | S+B+C | S+Cu |
|---|---|---|---|---|---|---|---|
| share labelled 'building' | 9% | 19% | 14% | 12% | 13% | 11% | 13% |

## RemoteCLIP ViT-L/14

Cosine drift, overhead vs UAV variant:

| Category | original | S | S+B | S+C | S+B+C | S+Cu | S+C minus placebo |
|---|---|---|---|---|---|---|---|
| car | 0.0487 [0.0456, 0.0520] | 0.0182 [0.0173, 0.0194] | 0.0182 [0.0173, 0.0194] | 0.0076 [0.0071, 0.0084] | 0.0076 [0.0071, 0.0084] | 0.0142 [0.0136, 0.0149] | -0.0066 [-0.0070, -0.0061] |
| bus | 0.0390 [0.0361, 0.0422] | 0.0179 [0.0169, 0.0190] | 0.0181 [0.0172, 0.0192] | 0.0094 [0.0088, 0.0102] | 0.0100 [0.0094, 0.0109] | 0.0136 [0.0129, 0.0144] | -0.0042 [-0.0046, -0.0037] |
| truck | 0.0350 [0.0328, 0.0373] | 0.0178 [0.0171, 0.0187] | 0.0178 [0.0171, 0.0187] | 0.0059 [0.0056, 0.0064] | 0.0059 [0.0056, 0.0064] | 0.0145 [0.0139, 0.0151] | -0.0085 [-0.0091, -0.0080] |
| building | 0.0691 [0.0652, 0.0738] | 0.0435 [0.0418, 0.0458] | 0.0472 [0.0455, 0.0494] | 0.0272 [0.0258, 0.0289] | 0.0332 [0.0317, 0.0350] | 0.0368 [0.0352, 0.0387] | -0.0096 [-0.0105, -0.0087] |

Zero-shot crop classification, balanced accuracy (overhead crops: 28.9%):

| | original | S | S+B | S+C | S+B+C | S+Cu |
|---|---|---|---|---|---|---|
| balanced accuracy % | 52.7 [51.6, 53.8] | 45.2 [44.3, 46.1] | 45.3 [44.5, 46.3] | 37.0 [36.2, 37.8] | 37.1 [36.4, 37.9] | 38.8 [38.0, 39.6] |
| share of the gap closed % | - | 32 [28, 35] | 31 [28, 34] | 66 [63, 69] | 65 [62, 68] | 59 [56, 62] |

Overhead colours beyond the placebo (S+Cu minus S+C): +1.8 points [1.1, 2.4]. Blur beyond shrinking (S minus S+B): -0.1 points [-0.4, 0.1].

Zero-shot crop classification, plain accuracy (overhead crops: 31.1%):

| | original | S | S+B | S+C | S+B+C | S+Cu |
|---|---|---|---|---|---|---|
| plain accuracy % | 48.6 [46.7, 50.1] | 39.7 [37.8, 41.4] | 39.7 [37.8, 41.5] | 30.2 [28.2, 32.1] | 30.4 [28.3, 32.2] | 32.3 [30.4, 34.1] |
| share of the gap closed % | - | 51 [44, 59] | 51 [44, 59] | 105 [93, 120] | 104 [92, 119] | 93 [83, 106] |

Overhead colours beyond the placebo (S+Cu minus S+C): +2.0 points [1.3, 2.7]. Blur beyond shrinking (S minus S+B): -0.0 points [-0.3, 0.2].

| | overhead | original | S | S+B | S+C | S+B+C | S+Cu |
|---|---|---|---|---|---|---|---|
| share labelled 'building' | 93% | 53% | 62% | 63% | 81% | 81% | 77% |

## CLIP ViT-L/14

Cosine drift, overhead vs UAV variant:

| Category | original | S | S+B | S+C | S+B+C | S+Cu | S+C minus placebo |
|---|---|---|---|---|---|---|---|
| car | 0.0803 [0.0762, 0.0846] | 0.0365 [0.0350, 0.0381] | 0.0365 [0.0350, 0.0381] | 0.0261 [0.0251, 0.0275] | 0.0261 [0.0251, 0.0275] | 0.0328 [0.0317, 0.0342] | -0.0067 [-0.0075, -0.0059] |
| bus | 0.0587 [0.0546, 0.0631] | 0.0253 [0.0238, 0.0273] | 0.0266 [0.0251, 0.0286] | 0.0229 [0.0216, 0.0245] | 0.0236 [0.0223, 0.0253] | 0.0247 [0.0234, 0.0262] | -0.0018 [-0.0027, -0.0009] |
| truck | 0.0561 [0.0526, 0.0599] | 0.0256 [0.0242, 0.0272] | 0.0256 [0.0242, 0.0272] | 0.0173 [0.0162, 0.0185] | 0.0173 [0.0162, 0.0185] | 0.0221 [0.0211, 0.0232] | -0.0048 [-0.0058, -0.0038] |
| building | 0.1551 [0.1479, 0.1626] | 0.0700 [0.0666, 0.0739] | 0.0713 [0.0683, 0.0748] | 0.0543 [0.0521, 0.0569] | 0.0550 [0.0531, 0.0573] | 0.0599 [0.0573, 0.0629] | -0.0056 [-0.0078, -0.0032] |

Zero-shot crop classification, balanced accuracy (overhead crops: 34.5%):

| | original | S | S+B | S+C | S+B+C | S+Cu |
|---|---|---|---|---|---|---|
| balanced accuracy % | 73.6 [72.6, 74.6] | 63.4 [62.2, 64.4] | 62.7 [61.6, 63.8] | 55.6 [54.4, 56.6] | 54.6 [53.4, 55.6] | 59.5 [58.3, 60.5] |
| share of the gap closed % | - | 26 [24, 29] | 28 [25, 31] | 46 [44, 49] | 49 [46, 52] | 36 [34, 39] |

Overhead colours beyond the placebo (S+Cu minus S+C): +3.9 points [2.8, 5.0]. Blur beyond shrinking (S minus S+B): +0.6 points [0.2, 1.1].

Zero-shot crop classification, plain accuracy (overhead crops: 36.2%):

| | original | S | S+B | S+C | S+B+C | S+Cu |
|---|---|---|---|---|---|---|
| plain accuracy % | 71.5 [70.4, 72.7] | 61.3 [60.0, 62.5] | 60.9 [59.6, 62.1] | 54.8 [53.5, 56.1] | 54.2 [52.9, 55.5] | 57.5 [56.2, 58.7] |
| share of the gap closed % | - | 29 [26, 32] | 30 [27, 33] | 47 [44, 51] | 49 [45, 53] | 40 [37, 43] |

Overhead colours beyond the placebo (S+Cu minus S+C): +2.7 points [1.5, 3.8]. Blur beyond shrinking (S minus S+B): +0.4 points [0.0, 0.7].

| | overhead | original | S | S+B | S+C | S+B+C | S+Cu |
|---|---|---|---|---|---|---|---|
| share labelled 'building' | 8% | 21% | 18% | 17% | 13% | 13% | 16% |
