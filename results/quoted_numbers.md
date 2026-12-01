# Numbers quoted in PROJECT_EXPLAINED.md

Written by `python -m scripts.audit.quoted_numbers`; the docstring there says where each block is used.

## size_filter

```json
{
 "DOTA large-vehicle": {
  "boxes": 16969,
  "kept": 15212,
  "percent": 89.6
 },
 "DOTA small-vehicle": {
  "boxes": 26126,
  "kept": 22909,
  "percent": 87.7
 },
 "VisDrone bus": {
  "boxes": 5926,
  "kept": 5233,
  "percent": 88.3
 },
 "VisDrone car": {
  "boxes": 144867,
  "kept": 109567,
  "percent": 75.6
 },
 "VisDrone truck": {
  "boxes": 12875,
  "kept": 11297,
  "percent": 87.7
 },
 "VisDrone van": {
  "boxes": 24956,
  "kept": 20534,
  "percent": 82.3
 },
 "xView train building": {
  "boxes": 422507,
  "kept": 391248,
  "percent": 92.6,
  "median_short_side_px": 33.0
 },
 "xView train bus": {
  "boxes": 8374,
  "kept": 3455,
  "percent": 41.3,
  "median_short_side_px": 14.0
 },
 "xView train car": {
  "boxes": 281129,
  "kept": 13837,
  "percent": 4.9,
  "median_short_side_px": 10.0
 },
 "xView train truck": {
  "boxes": 39678,
  "kept": 18782,
  "percent": 47.3,
  "median_short_side_px": 15.0
 },
 "xView validation building": {
  "boxes": 41782,
  "kept": 38658,
  "percent": 92.5,
  "median_short_side_px": 36.0
 },
 "xView validation bus": {
  "boxes": 1426,
  "kept": 763,
  "percent": 53.5,
  "median_short_side_px": 16.0
 },
 "xView validation car": {
  "boxes": 38304,
  "kept": 1475,
  "percent": 3.9,
  "median_short_side_px": 10.0
 },
 "xView validation truck": {
  "boxes": 4046,
  "kept": 2101,
  "percent": 51.9,
  "median_short_side_px": 16.0
 }
}
```

## input_size

```json
{
 "dota_tiles": {
  "large-vehicle": {
   "boxes": 986,
   "median_short_px": 36.0,
   "median_short_px_in_owlv2_input": 34.7
  },
  "small-vehicle": {
   "boxes": 3116,
   "median_short_px": 29.0,
   "median_short_px_in_owlv2_input": 27.2
  }
 },
 "xview_val": {
  "truck": {
   "boxes": 2101,
   "median_short_px": 21.0,
   "median_short_px_in_owlv2_input": 39.4
  },
  "building": {
   "boxes": 38658,
   "median_short_px": 38.0,
   "median_short_px_in_owlv2_input": 71.2
  },
  "bus": {
   "boxes": 763,
   "median_short_px": 19.0,
   "median_short_px_in_owlv2_input": 35.6
  },
  "car": {
   "boxes": 1475,
   "median_short_px": 17.0,
   "median_short_px_in_owlv2_input": 31.9
  }
 },
 "visdrone_ho_D1": {
  "small-vehicle": {
   "boxes": 22368,
   "median_short_px": 33.0,
   "median_short_px_in_owlv2_input": 20.5
  },
  "large-vehicle": {
   "boxes": 7341,
   "median_short_px": 37.0,
   "median_short_px_in_owlv2_input": 23.3
  }
 },
 "visdrone_ho_D2": {
  "car": {
   "boxes": 22368,
   "median_short_px": 33.0,
   "median_short_px_in_owlv2_input": 20.5
  },
  "truck": {
   "boxes": 2260,
   "median_short_px": 39.0,
   "median_short_px_in_owlv2_input": 25.0
  },
  "bus": {
   "boxes": 1044,
   "median_short_px": 42.0,
   "median_short_px_in_owlv2_input": 28.8
  }
 },
 "uavid_tv": {
  "building": {
   "boxes": 915,
   "median_short_px": 71.0,
   "median_short_px_in_owlv2_input": 142.0
  },
  "car": {
   "boxes": 364,
   "median_short_px": 35.0,
   "median_short_px_in_owlv2_input": 70.0
  }
 }
}
```

## visdrone_overlap

```json
{
 "train_images": 5177,
 "held_out_images": 1294,
 "held_out_sharing_a_group_with_training": 1284
}
```

## splits

```json
{
 "dota_benchmark_scenes": 80,
 "dota_other_scenes_with_vehicles": 504,
 "boxes_in_those": {
  "large-vehicle": 15725,
  "small-vehicle": 22431
 }
}
```

## old_vs_new

```json
{
 "p1_dota clip": {
  "shared_crops": 158,
  "min_cosine": 1.0,
  "median_cosine": 1.0
 },
 "p1_dota remoteclip": {
  "shared_crops": 158,
  "min_cosine": 1.0,
  "median_cosine": 1.0
 },
 "p1_dota finetuned": {
  "shared_crops": 158,
  "min_cosine": 1.0,
  "median_cosine": 1.0
 },
 "p1_visdrone_heldout clip": {
  "shared_crops": 340,
  "min_cosine": 0.885595,
  "median_cosine": 0.993411
 },
 "p1_visdrone_heldout remoteclip": {
  "shared_crops": 340,
  "min_cosine": 0.949576,
  "median_cosine": 0.995435
 },
 "p1_visdrone_heldout finetuned": {
  "shared_crops": 288,
  "min_cosine": 0.978814,
  "median_cosine": 0.998974
 },
 "p2_xview clip": {
  "shared_crops": 507,
  "min_cosine": 0.965812,
  "median_cosine": 0.996675
 },
 "p2_xview remoteclip": {
  "shared_crops": 507,
  "min_cosine": 0.970542,
  "median_cosine": 0.996623
 },
 "p2_visdrone clip": {
  "shared_crops": 654,
  "min_cosine": 0.883326,
  "median_cosine": 0.99324
 },
 "p2_visdrone remoteclip": {
  "shared_crops": 654,
  "min_cosine": 0.906302,
  "median_cosine": 0.995094
 },
 "p3_uavid_building clip": {
  "shared_crops": 300,
  "min_cosine": 1.0,
  "median_cosine": 1.0
 },
 "p3_uavid_building remoteclip": {
  "shared_crops": 300,
  "min_cosine": 1.0,
  "median_cosine": 1.0
 }
}
```

## balanced_accuracy

```json
{
 "P1 clip": {
  "overhead": 50.8,
  "uav": 54.8
 },
 "P1 remoteclip": {
  "overhead": 63.1,
  "uav": 68.0
 },
 "P1 finetuned": {
  "overhead": 83.6,
  "uav": 83.0
 },
 "P2+P3 clip": {
  "overhead": 32.6,
  "uav": 61.8
 },
 "P2+P3 remoteclip": {
  "overhead": 28.9,
  "uav": 53.3
 }
}
```

## detector_ratio

```json
{
 "owlv2": {
  "small-vehicle": 1.6,
  "large-vehicle": 1.3,
  "car": 7.6,
  "bus": 8.1,
  "truck": 4.8,
  "building": 1.8
 },
 "gdino": {
  "small-vehicle": 3.0,
  "large-vehicle": 16.6,
  "car": 13.1,
  "bus": 28.1,
  "truck": 27.6,
  "building": 3.3
 }
}
```

## unique_objects

```json
{
 "rows": 28000,
 "different_boxes": 20209
}
```

## quality_gap

```json
{
 "clip": {
  "bal": {
   "S": 48,
   "S+B": 54,
   "S+C": 61,
   "S+B+C": 70,
   "S+Cu": 59
  },
  "acc": {
   "S": 54,
   "S+B": 58,
   "S+C": 65,
   "S+B+C": 73,
   "S+Cu": 67
  }
 },
 "remoteclip": {
  "bal": {
   "S": 32,
   "S+B": 31,
   "S+C": 66,
   "S+B+C": 65,
   "S+Cu": 59
  },
  "acc": {
   "S": 51,
   "S+B": 51,
   "S+C": 105,
   "S+B+C": 104,
   "S+Cu": 93
  }
 },
 "clip_l14": {
  "bal": {
   "S": 26,
   "S+B": 28,
   "S+C": 46,
   "S+B+C": 49,
   "S+Cu": 36
  },
  "acc": {
   "S": 29,
   "S+B": 30,
   "S+C": 47,
   "S+B+C": 49,
   "S+Cu": 40
  }
 }
}
```
