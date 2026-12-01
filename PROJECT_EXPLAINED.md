# The Capstone Project, Explained

**Semantic drift of vision-language embeddings between overhead and drone imagery**
Capstone CPG No. 141, Thapar Institute of Engineering and Technology · Mentor: Dr. Geeta Kasana
Team: Anoop Singh Sachdev · Arnav Gupta · Kabir Oberoi · Khushpreet Kaur · Siddhant Saxena

This is a plain-English reference for the final presentation, for revision, and for anyone joining the work. It covers what the project asks, every concept it uses, everything we did in the order we did it, every mistake we found and fixed, every result, and what we can and cannot claim.

Numbers come from the result files in `results/`. Where the paper submitted to RAIT 2027 words something differently, the paper's wording wins for the paper, but the numbers here are the same ones.

*Last updated: 1 December 2026, second version (adds Section 6.19). All planned steps are done. **Do not use older copies**, including the first 1 December version. Start with Section 0.*

---

## Contents

0. [Read this first: what is ready, what is not](#0-read-this-first-what-is-ready-what-is-not)
1. [The project in one minute](#1-the-project-in-one-minute)
2. [The ideas you need, explained simply](#2-the-ideas-you-need-explained-simply)
3. [The datasets](#3-the-datasets)
4. [The three models](#4-the-three-models)
5. [The story, step by step](#5-the-story-step-by-step)
6. [The results, explained](#6-the-results-explained)
7. [What we can and cannot claim](#7-what-we-can-and-cannot-claim)
8. [Mistakes we caught and fixed](#8-mistakes-we-caught-and-fixed)
9. [Limitations and threats to validity](#9-limitations-and-threats-to-validity)
10. [Conclusion and future work](#10-conclusion-and-future-work)
11. [Questions an examiner might ask](#11-questions-an-examiner-might-ask)
12. [Where everything lives](#12-where-everything-lives)
13. [Timeline of changes](#13-timeline-of-changes)
14. [Prompt for writing the report](#14-prompt-for-writing-the-report)

---

## 0. Read this first: what is ready, what is not

**Everything is now ready to write up.** All planned steps (0, 2, 3 and 5) are done, plus a check of objects against background (6.19). Zooming in (step 1) and viewing angle (step 4, UAVDT) were not done: write them as future work.

### 0.1 Ready to write

| Topic | What you can say | Where |
|---|---|---|
| Background, datasets, models, method | Everything in Sections 2–4 | 2–4 |
| The submitted paper | All its results, as printed in the paper | 6.1–6.7 |
| Larger samples (A1–A3) | Every qualitative claim we re-tested held with up to 5,000 crops per category and domain, and in at least 19 of 20 random samples | 6.8 |
| Same-platform baseline (A4) | For CLIP B/32 and RemoteCLIP, DOTA–VisDrone drift is no larger than the drift between two overhead datasets; xView–drone drift is larger | 6.9 |
| Shrinking test (A5) | Shrinking drone crops removes 60–68% of CLIP's xView drift, and 26–54% of the accuracy gap | 6.9 |
| Prompt test on crops (A5) | RemoteCLIP's overhead accuracy depends strongly on the wording | 6.10 |
| Detectors (B1–B3) | Lower AP50 overhead in all six categories (OWLv2 large-vehicle: intervals overlap). **Give cars at both 16 px and 8 px.** For OWLv2 on DOTA, also give the result on images that contain the class (6.19) | 6.11, 6.19 |
| SAM pipeline (B4) | SAM covers a similar share of objects in every set; on xView, few survive naming | 6.11 |
| OWLv2 boxes; drift vs loss (B5) | A well-overlapping candidate box exists for 88–100% of overhead objects; no drift–loss correlation is significant | 6.12 |
| Object-level test (C1) | Text alignment goes with detection on drone images, and only in some cases overhead | 6.13 |
| CLIP ViT-L/14 (C2) | The numbers only, not a cause | 6.14 |
| Blur and colour test (C3) | After shrinking, overhead-specific colour and blur account for 0 to 4 points of accuracy | 6.15 |
| **Better wording (Step 2)** | Everyday words raise DOTA–VisDrone AP50 a lot, on both platforms; no gain on xView; satellite wording does not help detectors | 6.16 |
| **Why OWLv2 scores overhead boxes low (Step 3)** | For small-vehicle, car and truck, mostly the part of the score that does not use the words. This alone does not explain the AP50; write it together with 6.19 | 6.17 |
| **Trained adapter (Step 3)** | Raises overhead AP50 clearly on DOTA, partly on xView; lowers it on drone images | 6.18 |
| **Objects against background (new)** | OWLv2 has the right boxes overhead; it ranks them below false alarms. OWLv2's DOTA gap mostly comes from images without vehicles; the xView gap and Grounding DINO's gap do not | 6.19 |
| Conclusion | Section 10 | 10 |

### 0.2 What changed since the pack of 30 November

| If you already wrote... | Change it |
|---|---|
| "xView cars: 10 vs 79" | Add the 8 px result: 33 vs 70 (OWLv2), 24 vs 69 (Grounding DINO) |
| C1 or C3 as pending | Both are ready: 6.13 and 6.15. C1's result changed |
| "[PENDING: Step 2 / Step 3 results]" | 6.16, 6.17 and 6.18 |
| "OWLv2 doesn't match overhead objects to the words" | Mostly not the cause (6.17). Say "gives a low final score" |
| "[PENDING: conclusion]" | Section 10 |

**Also changed since the first 1 December version (the pack without "v2" in its name):**

| If you already wrote... | Change it |
|---|---|
| "OWLv2 isn't confident, and that is why overhead AP50 is low" | Low scores alone don't lower AP50; ranking against false alarms does. Use 6.19 |
| "A word-independent part of the score goes with much of the detection gap" | Use the per-class results in 6.19 |
| "Detectors are worse overhead in every category" | True on all images. For OWLv2 on DOTA, the gap is no longer clear on images that contain the class (6.19) |
| The old conclusion (Section 10.1, points 3–5) | Updated |
| "Adapter: DOTA 42 → 63" | Still correct. Add: on images that contain the class, 53 → 67 (6.19) |

### 0.3 Do not write

- "Low confidence causes the low overhead AP50" (6.19).
- "OWLv2 is much worse on DOTA than on drone images" without the result on images that contain the class.
- "Giving overhead objects drone-like scores would raise AP50 to ..." as if it were achievable: that test uses the labels (6.19).
- "10 vs 79" for xView cars without the 8 px result (33 vs 70).
- "2–10 times worse" for detectors. Use the AP50 tables.
- "28,000 objects" (20,209 different boxes over two tasks), or any C1 number from before 30 November.
- "Blur explains nothing" or "a third to a half of the gap remains".
- "The remaining gap must be viewing angle or scene context", or "altitude causes the drift".
- "Satellite training explains RemoteCLIP's lower drift", or "its advantage appears only on datasets it trained on".
- "Detectors fail overhead because objects are too small in the model's input". For OWLv2 they are not (6.11).
- "We closed the gap" or "the adapter beats drone performance". It is trained on overhead labels and lowers drone AP50 (6.18).
- "xView cars" without saying that only large boxes were kept at 16 px (Section 9).

### 0.4 Related work to read before the literature survey

Check each paper yourself before citing it; we read these only in part.

| Paper | Why it matters | In our paper's references? |
|---|---|---|
| [Do Open-Vocabulary Detectors Transfer to Aerial Imagery?](https://arxiv.org/abs/2601.22164) (2026) | Closest benchmark: five detectors, including OWLv2 and Grounding DINO, on data that includes DOTA and xView. It reports that synonyms and "aerial view of" wording *lowered* Grounding DINO's F1. Our everyday wording helped on DOTA: explain that the setups differ (80 categories and F1 there; a few classes and AP50 here, and everyday words added to awkward labels). Both studies found that aerial wording doesn't help Grounding DINO | Yes, [2] |
| [Cross-View Open-Vocabulary Object Detection in Aerial Imagery](https://arxiv.org/abs/2510.03858) (2025) | A trained method for the ground-to-aerial gap, tested on DOTA and VisDrone among others | Yes, [3] |
| LAE-DINO, "Locate anything on Earth" (AAAI 2025) | A detector trained for overhead images | Yes, [4] |
| [FLAME](https://arxiv.org/abs/2510.17670) (2025) | Adapts a remote-sensing OWL-ViT v2 with about 30 examples. Different setup: don't compare its numbers with our adapter | No, add it |
| [UAVBench and UAVIT-1M](https://arxiv.org/abs/2603.14336) (2026) | Measures a satellite–drone gap for whole images; ours is per category | No, add it |

---

## 1. The project in one minute

Modern AI models such as CLIP can look at a picture and match it to a word, like "car", without ever having been trained on that exact kind of picture. This is what makes **open-vocabulary object detection** possible: you can ask a detector to find "fire trucks" or "solar panels" even if nobody labelled those for it.

That ability rests on one assumption: the model's internal idea of "car" stays the same whatever the picture looks like. Aerial imagery tests that assumption hard.

- A car seen from a **satellite or high aircraft** is a tiny, mostly straight-down rectangle, often only 10 to 30 pixels across.
- A car seen from a **low-flying drone** is larger, sharper and often seen at an angle, with windows and wheels visible.

**Our question:** when the same model looks at cars (or buses, trucks, buildings) from these two kinds of platform, does it place them in the same region of its internal "meaning space"? Or does the category's position move? We call that movement **drift**.

**What we found, in four sentences:**

1. The model's idea of each category moves a lot between overhead and drone images, for all six categories and all three models we tested. The movement is far larger than chance could produce.
2. For four categories, a car's overhead version sits further from its drone version than a car sits from a bus. The move is bigger than the average gap between different categories.
3. A remote-sensing model (RemoteCLIP) moves less in raw distance, but once you account for how tightly it bunches its examples, it is better only for small vehicles and buildings.
4. When we asked the models to name the objects, both did much worse on overhead crops (about 25–27 points lower accuracy). The model with less drift did *not* recognise objects better, so **less drift does not automatically mean better recognition**.

**What we added after the paper (November):**

5. The qualitative findings held when re-tested with up to 5,000 crops per category instead of 300, and in at least 19 of 20 repeated samples.
6. Real open-vocabulary detectors (OWLv2, Grounding DINO) score lower overhead in all six categories. OWLv2 usually has a well-placed candidate box for an overhead object, but ranks it below false alarms. On DOTA, most of OWLv2's gap comes from images that contain no vehicles (6.19).
7. Two results limit what can be blamed on the platform:
   - For CLIP and RemoteCLIP, DOTA-vs-VisDrone drift is no bigger than the drift between two overhead datasets.
   - In the xView comparisons, much of the drift goes away when drone crops are shrunk to overhead size.
8. Two attempts to improve overhead detection: everyday wording helps where the dataset's labels are unusual phrases, on both platforms; a small adapter trained on overhead images raises DOTA AP50 from 42 to 63, but lowers drone AP50, so it only suits images known to be overhead.

---

## 2. The ideas you need, explained simply

### 2.1 Embedding: a picture turned into a list of numbers

A model like CLIP turns any image into a list of numbers, for example 512 numbers for CLIP ViT-B/32 and 768 for RemoteCLIP. That list is called an **embedding**. Think of it as the image's position on a huge map with 512 directions instead of two.

> **Analogy:** a library where every book is shelved by its meaning, not its title. Books about similar things end up on nearby shelves. An embedding is the shelf address of a picture.

The key property is that **pictures with similar meaning get nearby addresses**. Two photos of cars sit close together, and a photo of a car sits further from a photo of a building.

CLIP also turns **text** into an address on the same map. The words "a photo of a car" land near photos of cars. That is how CLIP can name things it was never specifically trained on: it checks which text address is closest to the image's address.

We always **normalise** embeddings to length 1. Every address then lies on the surface of a sphere, and only the direction matters.

### 2.2 Open-vocabulary detection

A normal detector is trained on a fixed list of labels and can only ever find those. An **open-vocabulary detector** uses a model like CLIP to name each detected object by comparing it with any text you give it. It has two jobs:

1. **Find** where objects are (draw boxes).
2. **Name** what each box contains, using the image–text comparison.

Our work looks at the foundations of job 2. If the model's idea of "car" moves between platforms, the naming step may fail.

### 2.3 Ground-truth crops

Datasets come with **ground truth**: boxes drawn by humans around every object, each with its correct label. A **ground-truth crop** is the small image cut out from inside one of those boxes.

For the drift and naming experiments we use ground-truth crops, never a detector's guesses (the detector experiments are in Section 6.11). That way, any difference we measure is about how the model *sees* the object, not about whether a detector found it correctly.

> **Analogy:** testing whether someone can identify birds. Instead of walking them through a forest (detection), we hand them tightly cropped photos of birds and ask them to name each one. It is an easier test, but it isolates the naming skill.

### 2.4 Centroid: the "average address" of a category

Take the 300 overhead car crops, embed them all, and average their addresses. The result is the **centroid**, the centre of the overhead-car cloud. Do the same for 300 drone car crops and you get the drone-car centroid.

> **Analogy:** the average location of everyone in a city who supports one football team. You can compute it for two cities and compare.

### 2.5 Drift: how far the centroid moves

**Drift** is the distance between the overhead centroid and the drone centroid of the *same* category, measured with the *same* model. We report it two ways:

- **L2 distance:** the straight-line distance between the two centroids.
- **Cosine distance:** how different their directions are (0 means identical direction). It is smaller in absolute value, but it tells the same story.

**Important rule:** both domains must be embedded by **the same model**. Comparing addresses from two different models is like comparing a street address in Delhi with one in London as if they were on the same map. They are not. (We found and fixed exactly this mistake; see Section 8.)

### 2.6 Spread, radius and the drift ratio

Some models bunch all examples of a category tightly together; others scatter them. A tightly bunching model will show smaller distances for everything, drift included, simply because its whole map is more compact.

- The **radius** of a category in one domain is the average distance from its examples to their centroid: how spread out the cloud is.
- The **drift ratio** is drift divided by the average radius of the two domains.

> **Analogy:** two cities, one drawn on a small map and one on a large map. A 2 cm gap on the small map may be a bigger real distance than a 3 cm gap on the large one. The drift ratio rescales each model by its own spread, so the comparison is fair.

A ratio near 1 means the cloud moved by about as much as the cloud is wide.

### 2.7 Between-category spacing: the yardstick (Y_c)

How big is "big" drift? We compare it with the distance between *different* categories in the same domain: how far "car" sits from "bus", "truck" and "building".

**Y_c** = (cross-domain drift of a category) ÷ (average distance between different categories).

If Y_c is above 1, the overhead car has moved further from the drone car than "car" sits from a *different category*. In other words, the platform change matters more to the model than the object's identity does.

> **Analogy:** if your accent changed so much between two cities that you sounded more different from yourself than two different people normally sound from each other, that would be a big change.

### 2.8 Permutation test: "could this be luck?"

Any two random samples have slightly different averages, so a non-zero drift on its own proves nothing. The **permutation test** checks whether the drift is bigger than chance would produce:

1. Pool all images from both domains.
2. Randomly reassign whole images to "overhead" and "drone", keeping the original counts.
3. Recompute the drift. Because the labels are now random, any drift here is pure chance.
4. Repeat 2,000 times.

If the real drift is larger than all 2,000 chance drifts, the chance of getting it by luck is below 1 in 2,000 (p < 0.001).

We shuffle **whole images**, not single crops, because crops from the same image are related: they share lighting, the camera and the scene.

> **Analogy:** to test whether a coin is biased, you compare its results with thousands of results from a fair coin. If it beats every fair-coin run, luck is a poor explanation.

### 2.9 Bootstrap: "how wobbly is this number?"

The **bootstrap** gives error bars (95% confidence intervals):

1. Draw a new pretend sample by picking *source images* at random, with replacement, from the real ones.
2. Recompute the number.
3. Repeat 2,000 times. The middle 95% of the results is the interval.

We used the *same* random draw for every model, so the differences between models are compared fairly ("paired"). We also redid it by grouping drone images into videos or file-name groups, to check that related frames don't make us overconfident. The conclusions did not change.

### 2.10 Zero-shot crop classification

For each crop, we give the model a few candidate labels, written as "a photo of a car", "a photo of a bus", and so on. The crop gets the label whose text address is closest to its image address. Nothing is trained: this is **zero-shot**.

**Accuracy** is the share of crops named correctly. **Recall** for a category is the share of that category's crops named correctly.

### 2.11 Text alignment: A_c and the margin Δm_c

These connect drift to the text side:

- **a_c**: how close a category's centroid is to its own text, for example how close the overhead-car centroid is to "a photo of a car".
- **A_c**: how much that closeness changes between overhead and drone.
- **Margin m_c**: how much closer the centroid is to the *correct* text than to the best *wrong* text. A positive margin means the average example would be named correctly.
- **Δm_c**: overhead margin minus drone margin. Negative means the correct label is harder to pick on overhead images.

> **Analogy:** in a quiz, the margin is how far ahead the right answer is of the most tempting wrong answer. A shrinking margin means the question has become more confusing.

---

## 3. The datasets

| Dataset | Platform | What we used | Why |
|---|---|---|---|
| **DOTA** | Overhead (Google Earth imagery) | 469 images (first training archive); small-vehicle and large-vehicle | Standard overhead benchmark. Only two vehicle classes overlap with drones. |
| **VisDrone** | Drone | 6,471 training images; car, van, bus, truck | Standard drone benchmark, rich vehicle labels |
| **xView** | Overhead (satellite) | First 5,000 training chips streamed from Hugging Face (500 for buildings); car, bus, truck, building | Fine-grained vehicle labels, so we could go beyond DOTA's two classes. Streamed, so no 20 GB download. |
| **UAVid** | Drone | Train and validation images; building only | VisDrone has no building class. UAVid gives pixel masks, so we built boxes from the coloured regions. |

**Three comparisons** were measured:

- **P1:** DOTA vs VisDrone, for small-vehicle and large-vehicle, with three models.
- **P2:** xView vs VisDrone, for car, bus and truck, with two models.
- **P3:** xView vs UAVid, for building, with two models.

**Sizes of what we used.** Every crop must be at least 16 pixels on both sides. That rule removes very different amounts from each dataset:

| Dataset | Share of boxes kept by the 16 px rule |
|---|---|
| DOTA | small-vehicle 88%, large-vehicle 90% |
| VisDrone | car 76%, van 82%, truck 88%, bus 88% |
| xView (train) | **car 4.9%**, bus 41%, truck 47%, building 93% |

So our xView cars are an unusual subset: the few with large boxes. The typical xView car box is 10 px on its short side. This applies to the paper and to all November results (Section 9).

The UAVid copy we use has 960×540 images, smaller than the original dataset.

**Sampling (paper):** 300 crops per category per domain, random seed 42. For P1, VisDrone was first split 80/20 by image (seed 1234), and all three models were evaluated only on the held-out 20%.

**Label mapping (P1):**
- VisDrone car → small-vehicle.
- VisDrone van, truck and bus → large-vehicle.
- Bicycle is deliberately *not* used (see Section 8).

**Why van is missing from P2:** xView's closest class, Pickup Truck, gave only 25 crops in 5,000 images, below our 30-sample minimum.

---

## 4. The three models

| Model | What it is | Analogy |
|---|---|---|
| **CLIP ViT-B/32** (OpenAI) | General-purpose model trained on web photos and captions. 512-number embeddings. | A well-read generalist who has mostly seen ground-level photos |
| **RemoteCLIP ViT-L/14** | A larger CLIP trained further on remote-sensing images and captions: satellite, aerial and also drone datasets. 768-number embeddings. Used as downloaded, unchanged. | A specialist trained on aerial pictures |
| **CLIP fine-tuned on VisDrone** (ours) | CLIP B/32 with its last two image layers retrained on 167,699 drone crops from 5,177 VisDrone images, using the prompt "a drone photo of a {class}". 3 epochs, learning rate 1e-5, batch 8. The text side was frozen. | The generalist after a short course on drone imagery |

**Added in November as a control, not a fourth main model:** **CLIP ViT-L/14** (OpenAI), the same architecture RemoteCLIP was trained from, with 768-number embeddings. It lets us compare RemoteCLIP with a general model of the same architecture. CLIP B/32 and L/14 differ in both size and patch size (Section 6.14).

RemoteCLIP's training data includes DOTA and VisDrone (Table I of its paper), so it may have seen some of our images. xView and UAVid are not listed.

The fine-tuned model saw only the 80% training part of VisDrone; we measured it on the 20% of *images* it never saw. The split was by image, and 1,284 of those 1,294 images share a file-name group with training images. Some groups are video clips, so some test images may look very similar to training images (Section 9). Because it was trained on drone vehicle labels, its drone-side results are **not zero-shot**, and we always say so.

For the drift measurements, all models are used only as **image** encoders. Text is used in the classification, margin and detection experiments.

---

## 5. The story, step by step

### Step 1: Phase-1 on the cloud (before August 2026)

The first experiment ran on Lightning AI Studio with CLIP ViT-B/32. It started with about 50 images per dataset to check the pipeline, then grew to about 300. Whole images were embedded and grouped by **the model's own guess** of what each image showed.

**Finding:** the same category landed in different places depending on the domain. This was the first sign of drift.

**Weakness, found later:** the groups were the model's guesses, not true labels, so the per-category numbers were noisy.

### Step 2: Moving to a local machine and reproducing it (13 Aug)

We moved everything to a local Windows laptop (RTX 3050, 4 GB GPU), set up the `hf` environment, downloaded DOTA and VisDrone, and re-ran Phase-1 end to end (`notebooks/01_phase1_reproduction.ipynb`). The results were in the same range as the cloud run, so the effect was not an accident of the cloud setup.

> **Why this matters:** a result you can only get on one machine isn't trustworthy. Reproducing it first is standard research practice.

### Step 3: Finding an invalid comparison (14 Aug)

A second cloud notebook (`model.ipynb`) had compared RemoteCLIP on DOTA against a fine-tuned CLIP on VisDrone. On inspection it was invalid:

- It used **two different models**, one per domain, so the addresses lived on two different maps.
- To force them together it fitted **two separate PCA projections** (a compression step), one per dataset. The resulting "distances" have no meaning.

> **Analogy:** measuring the distance between a point on a map of Delhi and a point on a map of London by laying the two paper maps on top of each other.

We dropped those numbers and never cite them.

### Step 4: Doing it correctly (14 Aug)

We rebuilt the comparison properly:

- the **same model** embeds both domains;
- **ground-truth** labels and boxes only;
- no PCA.

`experiments/paper/run_remoteclip_vs_clip.py` does this for CLIP and RemoteCLIP. The reusable code went into `src/dataset.py` (crop extraction) and `src/embeddings.py` (model loading and encoding).

Practical lesson: GPU-heavy runs hung inside Jupyter but ran at full speed as plain scripts. Since then, heavy jobs are scripts and notebooks only load the saved results.

### Step 5: Fine-tuning, then catching two bugs (19–20 Aug)

We fine-tuned CLIP on VisDrone to make a "drone specialist" for a three-way comparison. The first result looked dramatic: a 63% drift reduction for large vehicles. Before trusting it, we checked and found two real problems:

1. **The bicycle bug.** VisDrone bicycles had been grouped with cars as "small-vehicle". DOTA's small vehicles are cars seen from far above, and bicycles can't even be resolved at that height. About 5.8% of the drone small-vehicle group was bicycles, quietly mixing two different objects. **Fix:** bicycle removed from the mapping.
2. **Train/test leakage.** The model had been fine-tuned on *all* VisDrone images and then tested on a sample from the *same* images. Part of its good score was memory, not understanding.
   > **Analogy:** giving students the exam questions as homework, then praising their exam results.

   **Fix:** split VisDrone 80/20 by image *before* doing anything, train only on the 80%, and test **all three models** only on the held-out 20%.

After both fixes, the fine-tuned model still had the lowest raw drift:
- **Large-vehicle** barely changed (0.0964 → 0.0955), so that result had not been inflated.
- **Small-vehicle** rose (0.1412 → 0.1585), so it had been somewhat inflated, as expected.

### Step 6: More categories with xView and UAVid (20 Aug)

DOTA only has small-vehicle and large-vehicle in common with drones, and adding more DOTA images would not add categories. So:

- **xView** (satellite) was added for car, bus and truck. It is streamed from Hugging Face, which avoids a 20 GB download.
- **UAVid** (drone) was added for buildings. Its labels are coloured pixel masks rather than boxes, so we found each connected coloured region and boxed it.

Building showed the **largest drift of anything measured**. That makes intuitive sense: from overhead, a building is a roof outline; from a drone, it is a facade with windows.

### Step 7: Mid-semester presentation and supporting analyses (21–22 Aug)

We wrote the presentation material (`docs/midsem/PROGRESS_SUMMARY.md`, `docs/midsem/PRESENTATION_SCRIPT.md`) and added:

- the **yardstick plots**: drift compared with the distance between categories;
- **drift-ratio plots**: drift compared with the spread inside each domain;
- **PCA/t-SNE pictures** using true labels. These are pictures only, never evidence: t-SNE distorts distances.
- a version of the main figure scaled as "% of CLIP", easier for a non-technical audience.

### Step 8: Technical report and final figures (19–21 Sep)

We wrote `docs/TECHNICAL_REPORT.md`, a complete factual extraction of the code, data and results. Every stored drift number was recomputed from the saved embeddings, and all 20 comparisons matched to four decimals. We also produced the four paper figures in `final_premst_results/`.

### Step 9: Laptop reset #1 and a new repository (early Oct)

Malware forced a Windows reset. The project survived on the D drive. All work was pushed to a new GitHub repository, `Caebyr/Capstone-New`, and the environment was rebuilt (`environment.yml`, `requirements.txt`).

### Step 10: The RAIT 2027 paper review and new experiments (12–13 Oct)

A teammate wrote a 6-page IEEE paper for RAIT 2027: *"Toward Measuring Visual Drift of Vision-Language Embeddings Between Overhead and UAV Imagery"*. We reviewed it against the code and results and produced two edit lists:

- **`docs/paper/RAIT_PAPER_CORRECTIONS.md`**: wording-only fixes. These were:
  - a clearer abstract;
  - an ambiguous label-mapping sentence;
  - why van is missing;
  - a heading that promised a "protocol correction" that wasn't described;
  - removing the non-finding "displacement is non-zero";
  - trimming repeated caveats.
- **`docs/paper/RAIT_PAPER_NEW_RESULTS.md`**: text for four new experiments, run on exactly the same crops and saved embeddings:
  1. **Crop manifests** (`experiments/paper/build_crop_manifests.py`). The original runs hadn't recorded which crop each saved embedding came from. Because cropping is deterministic, we replayed it and wrote, for every row, the source image, box, label and group. We then re-encoded the crops and checked that they matched the saved rows.
  2. **Permutation tests and bootstrap intervals** (`experiments/paper/drift_stats.py`), resampling whole images (Sections 2.8–2.9).
  3. **Zero-shot crop classification** (`experiments/paper/classify_crops.py`), with one fixed prompt for every model and domain (Section 2.10).
  4. **A_c and Δm_c** (Section 2.11). The first draft had defined these but not computed them.

  `experiments/paper/join_results.py` puts drift, accuracy and text alignment side by side.

  We deliberately skipped a multi-seed run before the deadline: the image-level error bars answer the same reviewer question better.

### Step 11: Pinning down the facts (13–14 Oct)

The paper editor needed exact facts, so we collected them in `docs/paper/PROJECT_FACTS_FOR_PAPER.md` and `docs/paper/CLARIFICATIONS_FOR_PAPER.md`:

- **Original environment recovered** from old session transcripts: Python 3.9.25, PyTorch 2.5.1 (CUDA 11.8), Transformers 4.49.0, OpenCLIP 3.3.0, NumPy 1.26.4, Pillow 11.1.0.
- **Every saved embedding was matched to its crop exactly.** Small differences on JPEG images came from the *JPEG decoding library*, not from wrong crops. Decoding with the original library (IJG libjpeg 9, as in the original conda build) reproduced every saved embedding to floating-point precision.
  > **Analogy:** two printers printing the same photo with very slightly different colours. The photo is the same; the printer differs.
- **CLIP weights:** the exact file and revision were identified. The two copies in the cache are bit-identical.
- **VisDrone file-name groups:** some are video clips and some are sets of unrelated still images, so we call them "file-name groups", not "videos". UAVid's sequences are real videos.
- **Other facts:** no evaluated crop is smaller than 16 pixels; all DOTA images used are Google Earth imagery; the RemoteCLIP file is byte-identical to the official release.

### Step 12: Submission (by 19 Oct)

The paper was submitted and is **under review**. The submitted PDF is `docs/paper/RAIT_paper_submitted.pdf`. Six authors: the five team members and Dr. Geeta Kasana.

How the paper is organised, and where each piece comes from in the repo:

| Paper | Content | Repo source |
|---|---|---|
| Table I | The three comparison pairs P1–P3 | `src/dataset.py`, `src/crop_sets.py` |
| Fig. 1 | Pipeline diagram (drawn for the paper) | — |
| Eqs. (1)–(4) | Centroid, radius, L2/cosine drift, drift ratio, B_c and Y_c | `src/stats.py`, `experiments/paper/drift_stats.py` |
| Eqs. (5)–(6) | a_c, A_c, margin m_c, Δm_c | `experiments/paper/classify_crops.py` |
| Table II | Drift per category and encoder, with radius | `final_premst_results/results_table.md` |
| Fig. 2 | Raw L2 and drift ratio as % of CLIP (drawn for the paper) | same numbers as `results_table.md` |
| Table III | Y_c | `results/drift_stats/drift_stats_table.md` |
| Table IV | Four-way crop classification and Δm_c | `results/classification/classification_bootstrap_table.md` |
| Fig. 3 | Joint t-SNE | `final_premst_results/fig2_tsne_building_domain_split.*` (21 Sep render) |
| §III "Implementation details" | Software versions | `docs/paper/PROJECT_FACTS_FOR_PAPER.md` |
| §IV p-values and intervals | Permutation and bootstrap | `results/drift_stats/`, `results/classification/` |

The paper words the main finding as: *"reduced visual embedding drift does not necessarily correspond to improved recognition performance."*

### Step 13: Laptop reset #2 and cleanup (25 Nov)

There was a second reset, and the new Windows user is `Pc`. We reinstalled Miniconda and recreated `hf` with the same pinned versions, then verified it:

- GPU visible;
- all packages at the pinned versions;
- checkpoint checksums correct;
- all three models load the way the project code loads them;
- a smoke test reproduced the saved embeddings exactly for PNG images, and within the known JPEG-decoder range for JPEG images.

We then cleaned up the repository:
- **Removed:** empty placeholders, the first leaky fine-tuning run's checkpoints and embeddings, unused intermediate checkpoints, the broken seed script, and an archive that duplicated extracted files.
- **Archived:** superseded results, moved to `results/archive/`.
- **Moved:** documents into `docs/`, and the midsem plot scripts into `scripts/plots/`.
- **Restored:** the 21 Sep paper figures, which a later re-run had overwritten.
- **Updated:** outdated text in the docs.

### Step 14: Making the claims solid: larger samples and controls (25–26 Nov)

**The worry:** the paper's numbers came from one random sample of 300 crops per category. A different 300 might have told a different story.

We redid the work with larger samples from the full datasets:

1. **Listed every usable box** in every dataset with exactly the same rules as before (A1). Six counts for the paper's subsets matched the August numbers exactly, so the rules were reproduced faithfully.
2. **Embedded up to 5,000 crops per category per domain** (65,052 crops) with CLIP and RemoteCLIP, and the vehicle crops with the fine-tuned model (A2).
3. **Re-tested the claims** on all of these crops, and also re-ran the paper's 300-crop design 20 times with different seeds (A3).
4. **Ran the same-domain baseline** (A4). It measures the drift between two datasets from the *same* platform, so we know how much drift "just a different dataset" produces.
5. **Ran two controls** (A5):
   - shrinking drone crops to the size of overhead crops;
   - trying five different prompt wordings.

DOTA parts 2–3 were unzipped for this, and xView was downloaded locally instead of streamed.

### Step 15: Real detectors (25–26 Nov)

**The worry:** the paper tests naming with perfect boxes, which is not how a detector works.

We built a detection benchmark, five test sets with COCO-format labels (B1):

- DOTA cut into tiles;
- VisDrone held-out images, scored twice: once with the small/large-vehicle labels and once with the car/bus/truck labels;
- xView validation;
- UAVid.

Then we ran three kinds of detector, all zero-shot, with the same words in both domains:

- **OWLv2 and Grounding DINO** (B2): two off-the-shelf open-vocabulary detectors.
  - We scored them with standard COCO AP.
  - We also split each failure into "not found" and "found but misnamed" (B3).
- **Our own detector** (B4): SAM cuts the image into candidate regions, and CLIP or RemoteCLIP names each region.
- **Drift inside the detector** (B5): measured in OWLv2's own embedding space, then compared with each category's detection loss.

The teammate's SAM pipeline mentioned in August was never handed over, so everything was built here from scratch.

### Step 16: Three follow-up experiments (26 Nov)

Each targeted one open question:

- **C1, object by object** (re-run 30 Nov): does an object's text alignment go with being detected, once object size is held fixed?
- **C2, same architecture** (numbers READY): how does RemoteCLIP compare with OpenAI CLIP ViT-L/14, the same architecture?
- **C3, image quality** (intervals added 30 Nov): after shrinking, do blur or colour explain the remaining gap? We added a placebo to check for generic damage.

We also read the RemoteCLIP paper's dataset table and found that its training data includes DOTA and VisDrone (Section 9).

### Step 17: Checking our own work (30 Nov)

Before writing the report we re-checked the November statements against the result files. Several were wrong or went further than the data. They are listed in Section 8 (rows 11–20) and corrected.

### Step 18: Trying to improve overhead detection (30 Nov – 1 Dec)

Our mentor asked how we would make overhead detection better. We tried two things, choosing every setting on development images that are not in the test sets:

- **Better wording (Step 2 of the plan):** 20 wordings for OWLv2 and 6 for Grounding DINO, with no training.
- **A small trained adapter (Step 3):** OWLv2 stays frozen; only a small head is trained on overhead images with labels, with 3 random seeds. A control was trained on drone images.

We also took OWLv2's score apart to see which part is low on overhead objects. Zooming in and viewing angle (UAVDT) were left as future work.

---

## 6. The results, explained

Sections 6.1–6.7 are the paper's results: 300 crops per category per domain, seed 42. Sections 6.8–6.15 are the November additions, each labelled READY (Section 0). Brackets are 95% image-bootstrap intervals.

### 6.1 How far each category moves

| Comparison | Category | CLIP L2 | RemoteCLIP L2 | Fine-tuned L2 |
|---|---|---|---|---|
| DOTA vs VisDrone | small-vehicle | 0.246 | 0.189 (−23%) | 0.159 (−36%) |
| DOTA vs VisDrone | large-vehicle | 0.260 | 0.228 (−12%) | 0.096 (−63%) |
| xView vs VisDrone | car | 0.356 | 0.302 (−15%) | — |
| xView vs VisDrone | bus | 0.326 | 0.280 (−14%) | — |
| xView vs VisDrone | truck | 0.284 | 0.237 (−17%) | — |
| xView vs UAVid | building | 0.542 | 0.378 (−30%) | — |

**In plain words:** every category moves. Building moves most, and RemoteCLIP has a smaller raw move than CLIP for all six categories.

### 6.2 Is the movement real? Yes.

In all 14 category–model combinations, the real drift beat every one of 2,000 random reshuffles (p < 0.001). The closest case was fine-tuned large-vehicle, which we re-ran with 20,000 reshuffles: p = 0.0003. Drift is not a fluke of which crops were picked.

### 6.3 Is it big? Bigger than the gap between categories.

| Category (xView vs drone) | CLIP Y_c | RemoteCLIP Y_c |
|---|---|---|
| car | 1.95 [1.65, 2.21] | 2.09 [1.78, 2.34] |
| bus | 1.81 [1.48, 2.09] | 2.30 [1.94, 2.58] |
| truck | 1.50 [1.21, 1.80] | 1.81 [1.43, 2.18] |
| building | 2.32 [2.17, 2.42] | 2.12 [1.87, 2.32] |

All eight values are 1.50–2.32, and every interval is above 1. **A category's overhead version is further from its drone version than different categories are from each other, on average.** This compares two dataset domains; it does not show that the platform alone is the cause (6.9).

Caveat: car, bus and truck are naturally close to each other, which keeps the yardstick small, and the yardstick mixes two drone datasets.

### 6.4 Is RemoteCLIP really better? Only partly.

RemoteCLIP's clouds are 11–16% tighter than CLIP's in each domain. Once drift is divided by spread (the drift ratio, Section 2.6):

- **Small-vehicle:** RemoteCLIP's ratio is 13.4% lower than CLIP's, and the interval excludes zero.
- **Building:** 19.7% lower, and the interval excludes zero.
- **Large-vehicle, car, bus and truck:** within about 2% of CLIP, and the intervals include zero, so there is no real difference.

**Plain words:** much of RemoteCLIP's "less drift" comes from it bunching everything more tightly, not from aligning the two platforms better. This is why the paper says raw comparisons must always be read alongside normalised ones.

### 6.5 What about the fine-tuned model?

It has the lowest raw drift, but it also shrinks its clouds by roughly 40–50%. Its drift ratio:

- **Small-vehicle:** rises to 0.8165 (CLIP 0.6498), but the interval for the change (−1.5% to +52.2%) includes zero, so it is inconclusive.
- **Large-vehicle:** falls to 0.4132 (CLIP 0.6235), a genuine improvement relative to spread.

### 6.6 Can the models name the objects? Much worse from overhead.

**Four-way task (car, bus, truck, building), xView vs VisDrone/UAVid:**

| Model | Overhead accuracy | Drone accuracy | Gap |
|---|---|---|---|
| CLIP | 32.9% | 60.2% | −27.3 points [−31.6, −23.3] |
| RemoteCLIP | 27.3% | 51.8% | −24.6 points [−30.1, −19.3] |

Random guessing among four labels gives 25%, so the overhead accuracies are barely above guessing.

What goes wrong is striking:

- **CLIP** calls almost every overhead vehicle a "car": 813 of 900 overhead vehicle crops.
- **RemoteCLIP** calls almost every overhead vehicle a "building": 839 of 900.

The margin for the correct label (Δm_c) is smaller on the overhead side in all eight category–model cases, and the interval excludes zero in seven.

**Two-way task (small vs large vehicle), DOTA vs VisDrone:** no model shows a significant accuracy gap. CLIP is weak at this task on both platforms; it labels 98% of overhead crops "small vehicle". The fine-tuned model reaches 84.8% overhead and 84.2% drone accuracy, but it was trained on this very task.

**Plain words:** the shift we measure comes with a large loss in recognition on overhead images. Yet **RemoteCLIP, which drifts less, does not recognise better**. Smaller drift does not mean better recognition.

### 6.7 Does more drift mean more accuracy loss? Not across categories.

Across the four categories, we ranked drift against accuracy loss. The rank correlation is about 0.02, essentially none. Drift does rank with the text-alignment changes (Spearman 0.8 for CLIP and 0.4 for RemoteCLIP against A_c and |Δm_c|). With only four categories, these correlations are descriptive, not proof.

**Takeaway:** in these four categories, drift size shows no link with how badly recognition fails. With four points this cannot prove there is none.

### 6.8 Do the results survive larger samples and many samples? Yes. (READY)

**Analogy:** the paper tasted one spoonful from each pot. Now we've tasted much more of each pot, and also 20 separate spoonfuls.

- **Every qualitative claim we re-tested still holds.** Most hold in all 20 repeated samples; one holds in 19 of 20 (fine-tuned small-vehicle ratio above CLIP's).
- **Recognition numbers are very close.** Four-way balanced accuracy, overhead vs drone:
  - CLIP 32.6% vs 61.8% (paper 32.9% vs 60.2%);
  - RemoteCLIP 28.9% vs 53.3% (paper 27.3% vs 51.8%).
- **The failure modes are the same.** CLIP calls 11,956 of 13,455 overhead vehicles "car"; RemoteCLIP calls 12,244 of them "building".
- **The drift-vs-spacing ratio (Y_c) is now 1.75–2.20,** with every interval above 1.

**The sample.** Up to 5,000 crops per category on each side, 65,052 different crops in total:

| Category | Overhead crops | Drone crops |
|---|---|---|
| small-vehicle | DOTA 5,000 | VisDrone 5,000 |
| large-vehicle | DOTA 5,000 | VisDrone 5,000 |
| car | xView 5,000 | VisDrone 5,000 |
| bus | xView 3,455 | VisDrone 5,000 |
| truck | xView 5,000 | VisDrone 5,000 |
| building | xView 5,000 | UAVid 1,199 |

(The total also includes small side sets, such as vans. Crops shared between lists count once.)

**What changed or became clearer:**

- **Fine-tuning:** it *raises* normalised drift for small vehicles, by +13.7% [+3.5, +22.6]. The paper's interval included zero.
- **RemoteCLIP:** its normalised drift is also slightly lower than CLIP's for car (−3.9%) and truck (−4.7%). The larger reductions are still small vehicle (−9.1%) and building (−18.7%).
- **P1 recognition gap:** RemoteCLIP's overhead gap (−4.9 points [−8.0, −1.6]) now excludes zero; CLIP's (−4.0 [−9.0, +0.8]) still doesn't.
- **Some drift values moved.** P1 drift (L2) is smaller at full scale: by 9–15% for CLIP and RemoteCLIP, and 19–23% for the fine-tuned model. In P2+P3 the changes go both ways: for CLIP, truck rises 9% and building falls 10%. No qualitative claim changes.

**What this does not show:** these are the same four datasets. It shows the result is not an accident of sampling, not that it holds for other datasets.

### 6.9 Is it the platform? Only partly, as far as we can tell. (READY)

The paper already says its drift is "associated with the satellite-to-UAV domain change" and that the causes cannot be isolated. November measured two of them.

**Same-platform baseline (A4).** Cosine drift for CLIP B/32:

| Level | Comparison | Cosine drift | Normalised ratio |
|---|---|---|---|
| Same dataset, different images | five checks (DOTA, VisDrone, xView) | 0.0001–0.0037 | 0.04–0.21 |
| Same platform, different dataset | DOTA vs xView (two pairs); VisDrone vs UAVid car | 0.025–0.031 | 0.47–0.72 |
| Overhead vs drone | DOTA vs VisDrone (P1) | 0.028–0.029 | 0.53–0.59 |
| Overhead vs drone | xView vs VisDrone car | 0.072 | 1.03 |
| Overhead vs drone | xView vs UAVid car / building | 0.108 / 0.147 | 1.22 / 1.12 |

**What this shows:**
- **DOTA vs VisDrone** drift is no bigger than an ordinary change of dataset, so we cannot credit it to the platform. RemoteCLIP shows the same (0.017–0.022, against 0.017–0.028).
- **xView vs drone** drift is larger than the baseline: for car, about 2.7 to 4.3 times in cosine, and roughly 1.4 to 2.6 times in the normalised ratio.

**Limits:** category matches across datasets are approximate (DOTA small-vehicle vs xView car, for example). Building has no same-platform comparison. With CLIP ViT-L/14, large-vehicle is an exception: 0.050 across platforms, against 0.031 between overhead datasets.

**Shrinking test (A5).** We shrank 2,000 drone crops per category (1,199 for building) to the size of random overhead crops of the same category, then measured again.

| xView comparisons, cosine drift | CLIP: before → after | RemoteCLIP: before → after |
|---|---|---|
| car | 0.072 → 0.023 | 0.049 → 0.018 |
| bus | 0.052 → 0.017 | 0.039 → 0.018 |
| truck | 0.056 → 0.022 | 0.035 → 0.018 |
| building | 0.147 → 0.051 | 0.069 → 0.044 |

- **Drift:** falls by 60–68% for CLIP, and by 37–63% for RemoteCLIP.
- **Accuracy:** shrinking closes part of the overhead–drone gap. How much depends on the model and on how accuracy is computed:

| Share of the accuracy gap closed by shrinking | Plain accuracy | Balanced accuracy |
|---|---|---|
| CLIP B/32 | 54% | 48% |
| RemoteCLIP | 51% | 32% |
| CLIP ViT-L/14 | 29% | 26% |

- **RemoteCLIP** labels 62% of the shrunk drone crops "building", which is its overhead failure mode.
- **P1:** shrinking changes accuracy by at most 2 points. Drift does fall for small-vehicle (CLIP 0.026 → 0.011), much less for large-vehicle.

**Plain words:** much of the xView drift goes with the object being smaller and less detailed. The rest is unexplained. Shrinking removes detail as well as size, so this test cannot separate the two. These accuracy shares have no confidence intervals.

### 6.10 Does the wording of the prompt matter? For RemoteCLIP, yes. (READY)

We tested five templates ("a photo of a {}", "a satellite photo of a {}", "an aerial photo of a {}", "a drone photo of a {}", and the bare word) plus an average of all five. xView comparisons, plain accuracy, overhead / drone:

| Template | CLIP B/32 | RemoteCLIP |
|---|---|---|
| a photo of a {} | 35.2 / 57.0 | 31.1 / 44.6 |
| a satellite photo of a {} | 34.6 / 60.6 | **44.1** / 53.4 |
| an aerial photo of a {} | 31.6 / 58.8 | 40.3 / 51.8 |
| a drone photo of a {} | 31.8 / 56.8 | 33.2 / 46.3 |
| {} (bare word) | **38.0** / 59.9 | 44.0 / 54.0 |
| average of five | 36.0 / 60.4 | 39.4 / 49.9 |

- **In the xView comparisons, overhead is worse than drone with every wording,** for both models.
- **RemoteCLIP improves a lot** with "a satellite photo of a {}" (31.1% to 44.1%), which beats CLIP's best wording (38.0%).
- **The gain is not specific to the word "satellite".** The bare word does just as well (44.0%). What hurts RemoteCLIP is the paper's "a photo of a {}".
- **In P1 the pattern differs:** "a photo of a {}" is RemoteCLIP's best template there.

So "RemoteCLIP recognises worse than CLIP" in the paper is true for the paper's prompt, which the paper itself notes as a limit. The best template was picked by looking at these same results, so the gains are a little optimistic.

### 6.11 Do real detectors do worse overhead? Yes, in all six categories, on all images. (READY; read with 6.19)

**What the detectors do.** You give them a whole photo and some words. They draw boxes around what matches and give each box a score. CLIP in the paper was handed a cut-out and asked "what is this?"; a detector must also find the object. We used both detectors as downloaded, with the same words on both platforms.

**The score, AP50:** a box is correct if it overlaps the true box enough (IoU at least 0.5) and has the right class. False alarms lower the score. 100 is perfect.

| AP50, overhead vs drone | OWLv2 | Grounding DINO |
|---|---|---|
| small-vehicle (DOTA / VisDrone) | 36.9 vs 58.6 | 18.4 vs 55.8 |
| large-vehicle (DOTA / VisDrone) | 20.6 vs 27.1 | 1.4 vs 23.0 |
| car (xView / VisDrone) | 10.3 vs 78.5 | 5.7 vs 75.5 |
| bus (xView / VisDrone) | 6.5 vs 52.7 | 0.9 vs 24.5 |
| truck (xView / VisDrone) | 8.1 vs 38.8 | 1.0 vs 27.8 |
| building (xView / UAVid) | 18.8 vs 33.3 | 10.8 vs 35.0 |

Drone AP50 is 1.3–8.1 times the overhead value for OWLv2, and 3.0–28.1 times for Grounding DINO. **These values count all images; for OWLv2 on DOTA the gap depends strongly on images without vehicles (6.19).** The largest ratios come from overhead scores near zero, so the table is clearer than the ratios. OWLv2's large-vehicle intervals overlap (20.6 [13.8, 27.4] vs 27.1 [25.4, 28.9]), so that difference is not clear; the other 11 are.

**The car gap depends heavily on our minimum size.** The table above ignores boxes under 16 px, which leaves only 1,475 xView cars. Re-scoring the same detections with an 8 px minimum (31,942 xView cars):

| AP50, overhead vs drone | OWLv2, 16 px | OWLv2, **8 px** | Grounding DINO, 16 px | Grounding DINO, **8 px** |
|---|---|---|---|---|
| small-vehicle | 36.9 vs 58.6 | 37.9 vs 53.3 | 18.4 vs 55.8 | 18.4 vs 48.4 |
| large-vehicle | 20.6 vs 27.1 | 19.5 vs 24.7 | 1.4 vs 23.0 | 1.2 vs 20.0 |
| **car** | **10.3 vs 78.5** | **32.7 vs 70.4** | **5.7 vs 75.5** | **24.1 vs 68.6** |
| bus | 6.5 vs 52.7 | 5.9 vs 49.3 | 0.9 vs 24.5 | 0.8 vs 22.4 |
| truck | 8.1 vs 38.8 | 6.8 vs 36.3 | 1.0 vs 27.8 | 1.1 vs 25.2 |
| building | 18.8 vs 33.3 | 17.7 vs 33.2 | 10.8 vs 35.0 | 10.1 vs 34.9 |

- Overhead is still lower in every category. **Always give the car result at both sizes; never quote "10 vs 79" alone.**
- The share of cars *found* changes much less: OWLv2 finds 61% at 16 px and 54% at 8 px overhead, against 89% and 80% on drone images. AP50 also depends on how many true objects there are compared with false alarms, and 8 px adds 20 times more xView cars.

**Found vs named:** we split each miss into "no detection with score 0.1 or more overlaps it" or "found, but the best detection has the wrong class".

- **Found, OWLv2 (16 px):** 61% of xView cars vs 89% of VisDrone cars; 29% of xView buildings vs 86% of UAVid buildings. All six overhead rates are lower, for both detectors.
- **Named, OWLv2:** found xView cars and buildings are named correctly about 90% of the time; xView buses and trucks only 46% and 57% (75% on VisDrone).
- **Large-vehicle is an exception:** OWLv2 names it *better* overhead (73%) than on drone images (46%).

**Our own detector (SAM + CLIP or RemoteCLIP).** SAM outlines regions but does not know what they are; CLIP or RemoteCLIP names each region, choosing between our classes and five background descriptions. Keeping the two jobs separate shows which one loses objects. It ran on 120–300 images per set.

| Share of true objects | DOTA | VisDrone (small/large) | xView | VisDrone (car/bus/truck) | UAVid |
|---|---|---|---|---|---|
| Outlined by SAM (IoU ≥ 0.5) | 56% | 54% | 55% | 54% | 59% |
| Found after CLIP naming | 23% | 43% | **4%** | 44% | 37% |
| Found after RemoteCLIP naming | 23% | 25% | **5%** | 39% | 40% |

- SAM outlines a similar share overall in every set (54–59%).
- On **xView**, few objects survive naming (4–5%). On **DOTA** the result depends on the encoder: CLIP loses more than on VisDrone, RemoteCLIP about the same.
- SAM's per-category coverage does vary: 42% of xView cars, 54% of VisDrone cars, 84% of UAVid cars.
- As a detector, SAM + CLIP is weaker than OWLv2 on every set (mean AP50 0.5 vs 10.9 on xView). We used it to locate the failure, not to build the best detector.

**Analogy:** on xView, the scissors cut out about as many of the right pieces; the person sorting them doesn't recognise most of them.

**Limits:**
- The sets differ in scene, object size and labelling as well as platform, and AP50 depends on how common objects are.
- Only boxes of 16 px or more are scored, which is 3.9% of xView validation cars, 52–54% of its buses and trucks, and 93% of its buildings.
- The earlier figure "97% of xView regions are called background" is weak evidence alone, because many regions really are background. Use the table above.
- The result depends on the background descriptions we chose.
- **Objects are not smaller in OWLv2's input overhead.** OWLv2 enlarges xView's 512 px images to 960 px. xView cars are then about 32 px on the short side, against 20 px for VisDrone cars. What xView lacks is more likely *real detail*, which enlarging cannot restore. We have not tested this directly.

### 6.12 Does drift explain detection loss? No reliable link. (READY)

- **Drift inside OWLv2:** the same categories also move in OWLv2's own embedding space (cosine drift 0.076–0.160). The text query fits the overhead version worse for 5 of 6 categories (Δm < 0); large-vehicle is the exception.
- **Boxes exist but score low.** For 88–100% of overhead objects (89–100% of drone objects), one of OWLv2's candidate boxes overlaps the true box with IoU 0.5 or more. Yet OWLv2 finds far fewer overhead objects at the 0.1 score threshold. So a suitable box usually exists, but its final score is too low. That score combines the match with the text and a per-box shift and scale; Step 3 measures which part differs.
  - This is a generous test: it picks the best of thousands of candidates per image, and objects under 16 px are excluded. The sample has only 168 xView cars.
- **Drift size vs detection loss, across six categories:** no correlation is significant.
- **Text margin Δm vs naming loss:** the sign is the same for all three encoders and both detectors (ρ from −0.49 to −0.77), but none is significant (p ≥ 0.10). With six categories, |ρ| ≥ 0.89 is needed for p < 0.05.

**Takeaway:** drift size does not predict detection loss here. Text alignment is a *possible* clue, not a finding.

### 6.13 Object by object: does text alignment go with being detected? Yes on drone images, unevenly overhead. (READY)

**The question:** are objects whose crop sits closer to its own label more likely to be detected, with size and category held fixed? This is a *different* question from 6.12, which asks which categories lose more.

**How:** for each true box, CLIP and RemoteCLIP (which are not part of either detector) give a text margin. A logistic regression relates it to "found and named correctly". The two tasks are analysed separately: D1 (DOTA / VisDrone, 13,113 boxes) and D2 (xView / VisDrone / UAVid, 14,887 boxes). They share VisDrone boxes, so do not add them up. Intervals resample whole images.

**Odds of success per +1 standard deviation of margin, size, category and domain held fixed** (above 1 = better-aligned objects are detected more often):

| | CLIP margin | RemoteCLIP margin |
|---|---|---|
| D1, OWLv2 | 1.60 [1.33, 1.97] | 1.33 [1.25, 1.44] |
| D1, Grounding DINO | 1.95 [1.72, 2.25] | 1.32 [1.24, 1.40] |
| D2, OWLv2 | 1.74 [1.59, 1.93] | 2.51 [2.30, 2.78] |
| D2, Grounding DINO | 1.64 [1.50, 1.79] | 2.04 [1.83, 2.27] |

**Within drone images** all eight odds ratios are above 1 (1.43 to 2.80). **Within overhead images only three of eight are:**

| Overhead images only | CLIP margin | RemoteCLIP margin |
|---|---|---|
| D1, OWLv2 | 1.13 [0.74, 1.73] | 1.14 [0.99, 1.35] |
| D1, Grounding DINO | **2.01 [1.45, 2.83]** | 1.00 [0.88, 1.11] |
| D2, OWLv2 | 1.08 [0.94, 1.23] | **1.92 [1.61, 2.32]** |
| D2, Grounding DINO | 1.02 [0.89, 1.18] | **1.51 [1.27, 1.85]** |

**Overhead penalty on success (percentage points):**

| | category only | + size | + size and CLIP / RemoteCLIP margin |
|---|---|---|---|
| D1, OWLv2 | −20.7 [−30.2, −11.3] | −15.8 [−24.7, −7.3] | −17.6 / −14.2 |
| D1, Grounding DINO | −23.4 [−29.6, −16.4] | −19.0 [−25.1, −12.2] | −21.7 / −17.2 |
| D2, OWLv2 | −42.7 [−48.0, −37.8] | −17.7 [−23.0, −11.9] | −13.9 / −17.2 |
| D2, Grounding DINO | −50.1 [−55.1, −45.1] | −26.0 [−31.5, −20.0] | −22.2 / −24.0 |

- **Object size goes with about a fifth to a quarter of the penalty in D1, and about half to three fifths in D2.**
- **Margin adds little beyond size.** An overhead penalty of 14–24 points remains.

**Limits:** this is association, not cause. In D2 the overhead side is mostly buildings (6,139 of 6,707 boxes; only 168 cars) and the drone side mostly cars.

### 6.14 RemoteCLIP against a general model of the same architecture (numbers READY, cause not established)

We encoded the same 65,052 crops with OpenAI CLIP ViT-L/14, the architecture RemoteCLIP builds on.

| Cosine drift | CLIP B/32 | CLIP L/14 | RemoteCLIP L/14 |
|---|---|---|---|
| DOTA vs VisDrone, small / large vehicle | 0.027 / 0.029 | 0.041 / 0.050 | 0.016 / 0.021 |
| xView vs VisDrone, car | 0.072 | 0.081 | 0.049 |
| xView vs UAVid, building | 0.147 | 0.155 | 0.069 |

| Balanced accuracy, overhead / drone | CLIP B/32 | CLIP L/14 | RemoteCLIP L/14 |
|---|---|---|---|
| P1 | 50.8 / 54.8 | 54.6 / 59.4 | 63.1 / 68.0 |
| P2+P3, "a photo of a {}" | 32.6 / 61.8 | 34.5 / 73.9 | 28.9 / 53.3 |
| P2+P3, "a satellite photo of a {}" | 34.4 / 59.9 | 37.8 / 73.6 | 42.0 / 56.7 |

**What you can say:**
- RemoteCLIP has lower raw drift than both CLIP models in these comparisons.
- Normalised by spread, RemoteCLIP is lower than CLIP L/14 for small-vehicle (−17.4%), large-vehicle (−16.5%) and building (−18.4%), but higher for car, bus and truck (+3.4 to +5.4%). All these intervals exclude zero.
- CLIP L/14 gains 12 points over B/32 on drone crops in P2+P3 and about 2 points overhead, so in this comparison the gap is wider for the larger model.

**What you cannot say:**
- That model *size* alone causes it: B/32 and L/14 also differ in patch size.
- That *satellite training* alone causes RemoteCLIP's lower drift. Its training included drone data, and raw cosine drift is not directly comparable between different encoders.
- That RemoteCLIP's gains appear only on datasets it trained on. It trained on DOTA and VisDrone, but it is also lower for xView–UAVid buildings, and neither of those is listed in its training data.

### 6.15 After shrinking, do blur or colour explain the rest? Only a small part. (READY)

**What was done:** the shrunk drone crops were (B) blurred to match overhead sharpness, (C) given an overhead crop's colour statistics, or (Cu, placebo) given another *drone* crop's colour statistics. xView comparisons, 95% intervals from resampling images.

| Balanced accuracy (%) | CLIP B/32 | RemoteCLIP | CLIP L/14 |
|---|---|---|---|
| Overhead crops | 32.6 | 28.9 | 34.5 |
| Drone crops as they are | 61.5 [60.4, 62.6] | 52.7 [51.6, 53.8] | 73.6 [72.6, 74.6] |
| Shrunk | 47.7 [46.7, 48.8] | 45.2 [44.3, 46.1] | 63.4 [62.2, 64.4] |
| Shrunk + overhead colours | 43.8 [42.8, 44.9] | 37.0 [36.2, 37.8] | 55.6 [54.4, 56.6] |
| Shrunk + placebo colours | 44.3 [43.3, 45.4] | 38.8 [38.0, 39.6] | 59.5 [58.3, 60.5] |

Shrinking alone closes 48% [44, 51] of the balanced-accuracy gap for CLIP B/32, 32% [28, 35] for RemoteCLIP and 26% [24, 29] for CLIP L/14.

| Extra drop in balanced accuracy (points) | CLIP B/32 | RemoteCLIP | CLIP L/14 |
|---|---|---|---|
| Overhead colours beyond the placebo | +0.5 [−0.6, 1.5] | +1.8 [1.1, 2.4] | +3.9 [2.8, 5.0] |
| Blur beyond shrinking (bus and building only) | +2.0 [1.5, 2.5] | −0.1 [−0.4, 0.1] | +0.6 [0.2, 1.1] |

- **Most of the colour effect is generic:** changing a crop's colours at all lowers accuracy. What is specific to overhead colours is 0 to 4 points.
- **Blur matters little,** and was only tested for buses and buildings. Shrunk drone cars and trucks are already less sharp than overhead ones (car 0.51 vs 0.64), so no blur was applied.
- **Drift:** overhead colours bring cars and trucks closer to the overhead centroid than the placebo does, for all three models (CLIP car 0.011 vs 0.018). For bus and building this holds for RemoteCLIP and CLIP L/14 but not CLIP B/32.

**What it does not show:** that the remaining cause lies outside the crop. Viewing angle is visible *inside* the crop, and sensor, location and labelling differences also remain. Donor crops were not resampled.

### 6.16 Does better wording help the detectors? Yes, with everyday words, where the labels are unusual. (READY)

**How:** wordings were chosen on development images (other DOTA scenes, xView train chips, VisDrone training images), then scored on the test images with paired 95% intervals.

**What worked:** "small vehicle" and "large vehicle" are not words people normally write in captions. Letting the detector also match *car* (for small vehicle), and *truck* or *bus* (for large vehicle), helped a lot. OWLv2's best wording also drops "a photo of a".

| Mean AP50, DOTA–VisDrone | Overhead | Drone | Gap (drone − overhead) changes by |
|---|---|---|---|
| OWLv2 | 30.0 → **41.7** (+11.7 [9.7, 13.4]) | 42.9 → 53.7 (+10.8 [10.2, 11.4]) | −0.9 [−2.8, +1.2] |
| Grounding DINO | 9.9 → **23.5** (+13.6 [10.6, 16.5]) | 39.4 → 48.3 (+9.0 [8.1, 9.7]) | −4.6 [−7.6, −1.6] |

- **It lifts both platforms.** The gap does not clearly shrink for OWLv2; it shrinks by 4.6 points for Grounding DINO.
- **xView task: no gain in the mean.** OWLv2 changes by +0.2 [−0.2, +0.6] (car +2.9, truck −1.3, building −1.7). Grounding DINO's best wording was the original one. Those labels are already everyday words.
- **Satellite, aerial and drone wordings were worse than plain words on development images** (for example, Grounding DINO on DOTA 5.5 → 1.3 with "satellite image of"). This is the opposite of RemoteCLIP on crops (6.10).
- **So the earlier DOTA–VisDrone AP50 values (6.11) are understated** on both platforms, because they used the dataset's awkward labels.

The OWLv2 scores here keep very low-scoring detections (0.001 instead of 0.05), so the starting values differ slightly from 6.11.

### 6.17 Why does OWLv2 score overhead boxes low? Mostly the part that doesn't use the words. (READY)

OWLv2's score is built as: (match with the words + **shift**) × **scale**. The shift and scale are set for each box from the image alone, like a "how sure am I that something is here" setting. For the best-overlapping box of each true object on development images, we swapped in the drone side's typical value for one part at a time:

| Score at the medians | Overhead | + drone's text match | + drone's shift and scale | Drone |
|---|---|---|---|---|
| small-vehicle | 0.07 | 0.08 | **0.17** | 0.18 |
| large-vehicle | 0.03 | 0.06 | 0.08 | 0.16 |
| car | 0.07 | 0.08 | **0.23** | 0.25 |
| bus | 0.07 | 0.13 | 0.15 | 0.23 |
| truck | 0.05 | 0.05 | **0.15** | 0.15 |

- For **small-vehicle, car and truck**, the text match is nearly the same on both platforms. The shift and scale account for nearly all of the drop.
- For **large-vehicle and bus**, both parts matter.
- Building has no drone development set, so it isn't in the table.

- **The match is not equal in every sense.** The median match with the object's *own* word is nearly equal (car 0.279 vs 0.286), but its lead over the other words is smaller overhead (car 0.035 vs 0.094; truck 0.003 vs 0.025). That lead affects naming more than the score.

**Plain words:** the overhead car's match with "car" is about as strong as the drone car's, but OWLv2 is much less sure that anything is there. This corrects our earlier explanation that it "doesn't match overhead objects to the words".

**A low score is not yet a low AP50.** AP50 only depends on the *order* of the boxes: if every box scored lower by the same amount, AP50 would not change (checked: 0.0 in every class). Section 6.19 tests whether objects lose to background.

**Limits:** medians only, no intervals, development images, OWLv2 only. It says nothing about why the shift and scale are lower (size, detail, viewpoint or training data).

### 6.18 Does a small trained adapter help? Yes overhead, but it hurts drone images. (READY)

**What we trained:** OWLv2 is frozen. On top, a small head learns new class vectors and a small correction, including of the shift. It uses labelled overhead images: 404 DOTA scenes (2,018 tiles) and 2,500 xView train chips, none of them in the test sets. **It uses labels, so it is not zero-shot.**

| Mean AP50 on the test images (OWLv2, NMS 0.5) | Overhead | Drone |
|---|---|---|
| **DOTA–VisDrone:** "a photo of a ..." | 30.7 [26.3, 36.4] | 43.1 [42.1, 44.3] |
| better wording (6.16) | 42.3 [37.2, 48.2] | 53.7 [52.6, 54.9] |
| **adapter trained on overhead** | **63.3 [57.1, 68.6]** | 27.1 [26.0, 28.3] |
| **xView task:** "a photo of a ..." | 12.6 [11.7, 13.7] | 51.0 [49.3, 52.6] |
| better wording | 13.3 [12.3, 14.5] | 51.4 [49.8, 53.2] |
| **adapter trained on overhead** | **20.7 [19.3, 22.4]** | 11.4 [10.5, 12.5] |

- **DOTA:** +20.9 points [13.3, 27.5] over better wording. Small-vehicle 52 → 69, large-vehicle 32 → 58. It holds at an 8 px minimum (+19.8 [13.2, 26.1]).
- **xView:** +7.5 points [5.8, 9.1] over better wording: bus 7.6 → 23.1, truck 7.0 → 12.3, building 25.3 → 34.5. Car does not change (13.3 → 13.0).
- **xView cars at 8 px get worse:** 36.4 → 20.9. The head was trained with cars under 16 px ignored, which probably taught it to ignore small cars. At 8 px the overall gain is +2.3 [1.1, 3.5].
- **Drone images get much worse** (43 → 27 and 51 → 11). The head suits overhead images only, so you must know the image is overhead before using it.
- **A control trained on drone images gives no similar gain on drone images.** The drone-trained adapter raises DOTA–VisDrone drone AP50 by 5.7 points over plain text, but stays 4.9 below better wording, and it lowers the xView-task drone AP50.
- **Seeds agree** within about 1 point.

**Limits:** OWLv2 only. The best settings were at the edge of what we tried (longest training, highest learning rate), so it may be under-tuned. xView train and test chips may come from the same places; DOTA has a clean scene split, so the DOTA result is the stronger one. VisDrone training and test images share file-name groups.

**On images that contain the class** (6.19), the adapter still beats better wording: DOTA +14.8 [8.1, 20.6] (52.5 → 67.3), xView +5.9 [3.8, 7.9] (18.5 → 24.4).

### 6.19 Do overhead objects lose to background? Yes, and empty images matter. (READY)

**Why we did this:** 6.17 showed low scores, but not that they cause the low AP50. Here we use the test images, OWLv2, "a photo of a ...", and NMS 0.5 (the same starting point as the adapter). The run reproduces the stored AP50 to within 0.03 points. Tests marked † use the true labels, so they only show what an error costs. **They are not achievable results.**

**1. OWLv2 has the right boxes. What fails is ranking them above false alarms.**

| Mean AP50 | DOTA | VisDrone | xView | VisDrone + UAVid |
|---|---|---|---|---|
| as it is | 30.7 | 43.1 | 12.6 | 51.0 |
| † false boxes away from any object removed | 62.7 | 49.5 | 23.2 | 58.3 |
| † names corrected | 39.6 | 71.1 | 23.9 | 62.7 |
| † correct boxes ranked first | 83.2 | 64.4 | 56.2 | 78.0 |
| † names corrected, then ranked first | 93.1 | 88.1 | 78.5 | 88.6 |

- With names and order fixed, overhead reaches 93 (DOTA) and 79 (xView). Good boxes are mostly there. The exceptions are xView cars (72) and buildings (75).
- On **DOTA**, false boxes away from any object cost 32 points, against 6 on VisDrone. Naming errors are a *drone* problem in this task (28 points against 9).
- On **xView**, no single kind of error explains the gap. Fixing names helps about as much on both sides (+11 and +12).
- **The strongest false boxes (as many as there are objects) typically score above the true objects overhead, in all six classes.** On drone images the true object scores higher for small-vehicle, large-vehicle, car and bus. When half the xView cars have been found there are 21 false boxes per true one, against 0.07 on VisDrone.

**2. Images without the class matter a lot on DOTA.** 135 of the 284 DOTA tiles contain no small vehicle, while almost every VisDrone photo contains one. Such images give false alarms but no objects. Counting only images that contain the class:

| Mean AP50, overhead vs drone | All images: gap | Images with the class: gap |
|---|---|---|
| OWLv2, DOTA–VisDrone | 30.7 vs 43.1: +12.4 [6.6, 16.8] | 42.6 vs 43.4: **+0.9 [−5.0, 5.2]** |
| OWLv2 with better wording, DOTA–VisDrone | 42.3 vs 53.7: +11.4 [5.2, 16.7] | 52.5 vs 53.9: **+1.4 [−4.1, 6.0]** |
| Grounding DINO, DOTA–VisDrone | 9.9 vs 39.4: +29.5 [27.0, 31.6] | 17.1 vs 41.2: +24.1 [20.6, 26.9] |
| OWLv2, xView task | 12.6 vs 51.0: +38.4 [36.4, 40.3] | 17.7 vs 53.0: +35.3 [32.8, 37.3] |
| Grounding DINO, xView task | 4.6 vs 40.7: +36.1 [34.4, 37.7] | 8.2 vs 44.2: +36.0 [34.2, 37.7] |

- **OWLv2's mean DOTA–VisDrone gap is not clear once empty images are left out.** With better wording, small-vehicle still shows one (+9.1 [2.6, 14.8]).
- **The xView gap, and Grounding DINO's gap, remain large.**
- Neither version is "the true one". A user searching large areas does see empty images. Give both.

**3. Does the score part from 6.17 explain the AP50?** We gave overhead *objects* the typical drone values of one part, leaving the background as it was (†):

| AP50 | Overhead | † drone-like shift and scale | † drone-like text match | Drone |
|---|---|---|---|---|
| small-vehicle | 38.9 | **73.6** | 44.3 | 59.0 |
| car | 10.4 | **39.1** | 17.3 | 78.5 |
| truck | 8.2 | **29.4** | 11.0 | 39.0 |
| large-vehicle | 22.5 | 57.6 | 63.4 | 27.3 |
| bus | 6.7 | 13.5 | **33.7** | 52.7 |
| building | 24.9 | 16.7 | 26.2 | 33.8 |

- **Small-vehicle, car and truck: shift and scale matter most,** as 6.17 suggested. Even in this best case, cars reach 39 and not 79. Giving the background its drone-like values too still leaves a clear gain (small-vehicle 59.9, car 38.4, truck 23.4).
- **Bus: mostly the text match. Large-vehicle: both. Building: neither explains the gap.**
- **Shift and scale are still useful.** Ranking by the text match alone lowers AP50 on both sides and leaves the xView gap at 35.1 (from 38.4). So dropping them is not a fix: overhead background also matches the words strongly (for cars, false boxes 0.313, true cars 0.279).

**Plain words:** overhead, OWLv2 usually draws a box around the car, but it also sees "cars" in things that are not, and is more sure about those. On DOTA many of them are in pictures with no vehicles at all.

**Analogy:** in a contest, low marks for everyone don't change the ranking. The problem overhead is that some wrong entries get higher marks than the right ones.

**Limits:** OWLv2 for parts 1 and 3; medians, not matched image by image; xView "background" may include vehicles that were never labelled; swaps and corrections use labels; the 16 px minimum applies; one kind of drone image per task.

---

## 7. What we can and cannot claim

| Statement | In the paper | After November |
|---|---|---|
| Drift is larger than sampling chance | **Supported**: all 14 cells beat 2,000 image-level permutations | Holds with larger samples |
| Drift is larger than the average gap between categories | **Supported** for four categories and two models | Holds: Y_c 1.75–2.20, all intervals above 1 |
| RemoteCLIP has lower raw drift than CLIP B/32 | **Supported** for all six categories | Holds, 20/20 samples. The cause is not established (6.14) |
| RemoteCLIP has lower *normalised* drift than CLIP B/32 | **Only** for small-vehicle and building | Also slightly for car and truck (−4 to −5%) |
| Fine-tuning reduces normalised drift | Large-vehicle yes; small-vehicle inconclusive | Small-vehicle rises by 13.7%; large-vehicle falls by 37%. Test images are not fully independent of training images (Section 9) |
| Overhead recognition is worse | **Supported** for the four-way task; not shown for the two-way task | Four-way: holds, with every prompt we tried. Two-way: RemoteCLIP −4.9 points, CLIP unresolved |
| Less drift means better recognition | **Not supported** | Still not supported. RemoteCLIP vs CLIP depends on the prompt |
| More drift predicts more loss | **Not supported** (four categories) | No significant link, for detection loss too (six categories) |
| The drift is caused by the platform | **Not claimed**: the paper says "associated with the domain change" | P1 drift is no larger than a change of dataset (CLIP B/32, RemoteCLIP). xView drift is larger, and much of it goes with object size and detail |
| The drift is caused by altitude or viewing angle | **Not claimed** | Not tested |
| Detectors do worse overhead | **Not tested** | **Supported on all images**: lower AP50 in all six categories, both detectors (OWLv2 large-vehicle not clearly). The car gap depends on the minimum box size. **OWLv2's DOTA gap is not clear on images that contain the class** (6.19) |
| OWLv2 fails overhead because it has no good box | **Not tested** | **Not supported**: with names and ranking fixed it reaches 93 (DOTA) and 79 (xView) (6.19) |
| OWLv2 ranks overhead objects below false alarms | **Not tested** | **Supported** (6.19) |
| OWLv2 usually has a well-overlapping box overhead | **Not tested** | **Supported**, with a generous test (6.12) |
| Objects get lost when regions are named | **Not tested** | **Supported on xView** with our SAM pipeline; mixed on DOTA |
| Text alignment goes with detection, object by object | **Not tested** | **Supported on drone images; mixed overhead** (3 of 8 cases). It does not account for the overhead penalty (6.13) |
| Blur or overhead colours explain the remaining gap | **Not tested** | **Not supported**: 0 to 4 points (6.15). Blur untested for cars and trucks |
| Better wording improves overhead detection | **Not tested** | **Supported** for DOTA (both detectors), on drone images too; no gain on xView (6.16) |
| A small trained adapter improves overhead detection | **Not tested** | **Supported** on DOTA (+20.9 points over better wording); partly on xView (cars at 8 px get worse). It harms drone images (6.18) |
| OWLv2's low overhead score comes from a weak match with the words | Suggested in our earlier notes | **Mostly not** for small-vehicle, car and truck (word-independent shift and scale, 6.17; AP50 agrees, 6.19). **Yes for bus; partly for large-vehicle** |
| Low confidence alone lowers overhead AP50 | Suggested in our first 1 December version | **Not supported**: the order against background decides (6.19) |

**Words to avoid:**
- "Detection accuracy" for the classification results. Say "ground-truth crop classification". Detection results use AP50.
- "Drift causes errors". Say "drift accompanies errors".
- "Altitude drift" or "platform drift" as a proven cause. Say "cross-domain drift" or "associated with the change of domain".
- "Full dataset" for the larger sample. Say "up to 5,000 crops per category and domain, drawn from the full datasets".
- Everything in Section 0.3.

---

## 8. Mistakes we caught and fixed

These are worth presenting openly. Catching your own mistakes before reporting is what makes results believable.

| # | Mistake | How we noticed | Fix | Effect |
|---|---|---|---|---|
| 1 | Cross-model PCA comparison (two models, two separately fitted PCAs) | Reading the recovered cloud notebook | Same model for both domains, no PCA | Old numbers discarded |
| 2 | Phase-1 grouped images by the model's guessed labels | Code review | All later work uses ground-truth labels | Phase-1 cited only as "drift exists" |
| 3 | Bicycles counted as small vehicles | Checked label composition (~5.8% bicycles) | Bicycle removed from mapping | Cleaner small-vehicle category |
| 4 | Fine-tuned model tested on images it was trained on | Checking before the midsem | 80/20 split by image before cropping; all models tested on the held-out 20% | Small-vehicle result shrank; large-vehicle held |
| 5 | Saved embeddings had no record of which crop they came from | Paper review | Rebuilt crop manifests and verified them row by row | Enabled image-level statistics |
| 6 | Paper listed the rebuilt environment's versions, not the original's | Fact-checking | Original versions recovered from session logs | Factual fix in the paper |
| 7 | "Video-sequence resampling" for VisDrone was inaccurate | Checking file-name groups | Called "file-name groups"; only UAVid has true videos | Wording fix, no number changed |
| 8 | The seed-check script (`verify_drift_seeds.py`) used the leaky checkpoint and all VisDrone images | Technical report audit | Never used for any result; removed in the Nov cleanup | Replaced by `experiments/full_scale/drift_full_scale.py` (20 seeds, held-out checkpoint) |
| 9 | Full-scale P2+P3 accuracy compared unbalanced categories with the paper's balanced ones | Numbers didn't match the paper | Balanced accuracy added | Matches the paper (32.6 vs 32.9) |
| 10 | Shrinking long, thin drone crops gave 3-pixel slivers that crashed the model | Run failure | Short side kept ≥ 16 px, the floor every real crop already meets | Control re-run |
| 11 | "Detectors are 2–10 times worse overhead" | Recomputed from the AP50 table | Corrected to 1.3–8.1 (OWLv2) and 3.0–28.1 (Grounding DINO) | Docs and figure corrected |
| 12 | C1 called 28,000 rows "28,000 objects" | Counting unique boxes | Re-run per task, 20,209 unique boxes | Result changed: uneven overhead |
| 13 | C1 was said to answer the six-category correlation question | Re-reading the design | It answers a different question | Corrected here |
| 14 | C3: "blur explains nothing", from misreading the sharpness numbers | Re-reading the calibration | Blur was never applied to cars or trucks; intervals added | Reading corrected |
| 15 | C3: "the remaining cause is outside the crop" | Logic check: viewing angle is inside the crop | Withdrawn | Corrected here |
| 16 | "RemoteCLIP's advantages appear only on datasets it trained on" | Building (xView–UAVid) contradicts it | Withdrawn | Corrected here |
| 17 | "RemoteCLIP does better because it was asked with a satellite prompt" | The bare word gives the same gain | Corrected | Corrected here |
| 18 | "Overhead objects are too small for the detector" | Measuring size in OWLv2's input: 32 px overhead vs 20 px drone | Withdrawn; lack of real detail is an untested possibility | Corrected here |
| 19 | "10 vs 79" for xView cars came partly from keeping only 3.9% of them (16 px minimum) | Re-scoring at 8 px | Both sizes reported: 33 vs 70 at 8 px (OWLv2) | The headline gap shrinks |
| 20 | "OWLv2 scores overhead boxes low because it doesn't match them to the words" | Taking the score apart (6.17) | Mostly the word-independent part | Corrected; OWLv2's match with the object's own word is nearly the same for small-vehicle, car and truck |
| 21 | "OWLv2 isn't confident overhead" offered as the reason for low AP50 | AP50 depends only on ranking; objects had not been compared with background | Object-vs-background test added (6.19) | Reason restated: objects rank below false alarms |
| 22 | Detector gap on DOTA reported without saying that half the tiles contain no vehicles | Same test | Both versions reported (6.19) | OWLv2's DOTA gap is not clear on images that contain the class |

---

## 9. Limitations and threats to validity

| Limitation | What we did | Status |
|---|---|---|
| **16 px minimum size.** It keeps 76–90% of DOTA and VisDrone boxes but only 4.9% of xView train cars (3.9% in validation), and 41–54% of xView buses and trucks | Detectors re-scored at 8 px (6.11): the car gap shrinks, other categories barely change. The crop results (drift, naming) still use 16 px | Partly addressed |
| **Empty images.** AP50 depends on how many images without the class a set has. DOTA and xView have many, VisDrone almost none | Detectors re-scored on images that contain the class (6.19). The found and named rates, C1 and the crop results count objects only, so they are not affected; the SAM pipeline's AP50 was not re-scored | Partly addressed |
| **Domain equals dataset.** Sensor, resolution, location, year and labelling change together with platform | Same-platform baseline and shrinking test (6.9) | Partly addressed; causes not separated |
| Viewing angle and altitude | None of our data separates them | Open; UAVDT is future work |
| Category definitions differ between datasets | Per-category reporting; matches called approximate | Stated |
| Small sample, one seed (paper) | Larger samples and 20 seeds (6.8) | Addressed for these datasets |
| One prompt (paper) | Five templates and their average (6.10) | Addressed for crops; detectors planned (Step 2) |
| Crop classification is not detection (paper) | Three detection pipelines (6.11) | Addressed |
| **Fine-tuned model's test images.** Split by image; 1,284 of 1,294 test images share a file-name group with training images | Stated | Open: its drone results may be optimistic |
| **RemoteCLIP's training data** includes DOTA and VisDrone, and iSAID, which uses DOTA images. Its paper does not say whether test images were left out | Documented from its Table I | Open: it may have seen some of our images |
| RemoteCLIP and CLIP B/32 differ in size and patch size | CLIP ViT-L/14 added (6.14) | Partly addressed |
| xView chips cannot be grouped by scene | Chips treated as independent; train and validation may overlap in location | Open; DOTA's scene split is the cleaner test for the adapter |
| Six categories | Correlations are descriptive | Stated |
| Detectors are small (OWLv2 B/16, Grounding DINO tiny) | 4 GB GPU; the adapter (6.18) is the only trained part, on OWLv2 | Stated |
| SAM pipeline used 120–300 images per set | Seeded subset | Stated |
| DOTA crops are clumpy (paper: 68–119 images per class, up to 43 crops from one image) | Whole-image resampling; 308–399 images per class in the larger sample | Addressed |
| Drone vehicles come from VisDrone and buildings from UAVid; the UAVid copy is 960×540, with boxes built from masks | Per-category reporting | Stated |
| Three duplicate crop pairs from overlapping xView chips | Kept separate | Stated (also in the paper) |
| JPEG decoding differs slightly from August | Median cosine 0.993–0.999 to the old embeddings for VisDrone and xView (DOTA and UAVid identical); a few crops as low as 0.88 | Small next to the reported effects |
| Centroids describe only the centre of each cloud | Spread-normalised ratio reported alongside | Open |

---

## 10. Conclusion and future work

### 10.1 Conclusion (you may adapt this for the report)

We asked whether vision-language models place the same object category in the same part of their meaning space when it is seen from overhead and from a drone, and whether that goes with a loss of recognition.

1. **The categories move.** Every qualitative claim of our paper held with up to 5,000 crops per category and domain and in at least 19 of 20 repeated samples.
2. **What moves them is only partly the platform.** For CLIP B/32 and RemoteCLIP, DOTA–VisDrone drift is no larger than the drift between two overhead datasets. For xView, much of the drift goes away when drone crops are shrunk to overhead size. Sensor, location, labelling and viewing angle remain mixed together.
3. **The loss appears in real detectors too, though its size depends on how it is measured.** OWLv2 and Grounding DINO score lower overhead in all six categories on all images. The car gap depends strongly on the minimum box size. On images that contain the class, OWLv2's DOTA gap is no longer clear, while the xView gap and Grounding DINO's gap remain large.
4. **For OWLv2, the main problem is ranking, not missing boxes.** A suitable box usually exists overhead, but false alarms often score higher. For small vehicles, cars and trucks, a word-independent part of the score is the larger factor; for buses, the match with the word. Drift size is not a reliable predictor of detection loss.
5. **Overhead detection can be improved.**
   - Everyday wording raises DOTA–VisDrone AP50 by about 12–14 points overhead, at no cost, but helps drone images about as much.
   - A small adapter trained on overhead images raises DOTA AP50 from 42 to 63 (53 to 67 on images that contain the class) and part of xView, but harms drone images. It is useful when the image type is known.

**In one sentence:** the category drift we measured is real, but it does not by itself explain the overhead–drone gap. In our tests object size and detail go with much of the crop gap, and for OWLv2 the detection gap is mostly a ranking problem, with false alarms scoring above true objects and, on DOTA, many of them on images without vehicles. A small adapter clearly raises overhead detection on DOTA, but it is specific to overhead images.

### 10.2 What we did not do

- Zooming into image tiles.
- Viewing angle and altitude (UAVDT or other same-scene data).
- Larger detectors, or a trained Grounding DINO.
- A crop-level analysis of small (8–16 px) xView cars, and an adapter trained with an 8 px minimum.
- One adapter that works on both platforms.

### 10.3 Future work

Reducing false alarms on empty images; zooming and slicing; viewing angle and altitude; an adapter trained on both domains or chosen per image; a minimum box size matched to each dataset; a remote-sensing model not trained on our datasets; measures of cloud shape.

---

## 11. Questions an examiner might ask

**"Isn't any two samples' average different? Why is non-zero drift interesting?"**
It isn't on its own, and that's why we ran the permutation test. Drift beat all 2,000 random reshufflings in every case.

**"Your cosine numbers look tiny (0.03–0.18). Is that meaningful?"**
Embeddings live on a sphere where everything is fairly close, so absolute values are small. The meaningful comparison is with the gap between categories: drift is 1.5–2.3 times larger.

**"RemoteCLIP has less drift, so it's better for aerial work, right?"**
Not necessarily. Part of its lower drift is tighter clustering. In the paper, after normalising by spread, it is clearly lower only for two categories, and with the paper's prompt it recognises overhead objects no better than CLIP: it calls most vehicles buildings. Its recognition improves with other prompts (6.10).

**"Did you test a detector?"**
The paper didn't; it tested ground-truth crop classification. Since then we have run OWLv2, Grounding DINO, and SAM regions named by CLIP or RemoteCLIP. OWLv2 and Grounding DINO score lower overhead in all six categories.

**"Why do models fail on overhead images?"**
We know part of it. OWLv2 usually has a well-placed box overhead, but ranks it below false alarms (6.19). For small vehicles, cars and trucks, that is more about a part of the score that doesn't use the words than about the words; for buses it is the words. On DOTA many of the false alarms are on images with no vehicles. On xView, our SAM pipeline outlines a similar share of objects but loses most at naming. In the crop tests, much of the xView drift, and between a quarter and a half of the accuracy gap, goes with smaller, less detailed objects. We have not isolated the rest: sensor, location, labelling and viewing angle all change together.

**"Is the DOTA gap real, or just because many DOTA tiles are empty?"**
For OWLv2, mostly the second: on images that contain the class the mean gap is +0.9 [−5.0, 5.2], not clear. For Grounding DINO (+24) and for xView (+35 for OWLv2), the gap remains. We report both versions.

**"How did you try to improve it, and did it work?"**
Two ways. Everyday wording (for example "car" instead of "small vehicle") raised DOTA–VisDrone AP50 by about 12–14 points overhead, and about as much on drone images. A small adapter trained on overhead images raised DOTA from 42 to 63, but lowered drone AP50, so it only suits images known to be overhead. Zooming in and viewing angle are future work.

**"Isn't the adapter just trained on the test data?"**
No. It was trained on DOTA scenes and xView train chips outside the test sets, and its settings were chosen on separate development images. DOTA's split is by scene; xView chips can't be separated by scene, so some locations may overlap.

**"Why does the adapter hurt drone images?"**
We have not isolated it. It was fitted to overhead images, including a correction to OWLv2's word-independent score, one of the parts that differ between the platforms (6.17, 6.19). We would train one for both domains, or pick by image type, next.

**"Can you say altitude causes the drift?"**
No. We did not test it, and the paper doesn't claim it. The datasets differ in sensor, resolution, location and labelling as well. For CLIP B/32 and RemoteCLIP, DOTA–VisDrone drift is no larger than DOTA–xView drift, and both of those are overhead.

**"Your paper used only 300 crops. Would more change the answer?"**
Not the conclusions. With up to 5,000 crops per category and in 20 repeats of the 300-crop design, every qualitative claim we re-tested held. Some drift values moved, mostly by 9–15%.

**"So is it just resolution?"**
No. Shrinking drone crops removes 60–68% of CLIP's xView drift, but only 26–54% of the accuracy gap, depending on model and metric. Shrinking removes detail as well as size, so it cannot separate the two.

**"Is RemoteCLIP really no better than CLIP overhead?"**
It depends on the prompt. With "a photo of a {}" it is worse on the xView task. With "a satellite photo of a {}" (44.1%), or just the bare word (44.0%), it beats CLIP's best (38.0%).

**"Is RemoteCLIP better because of remote-sensing training?"**
We can't isolate that. It has lower raw drift than a general model of the same architecture, but its training included drone data and two of our datasets.

**"Why are your xView car results based on so few objects?"**
Our 16 px minimum keeps only 4–5% of xView car boxes, because most are about 10 px wide. We re-scored the detectors at 8 px: OWLv2's car AP50 becomes 33 overhead vs 70 drone, instead of 10 vs 79. Overhead is still lower in every category.

**"Why fine-tune only the last layers?"**
To adapt the model to drone imagery cheaply on a 4 GB GPU while keeping its general knowledge, and with the text side frozen so the text addresses stay identical to CLIP's.

**"How do you know the saved embeddings match the crops you describe?"**
We replayed the deterministic crop extraction, re-encoded every crop, and matched each one to its saved row. With the original JPEG library, every row matches to floating-point precision.

**"Why resample whole images, not individual crops?"**
Crops from the same image share lighting, camera and scene, so they aren't independent. Treating them as independent would make the error bars look falsely narrow.

---

## 12. Where everything lives

For reviewing the code, use [CODE_GUIDE.md](CODE_GUIDE.md). It links every result to its script and shows where the main ideas are.

| What | Where |
|---|---|
| Crop extraction, label mappings, VisDrone split | `src/dataset.py` |
| Model loading and encoding, fine-tuning helpers | `src/embeddings.py` |
| Crop lists, tasks and model names for the October analyses | `src/crop_sets.py`, `src/stats.py` |
| CLIP vs RemoteCLIP, DOTA vs VisDrone | `experiments/paper/run_remoteclip_vs_clip.py` → `results/remoteclip_vs_clip/` |
| Fine-tuning and three-way comparison | `notebooks/04_finetune_visdrone_clip.ipynb` |
| xView vs VisDrone; UAVid buildings | `experiments/paper/run_xview_vs_visdrone.py`, `experiments/paper/run_uavid_building.py` → `results/xview_vs_visdrone/` |
| Crop manifests | `experiments/paper/build_crop_manifests.py` → `results/crop_manifests/` |
| Permutation tests and bootstrap | `experiments/paper/drift_stats.py` → `results/drift_stats/` |
| Crop classification and A_c/Δm_c | `experiments/paper/classify_crops.py` → `results/classification/` |
| Joined table and correlations | `experiments/paper/join_results.py` → `results/joined/` |
| Paper figures | `final_premst_results/` (`make_final_figures.py`) |
| Midsem plots (yardstick, drift ratio, PCA/t-SNE) | `scripts/plots/` → `results/category_yardstick/`, `results/pca_tsne/` |
| Superseded results (don't cite) | `results/archive/` |
| The submitted paper | `docs/paper/RAIT_paper_submitted.pdf` |
| Facts for the paper | `docs/paper/PROJECT_FACTS_FOR_PAPER.md`, `docs/paper/CLARIFICATIONS_FOR_PAPER.md`, `results/paper_facts/` |
| Paper edit instructions | `docs/paper/RAIT_PAPER_CORRECTIONS.md`, `docs/paper/RAIT_PAPER_NEW_RESULTS.md` |
| Working log and project rules | `docs/PROJECT_CONTEXT.md` |
| Full technical extraction (Sept) | `docs/TECHNICAL_REPORT.md` |
| Midsem material | `docs/midsem/` |
| How the October numbers were made | `results/NEW_EXPERIMENTS_2026-10.md` |
| How the November numbers were made (full scale, controls, detection) | `results/NEW_EXPERIMENTS_2026-11.md` |
| Full-scale box pools, encoding, drift re-test | `src/full_scale.py`, `experiments/full_scale/build_full_pools.py`, `experiments/full_scale/encode_full_scale.py`, `experiments/full_scale/drift_full_scale.py` → `results/full_scale/` |
| Same-domain baseline; resolution and prompt controls | `experiments/full_scale/same_domain_baseline.py`, `experiments/full_scale/controls_a5.py` → `results/full_scale/` |
| Detection benchmark and scorer | `src/detection_data.py`, `src/detection_eval.py`, `experiments/detection/build_detection_sets.py` |
| OWLv2 / Grounding DINO runs and scores | `experiments/detection/run_detectors.py`, `experiments/detection/eval_detection.py` → `results/detection/` |
| SAM + CLIP / RemoteCLIP detector | `experiments/detection/sam_pipeline.py` → `results/detection/` |
| Drift in OWLv2's space; drift vs detection loss | `experiments/detection/drift_detection_link.py` → `results/detection/` |
| November presentation figures | `scripts/plots/make_november_figures.py` → `results/figures_2026-11/` |
| Object-level margin vs detection (C1) | `experiments/detection/object_level.py` → `results/detection/object_level.md`, `object_table.csv.gz` |
| CLIP ViT-L/14 comparison (C2) | `experiments/full_scale/encode_full_scale.py --model clip_l14`, `experiments/full_scale/same_backbone.py` → `results/full_scale/same_backbone.md` |
| Detection re-scored at an 8 px minimum | `experiments/detection/rescore_min_size.py` → `results/detection/min_size_rescore.md` |
| Better wording (Step 2) | `experiments/improvement/prompt_search.py` → `results/detection/step2_prompts.md` |
| Score parts and trained adapter (Step 3) | `experiments/improvement/adapter_owl.py`, `src/adapt_data.py`, `src/owl_open.py` → `results/detection/step3_*.md` |
| Objects against background; images with the class (6.19) | `experiments/improvement/object_vs_background.py` → `results/detection/object_vs_background.md`, `images_with_class.md` |
| October fact checks (saved 2 Dec) | `experiments/paper/paper_facts_extra.py` → `results/paper_facts/` |
| Numbers quoted here; self-checks | `scripts/audit/quoted_numbers.py` → `results/quoted_numbers.*`, `scripts/audit/run_checks.py` |
| Step 0, 2 and 3 figures | `scripts/plots/make_improvement_figures.py` → `results/figures_2026-12/` |
| Blur / colour control with placebo (C3) | `experiments/full_scale/controls_quality.py` → `results/full_scale/controls_quality.md` |
| Environment | `environment.yml`, `requirements.txt` (conda env `hf`, Python 3.9) |

Large files are not in git: `data/`, `embeddings/` and `models/`.

---

## 13. Timeline of changes

| Date (2026) | What happened |
|---|---|
| Before Aug | Phase-1 on Lightning AI: CLIP B/32, whole images, model-guessed labels; drift first observed |
| 13 Aug | Moved to a local laptop; `hf` environment; Phase-1 reproduced locally |
| 14 Aug | Cross-model PCA comparison found invalid; redone with one model per comparison and ground-truth labels; `src/` modules written |
| 19 Aug | SAM integration with the teammate's work planned; bicycle mapping bug fixed |
| 19–20 Aug | Train/test leakage found and fixed (80/20 held-out split); three-way comparison re-run |
| 20 Aug | xView (streamed) and UAVid integrated; four-category comparison |
| 21–22 Aug | Mid-semester presentation; yardstick, drift-ratio, normalised and PCA/t-SNE plots |
| 19–21 Sep | Technical report; all numbers re-verified; final paper figures |
| early Oct | Laptop reset #1; new repo `Caebyr/Capstone-New`; environment rebuilt |
| 12 Oct | RAIT paper reviewed; corrections list; crop manifests, permutation tests, bootstrap, crop classification, A_c/Δm_c |
| 13–14 Oct | Fact sheet; original environment recovered; JPEG-decoder cause found; crop identity proven exact |
| by 19 Oct | Paper submitted to RAIT 2027 (under review) |
| 25 Nov | Laptop reset #2; `hf` environment rebuilt and verified; October work committed and pushed; repository cleaned up and reorganised |
| 25–26 Nov | Full-scale pools and encoding; paper claims re-tested at full scale and over 20 seeds; same-domain baseline; resolution and prompt controls |
| 25–26 Nov | Detection benchmark; OWLv2 and Grounding DINO; found-vs-named analysis; SAM + CLIP/RemoteCLIP detector; drift in OWLv2's space |
| 26 Nov | Object-level margin test (C1); CLIP ViT-L/14 same-backbone control (C2); blur / colour control with placebo (C3); RemoteCLIP training-data overlap documented |
| 30 Nov | November statements re-checked against the result files; errors corrected; C1 re-run, C3 intervals and 8 px re-scoring (Step 0) |
| 30 Nov – 1 Dec | Better wording (Step 2); score parts and trained adapter (Step 3); write-up, figures and conclusion (Step 5) |
| 1 Dec | Objects against background, and images with the class (6.19); conclusion corrected |
| 2 Dec | Code audit: experiment scripts grouped in `experiments/`, one-off check code saved, `CODE_GUIDE.md` added |

---

## 14. Prompt for writing the report

**How to use it:** open an AI assistant, attach **this file** and the submitted paper (`docs/paper/RAIT_paper_submitted.pdf`), and the college report template if there is one. Copy everything in the box, fill in the two blanks at the top, and send it. Do one chapter at a time.

```text
You are helping our team write our capstone project report.

Chapter I want now: [WRITE CHAPTER NAME HERE]
Report format or template rules: [PASTE RULES HERE, OR WRITE "NONE"]

PROJECT
CPG No. 141, Thapar Institute of Engineering and Technology, Patiala.
Mentor: Dr. Geeta Kasana.
Team: Anoop Singh Sachdev, Arnav Gupta, Kabir Oberoi, Khushpreet Kaur, Siddhant Saxena.
Topic: how vision-language embeddings of the same object category shift between
overhead and UAV (drone) imagery, and whether that goes with a loss of recognition
and detection. Our paper has been submitted to RAIT 2027 and is under review.

SOURCES
1. PROJECT_EXPLAINED.md (attached). Use this for all November work.
2. RAIT_paper_submitted.pdf (attached). Use this for the paper's own results and wording.
Do not use README.md or NEW_EXPERIMENTS_2026-11.md as sources; this file is the reference.
If the sources disagree or something is missing, stop and ask me. Never fill a gap yourself.

READ FIRST
Section 0 of PROJECT_EXPLAINED.md. Everything listed in 0.1 is ready: write it, with
its limits stated. Never write anything listed in Section 0.3. Anything not in the
sources is future work or must be marked [CHECK WITH TEAM].

RULES
1. Copy numbers exactly. After each number, add its source in brackets, for example
   [PE 6.11] or [Paper, Table II]. I will remove these at the end.
2. Do not invent numbers, results, citations, dates, or details of what we did.
   For related work, cite only references that appear in the paper or in Section 0.4
   (marked [CHECK PAPER]), or write [CITATION NEEDED].
3. Keep the paper's results (300 crops per category and domain) separate from the
   November results (up to 5,000). Say which one each number comes from.
4. Use "cross-domain drift" or "associated with the change of domain". Do not say
   altitude, viewing angle or platform causes the drift.
5. Use "ground-truth crop classification" for CLIP naming crops, and "detection" or
   AP50 only for OWLv2, Grounding DINO and the SAM pipeline.
6. State the important limits where the result appears, especially: the 16 px
   minimum keeps only about 4-5% of xView cars, so always give detector results for
   cars at both 16 px and 8 px; OWLv2's DOTA gap must be given on all images and on
   images that contain the class (6.19); platform changes together with
   dataset; correlations use few categories; RemoteCLIP trained on DOTA and VisDrone;
   the fine-tuned model's test images share file-name groups with its training images.
7. Base the conclusion on Section 10.1. Do not make it stronger: no "closed the gap",
   no "low confidence causes the low AP50",
   no cause that we did not test.
8. Write in clear, formal academic English. Explain each technical term once.
   Use our own explanations; do not copy sentences from other papers.

SUGGESTED CHAPTERS
1. Introduction: problem, motivation, objectives, scope
2. Literature survey
3. Background: embeddings, CLIP, open-vocabulary detection, drift measures
4. Datasets and models
5. Methodology: crops, drift, statistics, classification, detection benchmark, SAM pipeline
6. Results I: the submitted paper
7. Results II: larger samples, baseline, shrinking and prompt tests
8. Results III: detection
9. Improvement experiments (6.16 wording, 6.17 score parts, 6.18 adapter),
   and 6.19 objects against background
10. Limitations, mistakes found and corrected
11. Conclusion and future work (Section 10)

BEFORE WRITING
Tell me in at most 10 lines: what you will cover, which results you will use,
and anything you need from me. Wait for my reply.

AFTER WRITING
List (a) every number used with its source, (b) every [CHECK WITH TEAM] and
[CITATION NEEDED] mark, (c) anything you were unsure about.
```

**All chapters can now be written in full.**
