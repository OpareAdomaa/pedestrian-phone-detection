# Pedestrian Mobile Phone Detection with YOLO and OpenCV

A computer vision tool that analyses a photo of a busy pedestrian street. It detects people and mobile phones, links each phone to the person who appears to be holding it, and reports an estimated number of people with a visible phone.

It uses a pretrained Ultralytics YOLO model (no custom training) and OpenCV, and this README reports results honestly, including where the method fails.

> **Status:** small exploration, tested on a single image. On that image the system found 1 of about 5 visible phones and produced 1 false positive (a water bottle). See [Results](#results) and [Limitations](#limitations).

![Annotated result](results/street_crowd_result_preview.jpg)

*Green: person linked to a detected phone. Blue: other people. Red: detected phones. The full-resolution output is [`results/street_crowd_result.jpg`](results/street_crowd_result.jpg).*


## Problem statement
Phone use while walking is a common sight in busy cities, and it is relevant to pedestrian safety and urban planning. Counting it by hand from photos is slow. This project explores whether an off-the-shelf object detector can:

1. find the people in a crowded street scene,
2. find the phones they are holding, and
3. combine the two to estimate how many people are visibly holding a phone, without wrongly counting each phone as a separate person, and without overclaiming what a single photo can show.

## Objectives
- Detect all visible people in a high-resolution street image.
- Detect visible mobile phones.
- Link each phone to at most one person using a simple, explainable rule.
- Draw labelled bounding boxes and display the totals: people, phones, and estimated phone users.
- Measure and document the results and limitations honestly.

## Technologies

| Library | Role |
|---|---|
| [Ultralytics YOLO](https://docs.ultralytics.com/) (`yolo26m.pt`) | Pretrained object detector trained on the COCO dataset, which includes the classes `person` (0) and `cell phone` (67) |
| [OpenCV](https://opencv.org/) | Image loading, drawing boxes and labels, display window, saving results |
| [PyTorch](https://pytorch.org/) / torchvision | Runs the YOLO network. `torchvision.ops.nms` merges duplicate phone boxes. |
| Python 3 (`argparse`, `os`) | Command-line interface and file handling |

Developed and tested with Python 3.14, Ultralytics 8.4.253, PyTorch 2.16 (CPU) and OpenCV 5.1.

## Installation

```bash
git clone https://github.com/OpareAdomaa/pedestrian-phone-detection.git
cd pedestrian-phone-detection
python -m venv venv
# Windows:  .\venv\Scripts\Activate.ps1
# macOS/Linux:  source venv/bin/activate
pip install -r requirements.txt
```

The model weights (`yolo26m.pt`, about 42 MB) are downloaded automatically by Ultralytics the first time the script runs.

## Usage
```bash
python phone_detection.py --source images/street_crowd.jpg
```

The script prints the detections and totals, saves the annotated image to `results/<name>_result.jpg`, and opens a preview window. Press any key, or close the window, to exit.

| Option | Default | Meaning |
|---|---|---|
| `--source` | (required) | Path to the input image |
| `--model` | `yolo26m.pt` | YOLO weights to use |
| `--conf` | `0.25` | Minimum confidence for people |
| `--phone-conf` | `0.15` | Minimum confidence for phones |
| `--imgsz` | `1280` | Inference size for the person pass |

## How it works
```
image ─┬─► person pass: whole image, imgsz 1280, conf ≥ 0.25 ──────────────┐
       │                                                                   ├─► association ─► counts ─► drawing ─► window + saved image
       └─► phone pass: 1600 px tiles (400 px overlap), imgsz 1024,         │
           conf ≥ 0.15, duplicate boxes merged with NMS ───────────────────┘
```

**1. Person detection.** YOLO runs once on the whole image, keeping only the `person` class.

**2. Phone detection on tiles.** Phones are tiny in an 8064 × 6048 photo. When YOLO shrinks the whole image to its input size, the phones become a few pixels across and disappear. So the image is cut into overlapping 1600 × 1600 px tiles, each tile is analysed separately, and the boxes are shifted back to full-image coordinates. The same phone can appear in two overlapping tiles, so non-maximum suppression (NMS) keeps only the best box.

**3. Person–phone association.** For each phone:

- A person is a *candidate* if at least **50% of the phone box** lies inside their box.
- If there are several candidates (overlapping people), the phone goes to the person containing the largest share of it. On a tie, it goes to the person whose box centre is horizontally closest to the phone.
- If there are no candidates, the phone is counted but left *unlinked*.
- Each phone is linked to at most one person. A person with two phones counts as **one** phone user.

**Estimated visible phone users** = the number of distinct people with at least one linked phone. The phone count and the user count are therefore kept separate.

The labels deliberately say **"phone visible"**. A still image cannot show whether someone is texting, calling, taking a photo or simply carrying their phone.

## Results

Test image: [`images/street_crowd.jpg`](images/street_crowd.jpg), 8064 × 6048 px (see [image credit](#image-credit)).

### Model output (actual run)

| Measure | Value |
|---|---|
| People detected | 39 |
| Phones detected | 2 |
| Estimated visible phone users | 2 |
| Phones not linked to a person | 0 |
| Runtime (CPU only, no GPU, Intel laptop) | ≈ 70 s for one image (measured on a few runs; varies by machine) |

![Close-up of the centre of the result](results/street_crowd_result_detail.jpg)

### Manual check (visual inspection)

The phones were checked by eye against the original photo. Only phones that are clearly visible in the foreground and midground are counted. People on the distant library steps are too small to judge.

| Person | Visible phone? | System result |
|---|---|---|
| Woman with patterned backpack | Yes, in hand | **Detected** (0.17), correctly linked ✓ |
| Woman in brown jacket | Yes, in both hands, partly covered | Missed |
| Man in suit | Yes, looking at it | Missed |
| Woman in black top near the bus | Yes, looking at it | Missed |
| Woman pushing a stroller | Probably: a flat blue object on the stroller handle that looks like a phone in a case | Missed |
| Small water bottle carried by the woman in the brown jacket | **Not a phone** | Detected as a phone (0.62). It overlaps the box of the man in a black coat walking behind her, so **he** was counted as a phone user. That's two errors: wrong object and wrong person. ✗ |

**Summary of the manual check:** 4 clearly visible phones plus 1 probable one. The system found 1 and produced 1 false positive. So the reported "2 phone users" is 1 correct and 1 wrong, and 3–4 phone users were missed. This check is one person's visual judgement, not a formal annotation, and only covers the foreground and midground.

**People count:** The 39 people are the model's output and have **not** been counted manually. In the result image, the large foreground figures are reliably boxed. Some distant people on the steps are missed, and a few boxes overlap.

### What was tried before settling on these settings

All of these are actual runs on the same image:

| Setup | People | Phones found | Real phones among them |
|---|---|---|---|
| `yolo26n`, whole image, imgsz 640, conf 0.25 | 11 | 0 | 0 |
| `yolo26n`, whole image, imgsz 1280, conf 0.25 | 30 | 0 | 0 |
| `yolo26s`, whole image, imgsz 1280, conf 0.25 | 35 | 0 | 0 |
| `yolo26m`, whole image, imgsz 1280, conf 0.25 | 39 | 0 | 0 |
| `yolo26m`, whole image, imgsz 1280, conf 0.10 | 57 | 1 | 0 (the bottle) |
| `yolo26m`, tiles, 200 px overlap | 39 | 1 | 0 (the bottle) |
| **`yolo26m`, tiles, 400 px overlap (final)** | **39** | **2** | **1** |
| `yolo26m`, tiles, 800 px overlap | — | 1 | 0 (the bottle) |

The 400 px overlap was chosen after seeing these results on this one image. The real phone is only found when the tile edges happen to fall in the right place. This shows how fragile the detection is, not that 400 px is a generally better setting.

## Limitations

- **Phones are hard for a general detector.** In the test image, most visible phones were missed. They are small, often covered by fingers, and seen edge-on. A plausible (untested) explanation is that phones in COCO training images are often larger and more clearly visible than in a wide street shot.
- **Confident false positives.** A small bottle was labelled "phone" with higher confidence (0.62) than the real phone (0.17). A lower threshold catches more phones but also more objects that aren't phones.
- **Sensitive to tiling.** Whether a phone is found depends on where the tile edges fall.
- **Association is geometric, not semantic.** "Phone box inside person box" doesn't mean that person holds it. In crowds, an object carried by one person can sit inside the box of someone behind them. This happened in the test image: the woman's bottle was linked to the man walking behind her.
- **Activity can't be inferred.** The output is people with a *visible phone*, not texting, calling or being distracted.
- **Tuned on one image.** The settings were chosen on the single test image, so results on other images will differ.
- **Speed.** About 70 s per image on a CPU, which is too slow for real-time video without a GPU or a different design.

## Possible future improvements
- Fine-tune the detector on a dataset of handheld phones in street scenes. This is the change most likely to improve phone recall.
- Use a pose model to find hands and wrists, and check for phones near the hands rather than anywhere in the person box.
- Evaluate on several labelled images and report precision and recall instead of a single manual check.
- Run on a GPU and extend to prerecorded video, with tracking so each person is counted once.

## Project structure
```
pedestrian-phone-detection/
├── phone_detection.py     # the application
├── requirements.txt
├── images/street_crowd.jpg
└── results/               # annotated outputs (full size, preview, close-up)
```

## Image credit
Test photo: ["Fifth Avenue crossing in front of the New York Public Library, New York City, October 2025"](https://commons.wikimedia.org/wiki/File:Fifth_Avenue_crossing_in_front_of_the_New_York_Public_Library,_New_York_City,_October_2025.jpg) by NevinThompson, Wikimedia Commons, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

The annotated images in `results/` are adaptations of this photo (bounding boxes, labels and crops added) and are shared under the same CC BY-SA 4.0 licence. The photo is used only as test data for a technical demonstration and implies nothing about any individual shown.