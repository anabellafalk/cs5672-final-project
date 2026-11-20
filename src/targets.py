"""Pick one target object per image in the subset.

For each image: split each non-background class into separate blobs,
keep blobs that are 2-30% of the image and not cut off on 2+ edges,
and choose the largest one as the target.

Outputs:
  - {DRIVE_DIR}/target_masks/<image_id>.png   (255 = target pixels)
  - outputs/targets.json                       (one row per kept image)
"""
import json
import os
from collections import Counter

import numpy as np
from PIL import Image
from scipy import ndimage
from transformers import AutoConfig

from src.config import ADE_ROOT, DRIVE_DIR, OUTPUTS, MODEL_NAME
from pathlib import Path
### tmp
# Project root
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# ADE20K dataset
# ADE_ROOT = PROJECT_ROOT / "data" / "ADEChallengeData2016"
# OUTPUTS = PROJECT_ROOT / "outputs" 


MIN_FRAC, MAX_FRAC = 0.02, 0.30   # target size as a fraction of the image
MAX_EDGES_TOUCHED = 1             # reject blobs cut off on 2+ image edges

# Background ("stuff") classes that shouldn't be targets
STUFF = ["wall", "building", "sky", "floor", "tree", "ceiling", "road", "grass",
         "sidewalk", "earth", "mountain", "plant", "water", "sea", "field", "sand",
         "river", "hill", "path", "stairs", "stairway", "runway", "land", "rock",
         "fence", "railing", "snow", "dirt track", "skyscraper", "window", "windowpane", "base"]

MASK_DIR = f"{DRIVE_DIR}/target_masks"      # OUTPUTS / "target_masks"


def load_labels():
    """ADE20K class names indexed 0-149, the same way DPT outputs them."""
    id2label = AutoConfig.from_pretrained(MODEL_NAME).id2label
    labels = {int(k): v.strip().lower() for k, v in id2label.items()}
    name2id = {v: k for k, v in labels.items()}
    return labels, name2id


def pick_target(gt, stuff_ids):
    """gt: (H, W) array of class ids 0-149, -1 = unlabeled.
    Returns the best target blob as a dict, or None if nothing qualifies."""
    H, W = gt.shape
    best = None
    for c in np.unique(gt):
        if c < 0 or c in stuff_ids:
            continue
        comps, _ = ndimage.label(gt == c)            # split class into separate blobs
        for i, sl in enumerate(ndimage.find_objects(comps), start=1):
            if sl is None:
                continue
            comp = comps == i
            area = int(comp.sum())
            if not (MIN_FRAC <= area / (H * W) <= MAX_FRAC):
                continue
            y0, y1 = sl[0].start, sl[0].stop - 1
            x0, x1 = sl[1].start, sl[1].stop - 1
            edges = (y0 == 0) + (y1 == H - 1) + (x0 == 0) + (x1 == W - 1)
            if edges > MAX_EDGES_TOUCHED:
                continue
            if best is None or area > best["area"]:
                best = {"class_id": int(c), "mask": comp, "area": area,
                        "bbox": [int(x0), int(y0), int(x1), int(y1)]}
    return best


def main():
    labels, name2id = load_labels()
    missing = [n for n in STUFF if n not in name2id]
    if missing:
        print("WARNING: stuff names not found in ADE20K labels:", missing)
    stuff_ids = {name2id[n] for n in STUFF if n in name2id}

    subset = json.load(open(f"{OUTPUTS}/subset_ids.json"))
    os.makedirs(MASK_DIR, exist_ok=True)

    targets, skipped = [], []
    for img_id in subset:
        gt = np.array(Image.open(f"{ADE_ROOT}/annotations/validation/{img_id}.png")).astype(np.int64) - 1
        best = pick_target(gt, stuff_ids)
        if best is None:
            skipped.append(img_id)
            continue

        Image.fromarray(best["mask"].astype(np.uint8) * 255).save(f"{MASK_DIR}/{img_id}.png")
        H, W = gt.shape
        targets.append({
            "image_id": img_id,
            "target_class_id": best["class_id"],
            "target_class": labels[best["class_id"]],
            "area_frac": round(best["area"] / (H * W), 4),
            "bbox": best["bbox"],          # x0, y0, x1, y1
        })

    with open(f"{OUTPUTS}/targets.json", "w") as f:
        json.dump(targets, f, indent=1)

    print(f"{len(targets)} images with a target, {len(skipped)} skipped")
    print("Most common target classes:")
    for name, n in Counter(t["target_class"] for t in targets).most_common(15):
        print(f"  {name:20s} {n}")


if __name__ == "__main__":
    main()