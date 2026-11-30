import os, io, csv, random, zipfile
from collections import Counter
import numpy as np
from PIL import Image
import sys
sys.path.insert(0, os.path.dirname(__file__))
from src.nighttime.night_data import load_label_trainids, SEED, N_SAMPLES, DROPPED_TRAINIDS  # keep the same module as night

# --- edit these ---
ZIP_DIR  = os.path.expanduser("/Users/anabellafalk/cs5672/cs5672-final-project")          # where the two zips are
IMG_ZIP  = f"{ZIP_DIR}/leftImg8bit_trainvaltest.zip"
GT_ZIP   = f"{ZIP_DIR}/gtFine_trainvaltest.zip"
RAW_DIR  = "data/cityscapes_raw"                       # extracted val only
OUT_DIR  = "data/cityscapes_day_1024x512"              # resized sample
SIZE     = (1024, 512)

def extract_val():
    """Extract only val images and labelIds labels (skips train, test, instanceIds, color, polygons)."""
    for zpath, keep in [(IMG_ZIP, lambda n: n.startswith("leftImg8bit/val/") and n.endswith("_leftImg8bit.png")),
                        (GT_ZIP,  lambda n: n.startswith("gtFine/val/") and n.endswith("_gtFine_labelIds.png"))]:
        with zipfile.ZipFile(zpath) as z:
            members = [n for n in z.namelist() if keep(n)]
            print(f"{os.path.basename(zpath)}: extracting {len(members)} files")
            for n in members:
                z.extract(n, RAW_DIR)

def stem_of(img_path):
    return os.path.basename(img_path).replace("_leftImg8bit.png", "")

def build_sample(n=N_SAMPLES, seed=SEED):
    pairs = []
    img_root = f"{RAW_DIR}/leftImg8bit/val"
    for city in sorted(os.listdir(img_root)):
        for f in sorted(os.listdir(f"{img_root}/{city}")):
            if f.endswith("_leftImg8bit.png"):
                s = f.replace("_leftImg8bit.png", "")
                pairs.append((s, city))
    print("val images found:", len(pairs), "(expected 500)")
    rng = random.Random(seed)
    chosen = sorted(rng.sample(pairs, n))

    os.makedirs(f"{OUT_DIR}/images", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/labels", exist_ok=True)
    rows = []
    for s, city in chosen:
        img = Image.open(f"{img_root}/{city}/{s}_leftImg8bit.png").convert("RGB")
        lbl = Image.open(f"{RAW_DIR}/gtFine/val/{city}/{s}_gtFine_labelIds.png")
        assert img.size == (2048, 1024) and lbl.size == (2048, 1024), (s, img.size, lbl.size)
        img.resize(SIZE, Image.LANCZOS).save(f"{OUT_DIR}/images/{s}.png")
        lbl.resize(SIZE, Image.NEAREST).save(f"{OUT_DIR}/labels/{s}_labelIds.png")   # nearest: no blended class IDs
        rows.append((f"{OUT_DIR}/images/{s}.png", f"{OUT_DIR}/labels/{s}_labelIds.png", city))

    os.makedirs("outputs", exist_ok=True)
    with open("outputs/day_sample.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["image", "label", "city"]); w.writerows(rows)
    return rows

def report(rows):
    print("\nsampled:", len(rows))
    print("cities:", dict(Counter(c for _, _, c in rows).most_common()))
    px = Counter()
    for _, lbl, _ in rows:
        v, c = np.unique(load_label_trainids(lbl), return_counts=True)
        px.update(dict(zip(v.tolist(), c.tolist())))
    tot = sum(px.values())
    print("ignore share (255):", f"{px[255] / tot:.2%}")
    print("classes absent from sample:", [i for i in range(19) if i not in px and i not in DROPPED_TRAINIDS])
    raw = set(np.unique(np.array(Image.open(rows[0][1]))).tolist())
    print("example raw labelIds in first label:", sorted(raw))

if __name__ == "__main__":
    if not os.path.isdir(f"{RAW_DIR}/leftImg8bit/val"):
        extract_val()
    report(build_sample())