import os, glob, random, csv
import numpy as np
from PIL import Image
import kagglehub

ROOT = os.path.join(kagglehub.dataset_download("giangtunhng/night-city-data"), "night_city")
IMG_DIR = f"{ROOT}/NightCity-images/images/val"
LBL_DIR = f"{ROOT}/NightCity-label/NightCity-label/label/val"

SEED = 42
N_SAMPLES = 300
DROPPED_TRAINIDS = (7, 12, 16)  # traffic sign, rider, train: no ADE20K counterpart

LABELID_TO_TRAINID = np.full(256, 255, dtype=np.uint8)
for lid, tid in {7:0, 8:1, 11:2, 12:3, 13:4, 17:5, 19:6, 20:7, 21:8, 22:9,
                 23:10, 24:11, 25:12, 26:13, 27:14, 28:15, 31:16, 32:17, 33:18}.items():
    LABELID_TO_TRAINID[lid] = tid


def load_label_trainids(path, drop_unmappable=True):
    """Read a labelIds PNG and return a trainId map (255 = ignore)."""
    lb = LABELID_TO_TRAINID[np.array(Image.open(path))]
    if drop_unmappable:
        for t in DROPPED_TRAINIDS:
            lb[lb == t] = 255
    return lb


def sample_night(n=N_SAMPLES, seed=SEED):
    stems = sorted(
        os.path.splitext(os.path.basename(p))[0] for p in glob.glob(f"{IMG_DIR}/*.png")
    )
    rng = random.Random(seed)
    chosen = sorted(rng.sample(stems, n))
    return [(f"{IMG_DIR}/{s}.png", f"{LBL_DIR}/{s}_labelIds.png") for s in chosen]


if __name__ == "__main__":
    pairs = sample_night()
    os.makedirs("outputs", exist_ok=True)
    with open("outputs/night_sample.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "label", "city"])
        for img, lbl in pairs:
            w.writerow([img, lbl, os.path.basename(img).split("_")[0].lower()])

    from collections import Counter
    print("sampled:", len(pairs))
    print("cities:", dict(Counter(os.path.basename(i).split("_")[0].lower() for i, _ in pairs).most_common()))
    px = Counter()
    for _, lbl in pairs:
        v, c = np.unique(load_label_trainids(lbl), return_counts=True)
        px.update(dict(zip(v.tolist(), c.tolist())))
    tot = sum(px.values())
    print("ignore share (255):", f"{px[255] / tot:.2%}")
    print("classes absent from sample:", [i for i in range(19) if i not in px and i not in DROPPED_TRAINIDS])