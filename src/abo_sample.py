"""Pick ABO products photographed from many angles and download those photos.

For each product type in ABO_TO_ADE: pick SPINS_PER_CLASS products (seeded,
same every run), keep VIEWS_PER_SPIN evenly spaced angles of each, and download
only those photos from ABO's public storage.

Outputs:
  - {DRIVE_DIR}/abo/images/<spin_id>_v<view>.jpg
  - outputs/abo_samples.csv   (one row per photo: product, class, angle)
"""
import glob, gzip, io, json, os, random, urllib.request

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from transformers import AutoConfig

from src.config import DRIVE_DIR, OUTPUTS, MODEL_NAME

ABO_DIR = f"{DRIVE_DIR}/abo"
IMG_DIR = f"{ABO_DIR}/images"
BASE_URL = "https://amazon-berkeley-objects.s3.amazonaws.com/spins/original"

# ABO product type -> ADE20K class name (what DPT should predict)
ABO_TO_ADE = {
    "CHAIR": "chair",
    "SOFA": "sofa",
    "TABLE": "table",
    "LAMP": "lamp",
    "STOOL_SEATING": "stool",
    "OTTOMAN": "ottoman",
    "BED": "bed",
}
SPINS_PER_CLASS = 20
VIEWS_PER_SPIN = 12      # one every 30 degrees
MAX_SIDE = 1024          # shrink big photos to save space and time
SEED = 42


def load_metadata():
    spins = pd.read_csv(f"{ABO_DIR}/spins_meta/spins.csv.gz")
    rows = []
    for f in sorted(glob.glob(f"{ABO_DIR}/listings_meta/*.json.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                d = json.loads(line)
                if "spin_id" in d and d.get("product_type"):
                    rows.append((d["spin_id"], d["product_type"][0]["value"], d.get("item_id")))
    listings = pd.DataFrame(rows, columns=["spin_id", "abo_type", "item_id"]).drop_duplicates("spin_id")
    return spins, listings


def ade_ids():
    """Look up each ADE20K class id; skip any name DPT doesn't have."""
    id2label = AutoConfig.from_pretrained(MODEL_NAME).id2label
    name2id = {v.strip().lower(): int(k) for k, v in id2label.items()}
    mapping = {}
    for abo, ade in ABO_TO_ADE.items():
        if ade in name2id:
            mapping[abo] = (ade, name2id[ade])
        else:
            print(f"WARNING: ADE20K has no class '{ade}', skipping {abo}")
    return mapping


def pick_views(spin_rows):
    """Evenly spaced photos around the turntable."""
    spin_rows = spin_rows.sort_values("azimuth").reset_index(drop=True)
    n = len(spin_rows)
    idx = sorted({int(round(k * n / VIEWS_PER_SPIN)) % n for k in range(VIEWS_PER_SPIN)})
    out = spin_rows.iloc[idx].copy()
    out["angle_deg"] = np.round(np.array(idx) * 360.0 / n, 1)
    return out


def download(s3_path, dest):
    if os.path.exists(dest):
        return                      # already downloaded, so reruns are fast
    with urllib.request.urlopen(f"{BASE_URL}/{s3_path}", timeout=60) as r:
        img = Image.open(io.BytesIO(r.read())).convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    img.save(dest, quality=95)


def main():
    os.makedirs(IMG_DIR, exist_ok=True)
    spins, listings = load_metadata()
    mapping = ade_ids()
    rng = random.Random(SEED)
    counts = spins.groupby("spin_id").size()

    rows = []
    for abo_type, (ade_name, ade_id) in mapping.items():
        cands = sorted(s for s in listings[listings.abo_type == abo_type].spin_id
                       if counts.get(s, 0) >= VIEWS_PER_SPIN)
        chosen = rng.sample(cands, min(SPINS_PER_CLASS, len(cands)))
        print(f"{abo_type:14s} {len(cands):5d} available, using {len(chosen)}")

        for spin_id in chosen:
            item_id = listings.loc[listings.spin_id == spin_id, "item_id"].iloc[0]
            views = pick_views(spins[spins.spin_id == spin_id])
            for v, r in enumerate(views.itertuples()):
                rows.append({
                    "image_file": f"{spin_id}_v{v:02d}.jpg",
                    "spin_id": spin_id, "item_id": item_id,
                    "abo_type": abo_type, "ade_class": ade_name, "ade_class_id": ade_id,
                    "view_idx": v, "angle_deg": r.angle_deg, "s3_path": r.path,
                })

    df = pd.DataFrame(rows)
    failed = []
    for r in tqdm(df.itertuples(), total=len(df), desc="downloading"):
        try:
            download(r.s3_path, f"{IMG_DIR}/{r.image_file}")
        except Exception as e:
            failed.append(r.image_file)
    df = df[~df.image_file.isin(failed)]
    df.to_csv(f"{OUTPUTS}/abo_samples.csv", index=False)
    print(f"{len(df)} photos saved, {len(failed)} failed")


if __name__ == "__main__":
    main()