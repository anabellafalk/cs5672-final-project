"""Pick ABO 3D models for the Blender scenes and download them.

Targets: TOTAL_TARGETS models spread evenly over the 7 target classes.
Distractors: DISTRACTORS_PER_TYPE models of common room objects.
Each model gets its ADE20K class so every object in a render can be labeled.

Usage:
  python -m src.abo_models --dry-run   # pick models, print total download size only
  python -m src.abo_models             # pick and download

Outputs:
  - {DRIVE_DIR}/abo/models/<model_id>.glb
  - outputs/abo_models.csv   (one row per model: role, class, real-world size)
"""
import glob, gzip, json, os, random, sys, urllib.request

import pandas as pd
from tqdm import tqdm
from transformers import AutoConfig

from src.config import DRIVE_DIR, OUTPUTS, MODEL_NAME

ABO_DIR = f"{DRIVE_DIR}/abo"
MODEL_DIR = f"{ABO_DIR}/models"
BASE_URL = "https://amazon-berkeley-objects.s3.amazonaws.com/3dmodels/original"

# ABO product type -> ADE20K class (what DPT should predict for it)
TARGETS = {
    "CHAIR": "chair", "SOFA": "sofa", "TABLE": "table", "LAMP": "lamp",
    "STOOL_SEATING": "stool", "OTTOMAN": "ottoman", "BED": "bed",
}
DISTRACTORS = {
    "RUG": "rug", "PILLOW": "pillow", "PLANTER": "flowerpot",
    "WALL_ART": "painting", "CABINET": "cabinet", "SHELF": "shelf",
    "VASE": "vase", "DESK": "desk", "DRESSER": "chest of drawers",
}
TOTAL_TARGETS = 200
DISTRACTORS_PER_TYPE = 8
MIN_SIZE, MAX_SIZE = 0.15, 4.0   # meters; skip models with odd scale
SEED = 42


def load_models():
    """Join product listings (type) with the 3D model index (path, size)."""
    rows = []
    for f in sorted(glob.glob(f"{ABO_DIR}/listings_meta/*.json.gz")):
        with gzip.open(f, "rt") as fh:
            for line in fh:
                d = json.loads(line)
                if d.get("product_type") and d.get("3dmodel_id"):
                    rows.append((d["3dmodel_id"], d["item_id"], d["product_type"][0]["value"]))
    listings = pd.DataFrame(rows, columns=["model_id", "item_id", "abo_type"]).drop_duplicates("model_id")
    idx = pd.read_csv(f"{ABO_DIR}/3dmodels_meta/3dmodels.csv.gz").rename(columns={"3dmodel_id": "model_id"})
    df = listings.merge(idx, on="model_id")
    biggest = df[["extent_x", "extent_y", "extent_z"]].max(axis=1)
    return df[(biggest >= MIN_SIZE) & (biggest <= MAX_SIZE)]


def ade_lookup():
    id2label = AutoConfig.from_pretrained(MODEL_NAME).id2label
    return {v.strip().lower(): int(k) for k, v in id2label.items()}


def pick(df, mapping, counts, role, rng, name2id):
    picked = []
    for abo_type, ade_name in mapping.items():
        if ade_name not in name2id:
            print(f"WARNING: ADE20K has no class '{ade_name}'; {abo_type} gets no label")
        cands = sorted(df[df.abo_type == abo_type].model_id)
        n = min(counts[abo_type], len(cands))
        for mid in rng.sample(cands, n):
            row = df[df.model_id == mid].iloc[0]
            picked.append({
                "model_id": mid, "item_id": row.item_id, "role": role,
                "abo_type": abo_type, "ade_class": ade_name,
                "ade_class_id": name2id.get(ade_name, -1),
                "path": row.path, "extent_x": row.extent_x,
                "extent_y": row.extent_y, "extent_z": row.extent_z,
            })
        print(f"  {role:10s} {abo_type:14s} {len(cands):5d} available, using {n}")
    return picked


def file_size(path):
    req = urllib.request.Request(f"{BASE_URL}/{path}", method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers["Content-Length"])


def download(path, dest):
    if os.path.exists(dest):
        return
    tmp = dest + ".part"
    urllib.request.urlretrieve(f"{BASE_URL}/{path}", tmp)
    os.replace(tmp, dest)            # only a fully downloaded file gets the real name


def main(dry_run):
    df = load_models()
    name2id = ade_lookup()
    rng = random.Random(SEED)

    base, extra = divmod(TOTAL_TARGETS, len(TARGETS))
    target_counts = {t: base + (i < extra) for i, t in enumerate(TARGETS)}
    rows = pick(df, TARGETS, target_counts, "target", rng, name2id)
    rows += pick(df, DISTRACTORS, {t: DISTRACTORS_PER_TYPE for t in DISTRACTORS},
                 "distractor", rng, name2id)
    models = pd.DataFrame(rows)

    sizes = [file_size(p) for p in tqdm(models.path, desc="checking sizes")]
    models["mb"] = [round(s / 1e6, 1) for s in sizes]
    print(f"\n{len(models)} models ({(models.role == 'target').sum()} targets), "
          f"total download {sum(sizes) / 1e9:.1f} GB")

    os.makedirs(OUTPUTS, exist_ok=True)
    models.to_csv(f"{OUTPUTS}/abo_models.csv", index=False)
    if dry_run:
        print("Dry run: nothing downloaded.")
        return

    os.makedirs(MODEL_DIR, exist_ok=True)
    failed = []
    for r in tqdm(models.itertuples(), total=len(models), desc="downloading"):
        try:
            download(r.path, f"{MODEL_DIR}/{r.model_id}.glb")
        except Exception:
            failed.append(r.model_id)
    print(f"Downloaded {len(models) - len(failed)} models, {len(failed)} failed")
    if failed:
        models = models[~models.model_id.isin(failed)]
        models.to_csv(f"{OUTPUTS}/abo_models.csv", index=False)


if __name__ == "__main__":
    main(dry_run="--dry-run" in sys.argv)